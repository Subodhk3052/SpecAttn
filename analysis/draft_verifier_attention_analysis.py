import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoConfig, LlamaForCausalLM
import argparse
import json
import os
import math
import numpy as np
import matplotlib.pyplot as plt
from datasets import load_dataset
from tqdm import tqdm
import pandas as pd
from typing import Dict, List, Tuple, Optional
import seaborn as sns
from scipy.stats import entropy
import warnings
warnings.filterwarnings('ignore')

class DraftVerifierAttentionAnalyzer:
    """Analyzer for comparing attention weights between draft and verifier models using layer mapping."""
    
    def __init__(self, draft_model_name: str, verifier_model_name: str, mapping_file: str, 
                 max_seq_len: int = 2048, device: str = "cuda", use_device_map: bool = False):
        self.device = device
        self.max_seq_len = max_seq_len
        self.use_device_map = use_device_map
        
        # Determine if we should use device_map based on model size hints
        draft_use_device_map = use_device_map or self._should_use_device_map(draft_model_name)
        verifier_use_device_map = use_device_map or self._should_use_device_map(verifier_model_name)
        
        # Load models
        print(f"Loading draft model: {draft_model_name}")
        self.draft_model = self._load_model(draft_model_name, draft_use_device_map)
        
        print(f"Loading verifier model: {verifier_model_name}")
        self.verifier_model = self._load_model(verifier_model_name, verifier_use_device_map)
        
        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(verifier_model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # Load layer mapping
        with open(mapping_file, 'r') as f:
            draft_to_verifier_mapping = json.load(f)
        
        # Create reverse mapping: verifier_layer_idx -> draft_layer_idx
        self.layer_mapping = {}
        for draft_idx, verifier_indices in draft_to_verifier_mapping.items():
            draft_idx = int(draft_idx)
            for verifier_idx in verifier_indices:
                self.layer_mapping[verifier_idx] = draft_idx
        
        print(f"Layer mapping: {self.layer_mapping}")
        
        # Get model info
        self.draft_num_layers = len(self.draft_model.model.layers)
        self.verifier_num_layers = len(self.verifier_model.model.layers)
        print(f"Draft model layers: {self.draft_num_layers}")
        print(f"Verifier model layers: {self.verifier_num_layers}")
    
    def _should_use_device_map(self, model_name: str) -> bool:
        """Determine if we should use device_map based on model name."""
        large_model_indicators = ['7b', '13b', '30b', '70b', 'large', 'xl']
        model_name_lower = model_name.lower()
        return any(indicator in model_name_lower for indicator in large_model_indicators)
    
    def _load_model(self, model_name: str, use_device_map: bool):
        """Load a Llama model with appropriate device handling."""
        if use_device_map:
            model = LlamaForCausalLM.from_pretrained(
                model_name, 
                torch_dtype=torch.float16,
                device_map="auto"
            )
        else:
            model = LlamaForCausalLM.from_pretrained(
                model_name, 
                torch_dtype=torch.float16
            )
            model = model.to(self.device)
        return model
    
    def get_model_attention(self, model, input_ids: torch.Tensor, return_full_attention: bool = False):
        """Get attention weights from a model for given input tokens."""
        inputs = {'input_ids': input_ids}
        
        with torch.no_grad():
            outputs = model(**inputs, output_attentions=True)
        
        # Extract attention matrices
        attention_matrices = outputs.attentions
        
        # Create attention map averaged across all heads for each layer
        avg_attention_per_layer = []
        for layer_attention in attention_matrices:
            # Average across attention heads
            avg_attention = layer_attention.mean(dim=1).squeeze().cpu().numpy()
            avg_attention_per_layer.append(avg_attention)
        
        if return_full_attention:
            return avg_attention_per_layer, attention_matrices
        return avg_attention_per_layer
    
    def get_top_k_attention_tokens(self, attention_matrix: np.ndarray, k: int = 100) -> Tuple[np.ndarray, np.ndarray]:
        """
        Get top-k attention tokens for each position.
        
        Args:
            attention_matrix: Attention matrix [seq_len, seq_len]
            k: Number of top tokens to select
            
        Returns:
            Tuple of (top_k_indices, top_k_attention_weights)
        """
        seq_len = attention_matrix.shape[0]
        top_k_indices = np.zeros((seq_len, k), dtype=int)
        top_k_attention_weights = np.zeros((seq_len, k), dtype=float)
        
        for i in range(seq_len):
            # Get attention weights for position i
            attention_weights = attention_matrix[i, :]
            
            # Get top-k indices and values
            top_indices = np.argsort(attention_weights)[::-1][:k]
            top_values = attention_weights[top_indices]
            
            # Pad if we have fewer than k tokens
            if len(top_indices) < k:
                top_indices = np.pad(top_indices, (0, k - len(top_indices)), mode='constant', constant_values=0)
                top_values = np.pad(top_values, (0, k - len(top_values)), mode='constant', constant_values=0.0)
            
            top_k_indices[i, :] = top_indices
            top_k_attention_weights[i, :] = top_values
        
        return top_k_indices, top_k_attention_weights
    
    def compute_kl_divergence(self, p: np.ndarray, q: np.ndarray, epsilon: float = 1e-10) -> float:
        """
        Compute KL divergence KL(p||q) with smoothing.
        
        Args:
            p: Probability distribution 1
            q: Probability distribution 2
            epsilon: Small value to avoid log(0)
            
        Returns:
            KL divergence value
        """
        # Normalize to probability distributions
        p_norm = p / (p.sum() + epsilon)
        q_norm = q / (q.sum() + epsilon)
        
        # Add epsilon to avoid log(0)
        p_norm = p_norm + epsilon
        q_norm = q_norm + epsilon
        
        # Renormalize
        p_norm = p_norm / p_norm.sum()
        q_norm = q_norm / q_norm.sum()
        
        # Compute KL divergence
        kl_div = np.sum(p_norm * np.log(p_norm / q_norm))
        
        return kl_div
    
    def analyze_attention_mapping(self, input_text: str, top_k: int = 100) -> Dict:
        """
        Analyze attention mapping quality between draft and verifier models.
        
        Args:
            input_text: Input text to analyze
            top_k: Number of top attention tokens to consider
            
        Returns:
            Dictionary containing analysis results
        """
        print(f"Analyzing attention mapping for text: {input_text[:100]}...")
        
        # Tokenize input
        tokens = self.tokenizer(input_text, return_tensors='pt', truncation=True, max_length=self.max_seq_len)
        input_ids = tokens['input_ids'].to(self.device)
        
        if input_ids.shape[1] < 10:
            raise ValueError("Input sequence too short for meaningful analysis")
        
        print(f"Input sequence length: {input_ids.shape[1]}")
        
        # Get attention from both models
        draft_attention = self.get_model_attention(self.draft_model, input_ids)
        verifier_attention = self.get_model_attention(self.verifier_model, input_ids)
        
        # Initialize results
        results = {
            'input_text': input_text,
            'input_tokens': self.tokenizer.convert_ids_to_tokens(input_ids[0].cpu().tolist()),
            'sequence_length': input_ids.shape[1],
            'layer_analysis': {},
            'overall_metrics': {}
        }
        
        # Analyze each verifier layer
        total_kl_div = 0.0
        num_mapped_layers = 0
        
        for verifier_layer_idx in range(self.verifier_num_layers):
            if verifier_layer_idx not in self.layer_mapping:
                continue

            draft_layer_idx = self.layer_mapping[verifier_layer_idx]
            if draft_layer_idx >= len(draft_attention):
                continue
            
            print(f"Analyzing verifier layer {verifier_layer_idx} -> draft layer {draft_layer_idx}")
            
            # Get attention matrices for this layer
            verifier_attn = verifier_attention[verifier_layer_idx]
            draft_attn = draft_attention[draft_layer_idx]
            
            # Get top-k attention tokens for verifier
            verifier_top_k_indices, verifier_top_k_weights = self.get_top_k_attention_tokens(verifier_attn, top_k)
            
            # Get corresponding attention weights from draft model
            draft_corresponding_weights = np.zeros_like(verifier_top_k_weights)
            for i in range(verifier_attn.shape[0]):
                for j in range(top_k):
                    token_idx = verifier_top_k_indices[i, j]
                    if token_idx < draft_attn.shape[1]:
                        draft_corresponding_weights[i, j] = draft_attn[i, token_idx]
            
            # Compute KL divergence
            kl_div = self.compute_kl_divergence(
                verifier_top_k_weights.flatten(), 
                draft_corresponding_weights.flatten()
            )
            
            # Store layer analysis results
            results['layer_analysis'][verifier_layer_idx] = {
                'draft_layer_idx': draft_layer_idx,
                'verifier_top_k_indices': verifier_top_k_indices,
                'verifier_top_k_weights': verifier_top_k_weights,
                'draft_corresponding_weights': draft_corresponding_weights,
                'kl_divergence': kl_div,
                'attention_correlation': np.corrcoef(
                    verifier_top_k_weights.flatten(), 
                    draft_corresponding_weights.flatten()
                )[0, 1] if not np.isnan(np.corrcoef(
                    verifier_top_k_weights.flatten(), 
                    draft_corresponding_weights.flatten()
                )[0, 1]) else 0.0
            }
            
            total_kl_div += kl_div
            num_mapped_layers += 1
        
        # Compute overall metrics
        if num_mapped_layers > 0:
            results['overall_metrics'] = {
                'average_kl_divergence': total_kl_div / num_mapped_layers,
                'total_kl_divergence': total_kl_div,
                'num_mapped_layers': num_mapped_layers,
                'mapping_coverage': num_mapped_layers / self.verifier_num_layers
            }
        
        return results
    
    def create_attention_comparison_plots(self, results: Dict, output_dir: str, sample_idx: int = 0):
        """
        Create individual attention comparison plots for a single sample.
        
        Args:
            results: Analysis results from analyze_attention_mapping
            output_dir: Directory to save plots
            sample_idx: Sample index for file naming
        """
        os.makedirs(output_dir, exist_ok=True)
        
        layer_analysis = results['layer_analysis']
        if not layer_analysis:
            print("No layer analysis data to plot")
            return
        
        # Create subplot layout
        num_layers = len(layer_analysis)
        cols = min(4, num_layers)
        rows = (num_layers + cols - 1) // cols
        
        fig, axes = plt.subplots(rows, cols, figsize=(5*cols, 4*rows))
        if num_layers == 1:
            axes = [axes]
        elif rows == 1:
            axes = axes.reshape(1, -1)
        else:
            axes = axes.flatten()
        
        # Plot each layer
        for i, (verifier_layer_idx, layer_data) in enumerate(sorted(layer_analysis.items())):
            if i >= len(axes):
                break
            
            ax = axes[i]
            
            # Get data
            verifier_weights = layer_data['verifier_top_k_weights']
            draft_weights = layer_data['draft_corresponding_weights']
            kl_div = layer_data['kl_divergence']
            correlation = layer_data['attention_correlation']
            
            # Create scatter plot
            ax.scatter(verifier_weights.flatten(), draft_weights.flatten(), 
                      alpha=0.6, s=10, color='blue')
            
            # Add diagonal line for perfect correlation
            min_val = min(verifier_weights.min(), draft_weights.min())
            max_val = max(verifier_weights.max(), draft_weights.max())
            ax.plot([min_val, max_val], [min_val, max_val], 'r--', alpha=0.7, linewidth=1)
            
            # Labels and title
            ax.set_xlabel('Verifier Attention Weights')
            ax.set_ylabel('Draft Attention Weights')
            ax.set_title(f'Layer {verifier_layer_idx} → {layer_data["draft_layer_idx"]}\n'
                        f'KL Div: {kl_div:.4f}, Corr: {correlation:.3f}')
            
            # Add grid
            ax.grid(True, alpha=0.3)
            
            # Set equal aspect ratio
            ax.set_aspect('equal', adjustable='box')
        
        # Hide unused subplots
        for i in range(num_layers, len(axes)):
            axes[i].set_visible(False)
        
        plt.suptitle(f'Attention Weight Comparison - Sample {sample_idx + 1}\n'
                    f'Text: {results["input_text"][:100]}...', fontsize=14)
        plt.tight_layout()
        
        # Save plot
        plot_path = os.path.join(output_dir, f'attention_comparison_sample_{sample_idx + 1}.png')
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Individual plots saved to {plot_path}")
    
    def create_aggregated_plots(self, all_results: List[Dict], output_dir: str):
        """
        Create aggregated analysis plots across all samples.
        
        Args:
            all_results: List of analysis results from all samples
            output_dir: Directory to save plots
        """
        os.makedirs(output_dir, exist_ok=True)
        
        if not all_results:
            print("No results to aggregate")
            return
        
        # Extract metrics for aggregation
        layer_metrics = {}
        overall_kl_divs = []
        
        for result in all_results:
            if 'overall_metrics' in result:
                overall_kl_divs.append(result['overall_metrics']['average_kl_divergence'])
            
            for verifier_layer_idx, layer_data in result['layer_analysis'].items():
                if verifier_layer_idx not in layer_metrics:
                    layer_metrics[verifier_layer_idx] = {
                        'kl_divs': [],
                        'correlations': [],
                        'draft_layer_idx': layer_data['draft_layer_idx']
                    }
                
                layer_metrics[verifier_layer_idx]['kl_divs'].append(layer_data['kl_divergence'])
                layer_metrics[verifier_layer_idx]['correlations'].append(layer_data['attention_correlation'])
        
        # Plot 1: KL Divergence by Layer
        if layer_metrics:
            plt.figure(figsize=(14, 8))
            
            layers = sorted(layer_metrics.keys())
            avg_kl_divs = [np.mean(layer_metrics[layer]['kl_divs']) for layer in layers]
            std_kl_divs = [np.std(layer_metrics[layer]['kl_divs']) for layer in layers]
            
            x_pos = np.arange(len(layers))
            plt.bar(x_pos, avg_kl_divs, yerr=std_kl_divs, capsize=5, 
                   alpha=0.7, color='skyblue', edgecolor='navy')
            
            plt.xlabel('Verifier Layer Index')
            plt.ylabel('Average KL Divergence')
            plt.title('Average KL Divergence by Layer Across All Samples')
            plt.xticks(x_pos, [f'L{layer}' for layer in layers])
            plt.grid(True, alpha=0.3, axis='y')
            
            # Add draft layer mapping info
            for i, layer in enumerate(layers):
                draft_layer = layer_metrics[layer]['draft_layer_idx']
                plt.text(i, avg_kl_divs[i] + std_kl_divs[i] + 0.01, 
                        f'→D{draft_layer}', ha='center', va='bottom', fontsize=8)
            
            plt.tight_layout()
            plt.savefig(os.path.join(output_dir, 'kl_divergence_by_layer.png'), dpi=300, bbox_inches='tight')
            plt.close()
        
        # Plot 2: Correlation by Layer
        if layer_metrics:
            plt.figure(figsize=(14, 8))
            
            avg_correlations = [np.mean(layer_metrics[layer]['correlations']) for layer in layers]
            std_correlations = [np.std(layer_metrics[layer]['correlations']) for layer in layers]
            
            plt.bar(x_pos, avg_correlations, yerr=std_correlations, capsize=5,
                   alpha=0.7, color='lightgreen', edgecolor='darkgreen')
            
            plt.xlabel('Verifier Layer Index')
            plt.ylabel('Average Attention Correlation')
            plt.title('Average Attention Correlation by Layer Across All Samples')
            plt.xticks(x_pos, [f'L{layer}' for layer in layers])
            plt.grid(True, alpha=0.3, axis='y')
            
            # Add draft layer mapping info
            for i, layer in enumerate(layers):
                draft_layer = layer_metrics[layer]['draft_layer_idx']
                plt.text(i, avg_correlations[i] + std_correlations[i] + 0.01,
                        f'→D{draft_layer}', ha='center', va='bottom', fontsize=8)
            
            plt.tight_layout()
            plt.savefig(os.path.join(output_dir, 'correlation_by_layer.png'), dpi=300, bbox_inches='tight')
            plt.close()
        
        # Plot 3: Overall KL Divergence Distribution
        if overall_kl_divs:
            plt.figure(figsize=(10, 6))
            
            plt.hist(overall_kl_divs, bins=20, alpha=0.7, color='orange', edgecolor='darkorange')
            plt.axvline(np.mean(overall_kl_divs), color='red', linestyle='--', 
                       label=f'Mean: {np.mean(overall_kl_divs):.4f}')
            plt.axvline(np.median(overall_kl_divs), color='blue', linestyle='--',
                       label=f'Median: {np.median(overall_kl_divs):.4f}')
            
            plt.xlabel('Average KL Divergence per Sample')
            plt.ylabel('Frequency')
            plt.title('Distribution of Overall KL Divergence Across Samples')
            plt.legend()
            plt.grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.savefig(os.path.join(output_dir, 'overall_kl_divergence_distribution.png'), dpi=300, bbox_inches='tight')
            plt.close()
        
        # Plot 4: Layer Mapping Visualization
        if layer_metrics:
            plt.figure(figsize=(12, 8))
            
            verifier_layers = list(layer_metrics.keys())
            draft_layers = [layer_metrics[layer]['draft_layer_idx'] for layer in verifier_layers]
            
            plt.scatter(verifier_layers, draft_layers, s=100, alpha=0.7, color='purple')
            
            # Add connecting lines
            for verifier_layer, draft_layer in zip(verifier_layers, draft_layers):
                plt.plot([verifier_layer, verifier_layer], [draft_layer, draft_layer], 
                        'k-', alpha=0.3, linewidth=0.5)
            
            plt.xlabel('Verifier Layer Index')
            plt.ylabel('Draft Layer Index')
            plt.title('Layer Mapping Visualization')
            plt.grid(True, alpha=0.3)
            
            # Add layer labels
            for verifier_layer, draft_layer in zip(verifier_layers, draft_layers):
                plt.annotate(f'V{verifier_layer}→D{draft_layer}', 
                            (verifier_layer, draft_layer), 
                            xytext=(5, 5), textcoords='offset points', fontsize=8)
            
            plt.tight_layout()
            plt.savefig(os.path.join(output_dir, 'layer_mapping_visualization.png'), dpi=300, bbox_inches='tight')
            plt.close()
        
        print(f"Aggregated plots saved to {output_dir}")


def load_dataset_texts(data_path: str, num_samples: int = 10) -> List[str]:
    """Load text dataset for analysis."""
    if data_path.endswith('.jsonl'):
        texts = []
        with open(data_path, 'r') as f:
            for i, line in enumerate(f):
                if num_samples > 0 and i >= num_samples:
                    break
                data = json.loads(line)
                if 'text' in data:
                    texts.append(data['text'])
                elif 'context' in data:
                    texts.append(data['context'])
                else:
                    text_fields = [v for v in data.values() if isinstance(v, str)]
                    if text_fields:
                        texts.append(text_fields[0])
        return texts
    else:
        try:
            dataset = load_dataset(data_path, split='train')
            texts = []
            text_column = None
            for column in dataset.column_names:
                if 'text' in column.lower():
                    text_column = column
                    break
            
            if text_column:
                texts = [dataset[i][text_column] for i in range(min(num_samples, len(dataset)))]
            else:
                raise ValueError(f"No text column found in dataset: {dataset.column_names}")
            
            return texts
        except Exception as e:
            print(f"Error loading dataset: {e}")
            return []


def main():
    parser = argparse.ArgumentParser(description='Analyze attention mapping quality between draft and verifier models')
    parser.add_argument('--draft_model', default='TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T', 
                       help='Draft model name')
    parser.add_argument('--verifier_model', default='meta-llama/Llama-2-7b-hf', 
                       help='Verifier model name')
    parser.add_argument('--mapping_file', required=True, 
                       help='Path to layer mapping JSON file')
    parser.add_argument('--data_path', default='../data/longbench/gov_report.jsonl', 
                       help='Path to dataset')
    parser.add_argument('--output_dir', default='./attention_mapping_results', 
                       help='Output directory for results')
    parser.add_argument('--num_samples', type=int, default=10, 
                       help='Number of samples to analyze')
    parser.add_argument('--top_k', type=int, default=100, 
                       help='Number of top attention tokens to consider')
    parser.add_argument('--max_seq_len', type=int, default=2048, 
                       help='Maximum input sequence length')
    parser.add_argument('--use_device_map', action='store_true', 
                       help='Use device_map="auto" for large models')

    args = parser.parse_args()
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Initialize analyzer
    analyzer = DraftVerifierAttentionAnalyzer(
        args.draft_model, 
        args.verifier_model, 
        args.mapping_file,
        args.max_seq_len,
        device="cuda",
        use_device_map=args.use_device_map
    )
    
    # Load dataset
    print(f"Loading dataset from {args.data_path}")
    texts = load_dataset_texts(args.data_path, args.num_samples)
    if not texts:
        raise ValueError("No texts loaded. Please check the data path and format.")
    
    print(f"Loaded {len(texts)} texts")
    
    # Store all results
    all_results = []
    
    # Run analysis on each text sample
    for i, text in enumerate(texts):
        print(f"\n{'='*50}")
        print(f"Processing sample {i+1}/{len(texts)}")
        
        # Memory cleanup before each sample
        torch.cuda.empty_cache()
        
        # Truncate text if too long
        tokens = analyzer.tokenizer(text, return_tensors='pt', truncation=True, max_length=args.max_seq_len)
        if tokens['input_ids'].shape[1] < 10:  # Skip very short texts
            print("Text too short, skipping...")
            continue
            
        truncated_text = analyzer.tokenizer.decode(tokens['input_ids'][0], skip_special_tokens=True)
        print(f"Input text: {truncated_text[:100]}...")
        
        try:
            # Analyze attention mapping
            results = analyzer.analyze_attention_mapping(truncated_text, args.top_k)
            all_results.append(results)
            
            # Create individual plots for this sample
            sample_output_dir = os.path.join(args.output_dir, f'sample_{i+1}')
            analyzer.create_attention_comparison_plots(results, sample_output_dir, i)
            
            # Print summary for this sample
            print(f"\nSample {i+1} Results:")
            if 'overall_metrics' in results:
                print(f"  Average KL Divergence: {results['overall_metrics']['average_kl_divergence']:.4f}")
                print(f"  Mapping Coverage: {results['overall_metrics']['mapping_coverage']:.2%}")
            
            # Print layer-wise metrics
            for verifier_layer_idx, layer_data in results['layer_analysis'].items():
                print(f"  Layer {verifier_layer_idx} → {layer_data['draft_layer_idx']}: "
                      f"KL={layer_data['kl_divergence']:.4f}, "
                      f"Corr={layer_data['attention_correlation']:.3f}")
            
        except Exception as e:
            print(f"Error processing sample {i+1}: {e}")
            # Print GPU memory info for debugging
            if torch.cuda.is_available():
                print(f"GPU memory: {torch.cuda.memory_allocated()/1e9:.2f}GB allocated, "
                      f"{torch.cuda.memory_reserved()/1e9:.2f}GB reserved")
            
            # Force cleanup on error
            torch.cuda.empty_cache()
            continue
    
    # Save aggregated results
    if all_results:
        aggregated_results = {
            'individual_results': all_results,
            'parameters': {
                'draft_model': args.draft_model,
                'verifier_model': args.verifier_model,
                'top_k': args.top_k,
                'max_seq_len': args.max_seq_len,
                'num_samples': len(all_results)
            }
        }
        
        results_file = os.path.join(args.output_dir, 'aggregated_results.json')
        with open(results_file, 'w') as f:
            json.dump(aggregated_results, f, indent=2, default=str)
        
        # Create aggregated analysis plots
        if len(all_results) > 1:
            print("\nCreating aggregated analysis...")
            
            try:
                aggregated_dir = os.path.join(args.output_dir, 'aggregated')
                analyzer.create_aggregated_plots(all_results, aggregated_dir)
                print("Aggregated plots created successfully")
                    
            except Exception as e:
                print(f"Error creating aggregated analysis: {e}")
                import traceback
                traceback.print_exc()
    
    print(f"\nAnalysis complete! Results saved to {args.output_dir}")
    print(f"Processed {len(all_results)} samples successfully")


if __name__ == "__main__":
    main()
