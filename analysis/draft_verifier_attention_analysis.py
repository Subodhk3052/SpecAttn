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
    """Analyzer for comparing last token attention weights between draft and verifier models using layer mapping."""
    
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
        try:
            inputs = {'input_ids': input_ids}
            
            with torch.no_grad():
                outputs = model(**inputs, output_attentions=True)
            
            # Extract attention matrices
            attention_matrices = outputs.attentions
            
            if attention_matrices is None:
                print("Warning: No attention matrices returned by model")
                return []
            
            # Create attention map averaged across all heads for each layer
            avg_attention_per_layer = []
            for i, layer_attention in enumerate(attention_matrices):
                try:
                    # Check if attention matrix is valid
                    if layer_attention is None or layer_attention.numel() == 0:
                        print(f"Warning: Invalid attention matrix for layer {i}")
                        continue
                    
                    # Average across attention heads
                    avg_attention = layer_attention.mean(dim=1).squeeze().cpu().numpy()
                    
                    # Validate the attention matrix
                    if np.any(np.isnan(avg_attention)) or np.any(np.isinf(avg_attention)):
                        print(f"Warning: Invalid values in attention matrix for layer {i}")
                        continue
                    
                    avg_attention_per_layer.append(avg_attention)
                    
                except Exception as e:
                    print(f"Warning: Error processing attention matrix for layer {i}: {e}")
                    continue
            
            if return_full_attention:
                return avg_attention_per_layer, attention_matrices
            return avg_attention_per_layer
            
        except Exception as e:
            print(f"Error getting model attention: {e}")
            return []
    
    def get_top_k_attention_tokens(self, attention_matrix: np.ndarray, k: int = 100) -> Tuple[np.ndarray, np.ndarray]:
        """
        Get top-k attention tokens for the last position only.
        
        Args:
            attention_matrix: Attention matrix [seq_len, seq_len]
            k: Number of top tokens to select
            
        Returns:
            Tuple of (top_k_indices, top_k_attention_weights) for last token only
        """
        try:
            # Validate input matrix
            if attention_matrix is None or attention_matrix.size == 0:
                print("Warning: Empty attention matrix")
                return np.zeros(k, dtype=np.int64), np.zeros(k, dtype=np.float32)
            
            if attention_matrix.ndim != 2:
                print(f"Warning: Expected 2D attention matrix, got {attention_matrix.ndim}D")
                return np.zeros(k, dtype=np.int64), np.zeros(k, dtype=np.float32)
            
            # Check for invalid values
            if np.any(np.isnan(attention_matrix)) or np.any(np.isinf(attention_matrix)):
                print("Warning: Invalid values in attention matrix")
                return np.zeros(k, dtype=np.int64), np.zeros(k, dtype=np.float32)
            
            # Only consider the last token's attention
            last_token_attention = attention_matrix[-1, :]
            
            # Get top-k indices and values for the last token
            top_indices = np.argsort(last_token_attention)[::-1][:k]
            top_values = last_token_attention[top_indices]
            
            # Pad if we have fewer than k tokens
            if len(top_indices) < k:
                top_indices = np.pad(top_indices, (0, k - len(top_indices)), mode='constant', constant_values=0)
                top_values = np.pad(top_values, (0, k - len(top_indices)), mode='constant', constant_values=0.0)
            
            # Return as 1D arrays since we only care about last token
            return top_indices, top_values
            
        except Exception as e:
            print(f"Error in get_top_k_attention_tokens: {e}")
            return np.zeros(k, dtype=np.int64), np.zeros(k, dtype=np.float32)
    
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
        try:
            # Check for invalid inputs
            if np.any(np.isnan(p)) or np.any(np.isnan(q)) or np.any(np.isinf(p)) or np.any(np.isinf(q)):
                return float('nan')
            
            # Check if arrays are all zeros
            if np.allclose(p, 0) or np.allclose(q, 0):
                return float('nan')
            
            # Normalize to probability distributions
            p_sum = p.sum()
            q_sum = q.sum()
            
            if p_sum <= 0 or q_sum <= 0:
                return float('nan')
            
            p_norm = p / p_sum
            q_norm = q / q_sum
            
            # Add epsilon to avoid log(0)
            p_norm = p_norm + epsilon
            q_norm = q_norm + epsilon
            
            # Renormalize
            p_norm = p_norm / p_norm.sum()
            q_norm = q_norm / q_norm.sum()
            
            # Check for valid probability distributions
            if np.any(p_norm <= 0) or np.any(q_norm <= 0):
                return float('nan')
            
            # Compute KL divergence
            kl_div = np.sum(p_norm * np.log(p_norm / q_norm))
            
            # Check for infinite or NaN results
            if np.isnan(kl_div) or np.isinf(kl_div):
                return float('nan')
            
            # Cap extremely large values to prevent numerical issues
            if kl_div > 1000:
                return 1000.0
            
            return float(kl_div)
            
        except Exception as e:
            print(f"Warning: Error computing KL divergence: {e}")
            return float('nan')
    
    def _compute_correlation(self, x: np.ndarray, y: np.ndarray) -> float:
        """
        Compute correlation coefficient with error handling.
        
        Args:
            x: First array
            y: Second array
            
        Returns:
            Correlation coefficient or 0.0 if computation fails
        """
        try:
            # Check for invalid inputs
            if np.any(np.isnan(x)) or np.any(np.isnan(y)) or np.any(np.isinf(x)) or np.any(np.isinf(y)):
                return 0.0
            
            # Check if arrays are all zeros or constants
            if np.allclose(x, x[0]) or np.allclose(y, y[0]):
                return 0.0
            
            # Check if arrays have sufficient variance
            if np.var(x) == 0 or np.var(y) == 0:
                return 0.0
            
            # Compute correlation
            corr_matrix = np.corrcoef(x, y)
            if corr_matrix.shape == (2, 2):
                corr = corr_matrix[0, 1]
                if np.isnan(corr) or np.isinf(corr):
                    return 0.0
                return float(corr)
            else:
                return 0.0
                
        except Exception as e:
            print(f"Warning: Error computing correlation: {e}")
            return 0.0
    
    def analyze_attention_mapping(self, input_text: str, top_k: int = 100) -> Dict:
        """
        Analyze last token attention mapping quality between draft and verifier models.
        
        Args:
            input_text: Input text to analyze
            top_k: Number of top attention tokens to consider for the last token
            
        Returns:
            Dictionary containing analysis results
        """
        print(f"Analyzing last token attention mapping for text: {input_text[:100]}...")
        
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
            
            # Note: We only analyze the last token's attention to previous tokens
            
            # Get top-k attention tokens for verifier (last token only)
            verifier_top_k_indices, verifier_top_k_weights = self.get_top_k_attention_tokens(verifier_attn, top_k)
            # Get corresponding attention weights from draft model for the last token
            draft_corresponding_weights = np.zeros_like(verifier_top_k_weights)
            for j in range(top_k):
                token_idx = verifier_top_k_indices[j]
                if token_idx < draft_attn.shape[1]:
                    draft_corresponding_weights[j] = draft_attn[-1, token_idx]
            
            # Compute KL divergence (arrays are already 1D)
            kl_div = self.compute_kl_divergence(
                verifier_top_k_weights, 
                draft_corresponding_weights
            )
            
            # Store layer analysis results
            results['layer_analysis'][verifier_layer_idx] = {
                'draft_layer_idx': draft_layer_idx,
                'verifier_top_k_indices': verifier_top_k_indices,
                'verifier_top_k_weights': verifier_top_k_weights,
                'draft_corresponding_weights': draft_corresponding_weights,
                'kl_divergence': kl_div,
                'attention_correlation': self._compute_correlation(
                    verifier_top_k_weights, 
                    draft_corresponding_weights
                )
            }
            
            total_kl_div += kl_div
            num_mapped_layers += 1
        
        # Compute overall metrics
        if num_mapped_layers > 0:
            # Check if we have valid KL divergence values
            valid_kl_divs = []
            for layer_data in results['layer_analysis'].values():
                if 'kl_divergence' in layer_data and np.isfinite(layer_data['kl_divergence']):
                    valid_kl_divs.append(layer_data['kl_divergence'])
            
            if valid_kl_divs:
                avg_kl_div = np.mean(valid_kl_divs)
                total_kl_div = np.sum(valid_kl_divs)
                
                # Ensure the values are finite
                if np.isfinite(avg_kl_div) and np.isfinite(total_kl_div):
                    results['overall_metrics'] = {
                        'average_kl_divergence': avg_kl_div,
                        'total_kl_divergence': total_kl_div,
                        'num_mapped_layers': num_mapped_layers,
                        'mapping_coverage': num_mapped_layers / self.verifier_num_layers,
                        'num_valid_kl_divs': len(valid_kl_divs)
                    }
                else:
                    print("Warning: Invalid KL divergence values in overall metrics")
                    results['overall_metrics'] = {
                        'average_kl_divergence': float('nan'),
                        'total_kl_divergence': float('nan'),
                        'num_mapped_layers': num_mapped_layers,
                        'mapping_coverage': num_mapped_layers / self.verifier_num_layers,
                        'num_valid_kl_divs': 0
                    }
            else:
                print("Warning: No valid KL divergence values found")
                results['overall_metrics'] = {
                    'average_kl_divergence': float('nan'),
                    'total_kl_divergence': float('nan'),
                    'num_mapped_layers': num_mapped_layers,
                    'mapping_coverage': num_mapped_layers / self.verifier_num_layers,
                    'num_valid_kl_divs': 0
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
            
            try:
                # Get data
                verifier_weights = layer_data['verifier_top_k_weights']
                draft_weights = layer_data['draft_corresponding_weights']
                kl_div = layer_data['kl_divergence']
                correlation = layer_data['attention_correlation']
                
                # Validate data before plotting
                if (np.any(np.isnan(verifier_weights)) or np.any(np.isnan(draft_weights)) or
                    np.any(np.isinf(verifier_weights)) or np.any(np.isinf(draft_weights))):
                    ax.text(0.5, 0.5, 'Invalid Data', ha='center', va='center', transform=ax.transAxes)
                    ax.set_title(f'Layer {verifier_layer_idx} → {layer_data["draft_layer_idx"]}\nInvalid Data')
                    continue
                
                # Create scatter plot (arrays are already 1D)
                ax.scatter(verifier_weights, draft_weights, 
                          alpha=0.6, s=10, color='blue')
                
                # Add diagonal line for perfect correlation
                min_val = min(verifier_weights.min(), draft_weights.min())
                max_val = max(verifier_weights.max(), draft_weights.max())
                
                if np.isfinite(min_val) and np.isfinite(max_val) and min_val < max_val:
                    ax.plot([min_val, max_val], [min_val, max_val], 'r--', alpha=0.7, linewidth=1)
                
                # Labels and title
                kl_str = f"{kl_div:.4f}" if np.isfinite(kl_div) else "Invalid"
                corr_str = f"{correlation:.3f}" if np.isfinite(correlation) else "Invalid"
                
                ax.set_xlabel('Verifier Attention Weights')
                ax.set_ylabel('Draft Attention Weights')
                ax.set_title(f'Layer {verifier_layer_idx} → {layer_data["draft_layer_idx"]} (Last Token)\n'
                            f'KL Div: {kl_str}, Corr: {corr_str}')
                
                # Add grid
                ax.grid(True, alpha=0.3)
                
                # Set equal aspect ratio
                ax.set_aspect('equal', adjustable='box')
                
            except Exception as e:
                print(f"Warning: Error plotting layer {verifier_layer_idx}: {e}")
                ax.text(0.5, 0.5, f'Error: {str(e)[:50]}', ha='center', va='center', transform=ax.transAxes)
                ax.set_title(f'Layer {verifier_layer_idx} → {layer_data.get("draft_layer_idx", "?")}\nPlot Error')
                continue
        
        # Hide unused subplots
        for i in range(num_layers, len(axes)):
            axes[i].set_visible(False)
        
        plt.suptitle(f'Last Token Attention Weight Comparison - Sample {sample_idx + 1}\n'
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
        
        # Filter out NaN KL divergences before plotting
        overall_kl_divs = [d for d in overall_kl_divs if not np.isnan(d)]

        # Plot 1: KL Divergence by Layer
        if layer_metrics:
            plt.figure(figsize=(14, 8))
            
            layers = sorted(layer_metrics.keys())
            # Filter out NaN and infinite values for each layer
            filtered_layer_data = {}
            for layer in layers:
                valid_kl_divs = [d for d in layer_metrics[layer]['kl_divs'] if np.isfinite(d) and not np.isnan(d)]
                if valid_kl_divs:
                    filtered_layer_data[layer] = {
                        'kl_divs': valid_kl_divs,
                        'correlations': layer_metrics[layer]['correlations'],
                        'draft_layer_idx': layer_metrics[layer]['draft_layer_idx']
                    }
            
            if filtered_layer_data:
                layers = sorted(filtered_layer_data.keys())
                avg_kl_divs = [np.mean(filtered_layer_data[layer]['kl_divs']) for layer in layers]
                std_kl_divs = [np.std(filtered_layer_data[layer]['kl_divs']) for layer in layers]
                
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
                    draft_layer = filtered_layer_data[layer]['draft_layer_idx']
                    plt.text(i, avg_kl_divs[i] + std_kl_divs[i] + 0.01, 
                            f'→D{draft_layer}', ha='center', va='bottom', fontsize=8)
                
                plt.tight_layout()
                plt.savefig(os.path.join(output_dir, 'kl_divergence_by_layer.png'), dpi=300, bbox_inches='tight')
                plt.close()
            else:
                print("Warning: No valid KL divergence data for layer plots, skipping")
        
        # Plot 2: Correlation by Layer
        if layer_metrics:
            plt.figure(figsize=(14, 8))
            
            layers = sorted(layer_metrics.keys())
            # Filter out NaN and infinite values for correlations
            filtered_corr_data = {}
            for layer in layers:
                valid_corrs = [c for c in layer_metrics[layer]['correlations'] if np.isfinite(c) and not np.isnan(c)]
                if valid_corrs:
                    filtered_corr_data[layer] = {
                        'correlations': valid_corrs,
                        'draft_layer_idx': layer_metrics[layer]['draft_layer_idx']
                    }
            
            if filtered_corr_data:
                layers = sorted(filtered_corr_data.keys())
                avg_correlations = [np.mean(filtered_corr_data[layer]['correlations']) for layer in layers]
                std_correlations = [np.std(filtered_corr_data[layer]['correlations']) for layer in layers]
                
                x_pos = np.arange(len(layers))
                plt.bar(x_pos, avg_correlations, yerr=std_correlations, capsize=5,
                       alpha=0.7, color='lightgreen', edgecolor='darkgreen')
                
                plt.xlabel('Verifier Layer Index')
                plt.ylabel('Average Attention Correlation')
                plt.title('Average Attention Correlation by Layer Across All Samples')
                plt.xticks(x_pos, [f'L{layer}' for layer in layers])
                plt.grid(True, alpha=0.3, axis='y')
                
                # Add draft layer mapping info
                for i, layer in enumerate(layers):
                    draft_layer = filtered_corr_data[layer]['draft_layer_idx']
                    plt.text(i, avg_correlations[i] + std_correlations[i] + 0.01,
                            f'→D{draft_layer}', ha='center', va='bottom', fontsize=8)
                
                plt.tight_layout()
                plt.savefig(os.path.join(output_dir, 'correlation_by_layer.png'), dpi=300, bbox_inches='tight')
                plt.close()
            else:
                print("Warning: No valid correlation data for layer plots, skipping")
        
        # Plot 3: Overall KL Divergence Distribution
        if overall_kl_divs:
            plt.figure(figsize=(10, 6))
            
            # Additional filtering and bounds checking
            valid_kl_divs = [d for d in overall_kl_divs if np.isfinite(d) and not np.isnan(d)]
            
            if valid_kl_divs:
                # Ensure we have finite bounds for the histogram
                min_val = np.min(valid_kl_divs)
                max_val = np.max(valid_kl_divs)
                
                if np.isfinite(min_val) and np.isfinite(max_val) and min_val < max_val:
                    plt.hist(valid_kl_divs, bins=20, alpha=0.7, color='orange', edgecolor='darkorange')
                    plt.axvline(np.mean(valid_kl_divs), color='red', linestyle='--', 
                               label=f'Mean: {np.mean(valid_kl_divs):.4f}')
                    plt.axvline(np.median(valid_kl_divs), color='blue', linestyle='--',
                               label=f'Median: {np.median(valid_kl_divs):.4f}')
                    
                    plt.xlabel('Average KL Divergence per Sample')
                    plt.ylabel('Frequency')
                    plt.title('Distribution of Overall KL Divergence Across Samples')
                    plt.legend()
                    plt.grid(True, alpha=0.3)
                    
                    plt.tight_layout()
                    plt.savefig(os.path.join(output_dir, 'overall_kl_divergence_distribution.png'), dpi=300, bbox_inches='tight')
                    plt.close()
                else:
                    print("Warning: Invalid bounds for KL divergence histogram, skipping plot")
            else:
                print("Warning: No valid KL divergence values for histogram, skipping plot")
        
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
    parser = argparse.ArgumentParser(description='Analyze last token attention mapping quality between draft and verifier models')
    parser.add_argument('--draft_model', default='TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T', 
                       help='Draft model name')
    parser.add_argument('--verifier_model', default='meta-llama/Llama-2-7b-hf', 
                       help='Verifier model name')
    parser.add_argument('--mapping_file', required=True, 
                       help='Path to layer mapping JSON file')
    parser.add_argument('--data_path', default='../data/longbench/gov_report.jsonl', 
                       help='Path to dataset')
    parser.add_argument('--output_dir', default='../output/attention_mapping_results', 
                       help='Output directory for results')
    parser.add_argument('--num_samples', type=int, default=100, 
                       help='Number of samples to analyze')
    parser.add_argument('--top_k', type=int, default=100, 
                       help='Number of top attention tokens to consider for the last token')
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
            
            # Validate results before adding
            if results and 'layer_analysis' in results and results['layer_analysis']:
                # Check if we have valid KL divergence values
                has_valid_data = False
                for layer_data in results['layer_analysis'].values():
                    if 'kl_divergence' in layer_data and np.isfinite(layer_data['kl_divergence']):
                        has_valid_data = True
                        break
                
                if has_valid_data:
                    all_results.append(results)
                    
                    # Create individual plots for this sample
                    sample_output_dir = os.path.join(args.output_dir, f'sample_{i+1}')
                    analyzer.create_attention_comparison_plots(results, sample_output_dir, i)
                    
                    # Print summary for this sample
                    print(f"\nSample {i+1} Results:")
                    if 'overall_metrics' in results:
                        avg_kl = results['overall_metrics'].get('average_kl_divergence', float('nan'))
                        if np.isfinite(avg_kl):
                            print(f"  Average KL Divergence: {avg_kl:.4f}")
                        else:
                            print(f"  Average KL Divergence: Invalid (NaN/Inf)")
                        
                        coverage = results['overall_metrics'].get('mapping_coverage', 0.0)
                        print(f"  Mapping Coverage: {coverage:.2%}")
                    
                    # Print layer-wise metrics
                    for verifier_layer_idx, layer_data in results['layer_analysis'].items():
                        kl_div = layer_data.get('kl_divergence', float('nan'))
                        corr = layer_data.get('attention_correlation', float('nan'))
                        
                        kl_str = f"{kl_div:.4f}" if np.isfinite(kl_div) else "Invalid"
                        corr_str = f"{corr:.3f}" if np.isfinite(corr) else "Invalid"
                        
                        print(f"  Layer {verifier_layer_idx} → {layer_data['draft_layer_idx']}: "
                              f"KL={kl_str}, Corr={corr_str}")
                else:
                    print(f"Sample {i+1}: No valid KL divergence data, skipping...")
            else:
                print(f"Sample {i+1}: Invalid or empty results, skipping...")
            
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
            
            # Final validation: check if we have any valid KL divergence data
            has_any_valid_data = False
            for result in all_results:
                if 'overall_metrics' in result:
                    avg_kl = result['overall_metrics'].get('average_kl_divergence', float('nan'))
                    if np.isfinite(avg_kl):
                        has_any_valid_data = True
                        break
            
            if has_any_valid_data:
                try:
                    aggregated_dir = os.path.join(args.output_dir, 'aggregated')
                    analyzer.create_aggregated_plots(all_results, aggregated_dir)
                    print("Aggregated plots created successfully")
                        
                except Exception as e:
                    print(f"Error creating aggregated analysis: {e}")
                    import traceback
                    traceback.print_exc()
            else:
                print("Warning: No valid KL divergence data found in any results, skipping aggregated plots")
        elif len(all_results) == 1:
            print("\nOnly one valid result found, skipping aggregated analysis")
        else:
            print("\nNo valid results found, skipping aggregated analysis")
    
    print(f"\nLast token attention analysis complete! Results saved to {args.output_dir}")
    print(f"Processed {len(all_results)} samples successfully")


if __name__ == "__main__":
    main()
