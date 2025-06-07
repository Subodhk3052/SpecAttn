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
import seaborn as sns
from datasets import load_dataset
from tqdm import tqdm
import pandas as pd
from typing import Dict, List, Tuple, Optional

class SimpleLlamaModel(nn.Module):
    """Simplified Llama model for attention analysis without KV caching."""
    
    def __init__(self, model_name: str):
        super().__init__()
        self.model = LlamaForCausalLM.from_pretrained(
            model_name, 
            torch_dtype=torch.float16,
            device_map="auto"
        )
        self.config = self.model.config
        
    def forward(self, input_ids: torch.Tensor, custom_masks: Optional[Dict[int, torch.Tensor]] = None) -> Dict:
        """
        Forward pass with optional custom attention masks per layer.
        
        Args:
            input_ids: Input token IDs [batch_size, seq_len]
            custom_masks: Dict mapping layer_idx to custom attention mask [batch_size, seq_len, seq_len] 
                         or None for causal masks on all layers
            
        Returns:
            Dict with logits and attention weights
        """
        batch_size, seq_len = input_ids.shape
        
        # Get embeddings
        hidden_states = self.model.model.embed_tokens(input_ids)
        
        # Create position IDs and embeddings following the original implementation
        position_ids = torch.arange(seq_len, device=input_ids.device).unsqueeze(0).expand(batch_size, -1)
        position_embeddings = self.model.model.rotary_emb(hidden_states, position_ids)
        
        all_attentions = []
        
        # Forward through layers
        for layer_idx, layer in enumerate(self.model.model.layers):

            # Pre-attention norm
            residual = hidden_states
            normed_hidden_states = layer.input_layernorm(hidden_states)
            
            # Get custom mask for this layer if available
            layer_mask = custom_masks.get(layer_idx) if custom_masks else None
            # Self attention with layer-specific custom mask
            attn_output, attn_weights = self._attention_forward(
                layer.self_attn, 
                normed_hidden_states, 
                position_embeddings,
                layer_mask
            )
            
            # Residual connection
            hidden_states = residual + attn_output
            all_attentions.append(attn_weights)
            
            # MLP with residual connection
            residual = hidden_states
            normed_hidden_states = layer.post_attention_layernorm(hidden_states)
            mlp_output = layer.mlp(normed_hidden_states)
            hidden_states = residual + mlp_output

        
        # Final norm and projection
        hidden_states = self.model.model.norm(hidden_states)
        logits = self.model.lm_head(hidden_states)
        
        return {
            'logits': logits,
            'attentions': all_attentions,
            'hidden_states': hidden_states
        }
    
    def _attention_forward(self, attention_layer, hidden_states, position_embeddings, custom_mask=None):
        """Custom attention forward with mask support."""
        batch_size, seq_len, hidden_size = hidden_states.shape
        
        # Project to Q, K, V
        query_states = attention_layer.q_proj(hidden_states)
        key_states = attention_layer.k_proj(hidden_states)
        value_states = attention_layer.v_proj(hidden_states)
        
        # Reshape for multi-head attention - use the same pattern as original
        query_states = query_states.view(batch_size, seq_len, attention_layer.num_heads, attention_layer.head_dim).transpose(1, 2)
        key_states = key_states.view(batch_size, seq_len, attention_layer.num_key_value_heads, attention_layer.head_dim).transpose(1, 2)
        value_states = value_states.view(batch_size, seq_len, attention_layer.num_key_value_heads, attention_layer.head_dim).transpose(1, 2)
        
        # Apply rotary embeddings using the correct implementation
        cos, sin = position_embeddings
        query_states, key_states = self._apply_rotary_pos_emb(query_states, key_states, cos, sin)
        
        # Repeat KV heads if needed (for GQA) - use repeat_kv function
        if attention_layer.num_key_value_heads != attention_layer.num_heads:
            key_states = key_states.repeat_interleave(attention_layer.num_heads // attention_layer.num_key_value_heads, dim=1)
            value_states = value_states.repeat_interleave(attention_layer.num_heads // attention_layer.num_key_value_heads, dim=1)
        
        # Compute attention scores
        attn_weights = torch.matmul(query_states, key_states.transpose(2, 3)) / math.sqrt(attention_layer.head_dim)
        
        # Apply mask
        if custom_mask is not None:
            # Expand custom mask for heads: [batch, heads, seq_len, seq_len]
            if custom_mask.dim() == 3:  # [batch, seq_len, seq_len]
                custom_mask = custom_mask.unsqueeze(1).expand(-1, attention_layer.num_heads, -1, -1)
            attn_weights = attn_weights.masked_fill(~custom_mask, float('-inf'))
        else:
            # Apply causal mask
            causal_mask = torch.triu(torch.ones(seq_len, seq_len, device=hidden_states.device), diagonal=1).bool()
            attn_weights = attn_weights.masked_fill(causal_mask, float('-inf'))
        
        # Softmax
        tmp_attn_weights = attn_weights.clone()
        attn_weights = F.softmax(attn_weights, dim=-1)
        if torch.isnan(attn_weights).any():
            breakpoint()
        
        # Apply attention to values
        attn_output = torch.matmul(attn_weights, value_states)
        
        # Reshape and project
        attn_output = attn_output.transpose(1, 2).contiguous().view(batch_size, seq_len, hidden_size)
        attn_output = attention_layer.o_proj(attn_output)
        
        return attn_output, attn_weights
    
    def _apply_rotary_pos_emb(self, q, k, cos, sin):
        """Apply rotary position embeddings using the transformers implementation."""
        # Import the actual function from transformers
        from transformers.models.llama.modeling_llama import apply_rotary_pos_emb
        
        # Apply rotary embeddings with the correct unsqueeze dimension
        q_embed, k_embed = apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1)
        return q_embed, k_embed


class AttentionSparsityAnalyzer:
    """Analyzer for studying attention sparsity effects."""
    
    def __init__(self, draft_model_name: str, target_model_name: str, mapping_file: str, device: str = "cuda"):
        self.device = device
        
        # Load models
        print(f"Loading draft model: {draft_model_name}")
        self.draft_model = SimpleLlamaModel(draft_model_name)
        
        print(f"Loading target model: {target_model_name}")
        self.target_model = SimpleLlamaModel(target_model_name)
        
        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(target_model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # Load layer mapping and reverse it
        with open(mapping_file, 'r') as f:
            draft_to_target_mapping = json.load(f)
        
        # Reverse the mapping: target_layer_idx -> draft_layer_idx
        self.layer_mapping = {}
        for draft_idx, target_indices in draft_to_target_mapping.items():
            draft_idx = int(draft_idx)
            for target_idx in target_indices:
                self.layer_mapping[target_idx] = draft_idx
        
        print(f"Loaded and reversed mapping: {self.layer_mapping}")
    
    def create_sparse_mask(self, attention_weights: torch.Tensor, p: float) -> torch.Tensor:
        """
        Create sparse attention mask based on draft model attention and nucleus sampling.
        
        Args:
            attention_weights: Attention weights [batch, heads, seq_len, seq_len]
            p: Nucleus sampling threshold
            
        Returns:
            Sparse mask [batch, seq_len, seq_len]
        """
        batch_size, num_heads, seq_len, _ = attention_weights.shape
        
        # Average across heads
        avg_attention = attention_weights.mean(dim=1)  # [batch, seq_len, seq_len]
        
        # For each query position, apply nucleus sampling to key positions
        sparse_mask = torch.zeros_like(avg_attention, dtype=torch.bool)
        
        for b in range(batch_size):
            for q in range(seq_len):
                # Get attention scores for this query position
                scores = avg_attention[b, q, :q+1]  # Only consider causal positions
                
                if scores.numel() == 0:
                    continue
                
                # Sort and apply nucleus sampling
                sorted_scores, sorted_indices = torch.sort(scores, descending=True)
                cumsum_scores = torch.cumsum(F.softmax(sorted_scores, dim=-1), dim=-1)
                
                # Find cutoff
                cutoff_idx = torch.searchsorted(cumsum_scores, p)
                cutoff_idx = min(cutoff_idx.item() + 1, len(sorted_scores))  # Include at least one token
                
                # Set mask
                selected_indices = sorted_indices[:cutoff_idx]
                sparse_mask[b, q, selected_indices] = True
        
        return sparse_mask
    
    def analyze_sparsity_vs_tokens(self, input_ids: torch.Tensor, p_values: List[float]) -> Dict:
        """Analyze how sparsity affects number of selected tokens."""
        results = {'p_values': p_values, 'avg_tokens_selected': [], 'causal_tokens': []}
        
        batch_size, seq_len = input_ids.shape
        causal_tokens = sum(range(1, seq_len + 1))  # Triangular number
        
        # Get draft model attention
        with torch.no_grad():
            draft_outputs = self.draft_model(input_ids)
            draft_attentions = draft_outputs['attentions']
        
        for p in p_values:
            total_selected = 0
            num_mapped_layers = 0
            
            for target_layer_idx in range(len(self.target_model.model.model.layers)):
                if target_layer_idx in self.layer_mapping:
                    draft_layer_idx = self.layer_mapping[target_layer_idx]
                    if draft_layer_idx < len(draft_attentions):
                        sparse_mask = self.create_sparse_mask(draft_attentions[draft_layer_idx], p)
                        total_selected += sparse_mask.sum().item()
                        num_mapped_layers += 1
            
            if num_mapped_layers > 0:
                avg_selected = total_selected / num_mapped_layers
            else:
                avg_selected = 0
            
            results['avg_tokens_selected'].append(avg_selected)
            results['causal_tokens'].append(causal_tokens)
        
        return results
    
    def analyze_output_distribution(self, input_ids: torch.Tensor, p_values: List[float]) -> Dict:
        """Analyze how sparsity affects output token distribution."""
        results = {}
        
        # Get baseline (causal mask) output
        with torch.no_grad():
            baseline_outputs = self.target_model(input_ids)
            baseline_logits = baseline_outputs['logits'][:, -1, :]  # Last token logits
            baseline_probs = F.softmax(baseline_logits, dim=-1)
        
        # Get draft model attention for creating masks
        with torch.no_grad():
            draft_outputs = self.draft_model(input_ids)
            draft_attentions = draft_outputs['attentions']
        
        results['baseline_probs'] = baseline_probs.cpu()
        results['sparse_probs'] = {}
        
        for p in p_values:
            # Create custom masks for each mapped layer
            custom_masks = {}
            for target_layer_idx in range(len(self.target_model.model.model.layers)):
                if target_layer_idx in self.layer_mapping:
                    draft_layer_idx = self.layer_mapping[target_layer_idx]
                    if draft_layer_idx < len(draft_attentions):
                        custom_masks[target_layer_idx] = self.create_sparse_mask(draft_attentions[draft_layer_idx], p)
            
            # Forward with sparse masks
            with torch.no_grad():
                sparse_outputs = self.target_model(input_ids, custom_masks=custom_masks)
                sparse_logits = sparse_outputs['logits'][:, -1, :]
                sparse_probs = F.softmax(sparse_logits, dim=-1)
            
            results['sparse_probs'][p] = sparse_probs.cpu()
        
        return results
    
    def analyze_topk_accuracy(self, dataset_texts: List[str], p_values: List[float], k_values: List[int] = [1, 5, 10]) -> Dict:
        """Analyze how sparse masks affect top-k accuracy compared to causal masks."""
        results = {
            'p_values': p_values,
            'k_values': k_values, 
            'causal_accuracies': {k: [] for k in k_values},
            'sparse_accuracies': {p: {k: [] for k in k_values} for p in p_values}
        }
        
        for text in tqdm(dataset_texts, desc="Analyzing top-k accuracy"):
            # Tokenize
            tokens = self.tokenizer(text, return_tensors='pt', truncation=True, max_length=512)
            input_ids = tokens['input_ids'].to(self.device)
            
            if input_ids.shape[1] < 2:  # Need at least 2 tokens
                continue
            
            # Use all but last token as input, last token as target
            input_seq = input_ids[:, :-1]
            target_token = input_ids[:, -1]
            
            # Get causal mask baseline
            with torch.no_grad():
                causal_outputs = self.target_model(input_seq)
                causal_logits = causal_outputs['logits'][:, -1, :]  # Last position logits
                
                # Calculate causal mask accuracies
                for k in k_values:
                    top_k_tokens = torch.topk(causal_logits, k, dim=-1).indices
                    is_correct = (target_token.unsqueeze(1) == top_k_tokens).any(dim=1)
                    results['causal_accuracies'][k].append(is_correct.float().mean().item())
            
            # Get draft model attention for creating sparse masks
            with torch.no_grad():
                draft_outputs = self.draft_model(input_seq)
                draft_attentions = draft_outputs['attentions']
            
            # Test each p value
            for p in p_values:
                # Create custom masks for each mapped layer
                custom_masks = {}
                for target_layer_idx in range(len(self.target_model.model.model.layers)):
                    if target_layer_idx in self.layer_mapping:
                        draft_layer_idx = self.layer_mapping[target_layer_idx]
                        if draft_layer_idx < len(draft_attentions):
                            custom_masks[target_layer_idx] = self.create_sparse_mask(draft_attentions[draft_layer_idx], p)
                
                # Get sparse mask predictions
                with torch.no_grad():
                    sparse_outputs = self.target_model(input_seq, custom_masks=custom_masks)
                    sparse_logits = sparse_outputs['logits'][:, -1, :]
                    
                    # Calculate sparse mask accuracies
                    for k in k_values:
                        top_k_tokens = torch.topk(sparse_logits, k, dim=-1).indices
                        is_correct = (target_token.unsqueeze(1) == top_k_tokens).any(dim=1)
                        results['sparse_accuracies'][p][k].append(is_correct.float().mean().item())
        
        # Calculate average accuracies
        for k in k_values:
            results['causal_accuracies'][k] = np.mean(results['causal_accuracies'][k])
        
        for p in p_values:
            for k in k_values:
                results['sparse_accuracies'][p][k] = np.mean(results['sparse_accuracies'][p][k])
        
        return results


def load_dataset_texts(data_path: str, num_samples: int = 100, max_length: int = 512) -> List[str]:
    """Load text dataset."""
    if data_path.endswith('.jsonl'):
        texts = []
        with open(data_path, 'r') as f:
            for i, line in enumerate(f):
                if i >= num_samples:
                    break
                data = json.loads(line)
                # Adapt this based on your dataset format
                if 'text' in data:
                    texts.append(" ".join(data['text'].split(' ')[:max_length]))
                elif 'context' in data:
                    texts.append(" ".join(data['context'].split(' ')[:max_length]))
                else:
                    # Try to find any text field
                    text_fields = [v for v in data.values() if isinstance(v, str)]
                    if text_fields:
                        texts.append(text_fields[0])
        return texts
    else:
        # Try loading with datasets library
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


def plot_results(results: Dict, output_dir: str):
    """Create visualization plots."""
    os.makedirs(output_dir, exist_ok=True)
    
    # Plot 1: Sparsity vs Tokens Selected
    if 'sparsity_results' in results:
        plt.figure(figsize=(10, 6))
        sparsity_data = results['sparsity_results']
        plt.plot(sparsity_data['p_values'], sparsity_data['avg_tokens_selected'], 'b-o', label='Sparse Mask')
        plt.axhline(y=sparsity_data['causal_tokens'][0], color='r', linestyle='--', label='Causal Mask')
        plt.xlabel('Nucleus Sampling Threshold (p)')
        plt.ylabel('Average Tokens Selected')
        plt.title('Effect of Sparsity on Token Selection')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.savefig(os.path.join(output_dir, 'sparsity_vs_tokens.png'), dpi=300, bbox_inches='tight')
        plt.close()
    
    # Plot 2: Output Distributions
    if 'distribution_results' in results:
        dist_data = results['distribution_results']
        baseline_probs = dist_data['baseline_probs'][0]  # First batch
        
        # Sort by baseline probabilities
        sorted_indices = torch.argsort(baseline_probs, descending=True)
        sorted_baseline = baseline_probs[sorted_indices]
        
        for p, sparse_probs in dist_data['sparse_probs'].items():
            plt.figure(figsize=(12, 6))
            sorted_sparse = sparse_probs[0][sorted_indices]  # First batch, sorted by baseline
            
            x_axis = range(len(sorted_baseline))
            plt.plot(x_axis, sorted_baseline.numpy(), 'b-', label='Causal Mask', alpha=0.7)
            plt.plot(x_axis, sorted_sparse.numpy(), 'r-', label=f'Sparse Mask (p={p})', alpha=0.7)
            
            plt.xlabel('Vocabulary (sorted by causal mask probability)')
            plt.ylabel('Probability')
            plt.title(f'Output Distribution Comparison (p={p})')
            plt.legend()
            plt.yscale('log')
            plt.grid(True, alpha=0.3)
            plt.savefig(os.path.join(output_dir, f'distribution_p_{p}.png'), dpi=300, bbox_inches='tight')
            plt.close()
    
    # Plot 3: Top-k Accuracy Comparison
    if 'accuracy_results' in results:
        acc_data = results['accuracy_results']
        k_values = acc_data['k_values']
        p_values = acc_data['p_values']
        
        # Create subplots for each k value
        fig, axes = plt.subplots(1, len(k_values), figsize=(5*len(k_values), 6))
        if len(k_values) == 1:
            axes = [axes]
        
        for i, k in enumerate(k_values):
            ax = axes[i]
            
            # Get causal accuracy for this k
            causal_acc = acc_data['causal_accuracies'][k]
            
            # Get sparse accuracies for each p
            sparse_accs = [acc_data['sparse_accuracies'][p][k] for p in p_values]
            
            # Plot comparison
            x_pos = range(len(p_values) + 1)
            accs = [causal_acc] + sparse_accs
            labels = ['Causal'] + [f'p={p}' for p in p_values]
            colors = ['blue'] + ['red'] * len(p_values)
            
            bars = ax.bar(x_pos, accs, color=colors, alpha=0.7)
            ax.set_xlabel('Attention Mask Type')
            ax.set_ylabel(f'Top-{k} Accuracy')
            ax.set_title(f'Top-{k} Accuracy: Causal vs Sparse Masks')
            ax.set_xticks(x_pos)
            ax.set_xticklabels(labels, rotation=45)
            ax.grid(True, alpha=0.3, axis='y')
            
            # Add value labels on bars
            for bar, acc in zip(bars, accs):
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height + 0.005,
                       f'{acc:.3f}', ha='center', va='bottom', fontsize=9)
        
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'topk_accuracy_comparison.png'), dpi=300, bbox_inches='tight')
        plt.close()
        
        # Also create a summary plot showing accuracy degradation
        plt.figure(figsize=(12, 6))
        for k in k_values:
            causal_acc = acc_data['causal_accuracies'][k]
            sparse_accs = [acc_data['sparse_accuracies'][p][k] for p in p_values]
            degradations = [(causal_acc - sparse_acc) / causal_acc * 100 for sparse_acc in sparse_accs]
            
            plt.plot(p_values, degradations, 'o-', label=f'Top-{k}', linewidth=2, markersize=6)
        
        plt.xlabel('Nucleus Sampling Threshold (p)')
        plt.ylabel('Accuracy Degradation (%)')
        plt.title('Accuracy Degradation: Sparse vs Causal Masks')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.axhline(y=0, color='black', linestyle='--', alpha=0.5)
        
        # Add value annotations
        for k in k_values:
            causal_acc = acc_data['causal_accuracies'][k]
            sparse_accs = [acc_data['sparse_accuracies'][p][k] for p in p_values]
            degradations = [(causal_acc - sparse_acc) / causal_acc * 100 for sparse_acc in sparse_accs]
            for p, deg in zip(p_values, degradations):
                plt.annotate(f'{deg:.1f}%', (p, deg), textcoords="offset points", 
                           xytext=(0,10), ha='center', fontsize=8)
        
        plt.savefig(os.path.join(output_dir, 'accuracy_degradation.png'), dpi=300, bbox_inches='tight')
        plt.close()

def main():
    parser = argparse.ArgumentParser(description='Analyze attention sparsity effects')
    parser.add_argument('--draft_model', default='JackFram/llama-160m', help='Draft model name')
    parser.add_argument('--target_model', default='meta-llama/Llama-2-7b-hf', help='Target model name')
    parser.add_argument('--mapping_file', default="../specattn/monotonic_mappings/monotonic_best_mapping.json", help='Path to layer mapping JSON file')
    parser.add_argument('--data_path', default="../data/longbench/gov_report.jsonl", help='Path to dataset')
    parser.add_argument('--output_dir', default='./results', help='Output directory for results')
    parser.add_argument('--num_samples', type=int, default=100, help='Number of samples to analyze')
    parser.add_argument('--p_values', nargs='+', type=float, default=[0.8], 
                       help='List of p values for nucleus sampling')
    parser.add_argument('--k_values', nargs='+', type=int, default=[1, 5, 10], 
                       help='List of k values for top-k accuracy')
    args = parser.parse_args()
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Initialize analyzer
    analyzer = AttentionSparsityAnalyzer(
        args.draft_model, 
        args.target_model, 
        args.mapping_file
    )
    
    # Load dataset
    print(f"Loading dataset from {args.data_path}")
    texts = load_dataset_texts(args.data_path, args.num_samples)
    print(f"Loaded {len(texts)} texts")
    
    if not texts:
        print("No texts loaded. Exiting.")
        return
    
    # Use first text for sparsity and distribution analysis
    sample_text = texts[-1]
    tokens = analyzer.tokenizer(sample_text, return_tensors='pt', truncation=True, max_length=512)
    input_ids = tokens['input_ids'].cuda()
    
    results = {}
    
    # Analysis 1: Sparsity vs Tokens
    print("Analyzing sparsity vs tokens selected...")
    results['sparsity_results'] = analyzer.analyze_sparsity_vs_tokens(input_ids, args.p_values)
    
    # Analysis 2: Output Distribution
    print("Analyzing output distributions...")
    results['distribution_results'] = analyzer.analyze_output_distribution(input_ids, args.p_values)
    
    # Analysis 3: Top-k Accuracy
    # print("Analyzing top-k accuracy...")
    # results['accuracy_results'] = analyzer.analyze_topk_accuracy(texts[:args.num_samples], args.p_values, args.k_values)
    
    # Save results
    results_file = os.path.join(args.output_dir, 'analysis_results.json')
    
    # Convert tensors to lists for JSON serialization
    json_results = {}
    for key, value in results.items():
        if key == 'distribution_results':
            json_results[key] = {
                'baseline_probs': value['baseline_probs'].tolist(),
                'sparse_probs': {str(p): probs.tolist() for p, probs in value['sparse_probs'].items()}
            }
        else:
            json_results[key] = value
    
    with open(results_file, 'w') as f:
        json.dump(json_results, f, indent=2)
    
    # Create plots
    print("Creating plots...")
    plot_results(results, args.output_dir)
    
    # Print summary
    print(f"\nAnalysis complete! Results saved to {args.output_dir}")
    print("\nSummary:")
    print(f"- Sparsity analysis: {len(args.p_values)} p-values tested")
    print(f"- Distribution analysis: {len(args.p_values)} comparisons generated")
    
    # Print accuracy comparison summary
    acc_results = results['accuracy_results']
    print(f"- Top-k accuracy comparison:")
    print(f"  Causal mask accuracies: {acc_results['causal_accuracies']}")
    for p in args.p_values:
        print(f"  p={p} sparse mask accuracies: {acc_results['sparse_accuracies'][p]}")
        
    # Print degradation summary
    print(f"\n- Accuracy degradation (sparse vs causal):")
    for k in args.k_values:
        causal_acc = acc_results['causal_accuracies'][k]
        print(f"  Top-{k}:")
        for p in args.p_values:
            sparse_acc = acc_results['sparse_accuracies'][p][k]
            degradation = (causal_acc - sparse_acc) / causal_acc * 100
            print(f"    p={p}: {degradation:.2f}% degradation")

if __name__ == "__main__":
    main()