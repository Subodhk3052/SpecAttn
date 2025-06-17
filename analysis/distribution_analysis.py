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
        attn_weights = F.softmax(attn_weights, dim=-1)
        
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
    
    def analyze_layerwise_attention(self, input_ids: torch.Tensor) -> Dict:
        """
        Analyze attention weight distributions as seen by the last token across all layers (draft model only).
        
        Args:
            input_ids: Input token IDs [batch_size, seq_len]
            
        Returns:
            Dict with layerwise attention data
        """
        print("Analyzing layerwise attention distributions...")
        
        # Get draft model attention
        with torch.no_grad():
            draft_outputs = self.draft_model(input_ids)
            draft_attentions = draft_outputs['attentions']
        
        batch_size, seq_len = input_ids.shape
        last_token_idx = seq_len - 1
        
        results = {
            'layer_attention_distributions': [],
            'seq_length': seq_len,
            'positions': list(range(seq_len)),
            'tokens': self.tokenizer.convert_ids_to_tokens(input_ids[0].cpu().tolist())
        }
        
        # For each layer, extract attention weights as seen by the last token
        for layer_idx, attention_weights in enumerate(draft_attentions):
            # attention_weights shape: [batch, heads, seq_len, seq_len]
            # Get attention from last token to all tokens (the last row of attention matrix)
            last_token_attention = attention_weights[0, :, last_token_idx, :]  # [heads, seq_len]
            
            # Average across heads
            avg_attention = last_token_attention.mean(dim=0).cpu().numpy()  # [seq_len]
            
            results['layer_attention_distributions'].append(avg_attention)
        
        return results
    
    def analyze_perplexity_by_position(self, dataset_texts: List[str], p_values: List[float], max_length: int = 256) -> Dict:
        """
        Analyze perplexity at each position for different sparsity levels.
        
        Args:
            dataset_texts: List of text samples
            p_values: List of nucleus sampling thresholds
            max_length: Maximum sequence length to analyze
            
        Returns:
            Dict with position-wise perplexity data
        """
        print("Analyzing perplexity by position...")
        
        # Initialize results storage
        position_perplexities = {
            'causal': [],  # List of lists: [position][sample_idx] = perplexity
            'sparse': {p: [] for p in p_values}
        }
        
        valid_samples = 0
        
        for text in tqdm(dataset_texts, desc="Computing perplexities"):
            # Tokenize with truncation
            tokens = self.tokenizer(text, return_tensors='pt', truncation=True, max_length=max_length + 1)
            input_ids = tokens['input_ids'].to(self.device)
            
            if input_ids.shape[1] < 3:  # Need at least 3 tokens for meaningful analysis
                continue
            
            seq_len = input_ids.shape[1]
            
            # Get causal baseline perplexities
            with torch.no_grad():
                causal_outputs = self.target_model(input_ids)
                causal_logits = causal_outputs['logits']  # [batch, seq_len, vocab_size]
                
                # Compute log probabilities for each position
                causal_log_probs = F.log_softmax(causal_logits, dim=-1)
                
                # Extract log probabilities of actual next tokens
                causal_position_perplexities = []
                for pos in range(seq_len - 1):  # Don't include last position (no next token)
                    true_token = input_ids[0, pos + 1]
                    log_prob = causal_log_probs[0, pos, true_token].item()
                    perplexity = -log_prob  # Negative log probability
                    causal_position_perplexities.append(perplexity)
            
            # Get draft model attention for creating sparse masks
            with torch.no_grad():
                draft_outputs = self.draft_model(input_ids)
                draft_attentions = draft_outputs['attentions']
            
            # Compute sparse perplexities for each p value
            sparse_position_perplexities = {p: [] for p in p_values}
            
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
                    sparse_logits = sparse_outputs['logits']
                    sparse_log_probs = F.log_softmax(sparse_logits, dim=-1)
                    
                    # Extract perplexities for each position
                    for pos in range(seq_len - 1):
                        true_token = input_ids[0, pos + 1]
                        log_prob = sparse_log_probs[0, pos, true_token].item()
                        perplexity = -log_prob
                        sparse_position_perplexities[p].append(perplexity)
            
            # Store results, padding shorter sequences to match max length
            max_pos = min(len(causal_position_perplexities), max_length - 1)
            
            # Initialize position lists if first sample
            if valid_samples == 0:
                for pos in range(max_length - 1):
                    position_perplexities['causal'].append([])
                    for p in p_values:
                        position_perplexities['sparse'][p].append([])
            
            # Add perplexities for this sample
            for pos in range(max_pos):
                position_perplexities['causal'][pos].append(causal_position_perplexities[pos])
                for p in p_values:
                    if pos < len(sparse_position_perplexities[p]):
                        position_perplexities['sparse'][p][pos].append(sparse_position_perplexities[p][pos])
            
            valid_samples += 1
        
        # Compute average perplexities across all samples for each position
        results = {
            'positions': list(range(1, max_length)),  # Position 1 to max_length-1 (predicting tokens 1 to max_length-1)
            'causal_perplexities': [],
            'sparse_perplexities': {p: [] for p in p_values},
            'p_values': p_values,
            'num_samples': valid_samples
        }
        
        for pos in range(max_length - 1):
            if pos > len(position_perplexities['causal']):
                break
            if position_perplexities['causal'][pos]:  # If we have data for this position
                causal_avg = np.mean(position_perplexities['causal'][pos])
                results['causal_perplexities'].append(causal_avg)
                
                for p in p_values:
                    if position_perplexities['sparse'][p][pos]:
                        sparse_avg = np.mean(position_perplexities['sparse'][p][pos])
                        results['sparse_perplexities'][p].append(sparse_avg)
                    else:
                        results['sparse_perplexities'][p].append(None)
            else:
                results['causal_perplexities'].append(None)
                for p in p_values:
                    results['sparse_perplexities'][p].append(None)
        
        # Remove trailing None values
        def trim_nones(lst):
            while lst and lst[-1] is None:
                lst.pop()
            return lst
        
        results['causal_perplexities'] = trim_nones(results['causal_perplexities'])
        for p in p_values:
            results['sparse_perplexities'][p] = trim_nones(results['sparse_perplexities'][p])
        
        # Update positions to match trimmed data
        results['positions'] = results['positions'][:len(results['causal_perplexities'])]
        
        return results


def load_dataset_texts(data_path: str, num_samples: int = 100) -> List[str]:
    """Load text dataset."""
    if data_path.endswith('.jsonl'):
        texts = []
        with open(data_path, 'r') as f:
            for i, line in enumerate(f):
                if num_samples > 0 and i >= num_samples:
                    break
                data = json.loads(line)
                # Adapt this based on your dataset format
                if 'text' in data:
                    texts.append(data['text'])
                elif 'context' in data:
                    texts.append(data['context'])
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
    
    # NEW Plot 4: Layerwise Attention Distribution
    if 'layerwise_results' in results:
        layerwise_data = results['layerwise_results']
        layer_distributions = layerwise_data['layer_attention_distributions']
        positions = layerwise_data['positions']
        tokens = layerwise_data.get('tokens', [f'Token_{i}' for i in positions])
        
        # Calculate the number of layers and create subplots
        num_layers = len(layer_distributions)
        
        # Determine subplot layout (try to make it roughly square)
        cols = int(np.ceil(np.sqrt(num_layers)))
        rows = int(np.ceil(num_layers / cols))
        
        fig, axes = plt.subplots(rows, cols, figsize=(4*cols, 3*rows))
        if rows == 1 and cols == 1:
            axes = [axes]
        elif rows == 1 or cols == 1:
            axes = axes.flatten()
        else:
            axes = axes.flatten()
        
        # Plot each layer's attention distribution
        for layer_idx, attention_dist in enumerate(layer_distributions):
            ax = axes[layer_idx] if layer_idx < len(axes) else None
            if ax is None:
                break
                
            # Create bar plot for attention weights
            bars = ax.bar(positions, attention_dist, alpha=0.7, color=plt.cm.viridis(layer_idx / num_layers))
            
            ax.set_title(f'Layer {layer_idx}')
            ax.set_xlabel('Token Position')
            ax.set_ylabel('Attention Weight')
            ax.grid(True, alpha=0.3)
            
            # Add token labels on x-axis (rotate if many tokens)
            if len(tokens) <= 20:
                ax.set_xticks(positions)
                ax.set_xticklabels([f'{i}:{token}' for i, token in enumerate(tokens)], 
                                 rotation=45, ha='right', fontsize=8)
            else:
                # For longer sequences, show only position numbers
                ax.set_xticks(positions[::max(1, len(positions)//10)])
                ax.set_xticklabels([str(i) for i in positions[::max(1, len(positions)//10)]])
            
            # Highlight the last token (the one doing the attending)
            if len(attention_dist) > 0:
                last_bar = bars[-1]
                last_bar.set_color('red')
                last_bar.set_alpha(0.9)
        
        # Hide unused subplots
        for idx in range(num_layers, len(axes)):
            axes[idx].set_visible(False)
        
        plt.suptitle('Attention Distributions as Seen by Last Token (Draft Model)\nRed bar = Last token attending to itself', 
                     fontsize=14, y=0.98)
        plt.tight_layout()
        plt.subplots_adjust(top=0.92)
        plt.savefig(os.path.join(output_dir, 'layerwise_attention_subplots.png'), 
                   dpi=300, bbox_inches='tight')
        plt.close()
        
        # Also create a comprehensive heatmap showing all layers
        plt.figure(figsize=(max(12, len(positions) * 0.3), max(8, num_layers * 0.4)))
        
        # Stack all layer distributions into a matrix
        attention_matrix = np.array(layer_distributions)
        
        # Create heatmap
        ax = sns.heatmap(attention_matrix, 
                        xticklabels=[f'{i}:{token[:10]}' for i, token in enumerate(tokens)] if len(tokens) <= 50 else positions,
                        yticklabels=[f'Layer {i}' for i in range(len(layer_distributions))],
                        cmap='viridis',
                        cbar_kws={'label': 'Attention Weight'},
                        annot=False)
        
        # Rotate x-axis labels for better readability
        plt.xticks(rotation=45, ha='right')
        plt.xlabel('Token Position')
        plt.ylabel('Layer')
        plt.title('Layerwise Attention Heatmap: Last Token Attending to All Tokens (Draft Model)')
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'layerwise_attention_heatmap.png'), 
                   dpi=300, bbox_inches='tight')
        plt.close()
        
        # Create a line plot version as well for easier comparison across layers
        plt.figure(figsize=(14, 8))
        
        # Create a color map for different layers
        colors = plt.cm.viridis(np.linspace(0, 1, len(layer_distributions)))
        
        # Plot attention distribution for each layer
        for layer_idx, attention_dist in enumerate(layer_distributions):
            plt.plot(positions, attention_dist, 
                    color=colors[layer_idx], 
                    label=f'Layer {layer_idx}', 
                    linewidth=1.5, 
                    alpha=0.8,
                    marker='o' if len(positions) <= 50 else None,
                    markersize=3)
        
        plt.xlabel('Token Position')
        plt.ylabel('Attention Weight (from Last Token)')
        plt.title('Layerwise Attention Distribution: Last Token Attending to All Tokens (Draft Model)')
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', ncol=max(1, len(layer_distributions)//20))
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'layerwise_attention_lines.png'), 
                   dpi=300, bbox_inches='tight')
        plt.close()
    
    # NEW Plot 5: Perplexity by Position
    if 'perplexity_results' in results:
        perp_data = results['perplexity_results']
        positions = perp_data['positions']
        causal_perplexities = perp_data['causal_perplexities']
        sparse_perplexities = perp_data['sparse_perplexities']
        p_values = perp_data['p_values']
        
        plt.figure(figsize=(14, 8))
        
        # Plot causal baseline
        plt.plot(positions, causal_perplexities, 
                'b-', linewidth=3, label='Causal Attention', marker='o', markersize=4)
        
        # Plot sparse attention for each p value
        colors = plt.cm.Reds(np.linspace(0.4, 1.0, len(p_values)))
        for i, p in enumerate(p_values):
            sparse_perps = sparse_perplexities[p]
            # Only plot positions where we have data
            valid_positions = [pos for pos, perp in zip(positions, sparse_perps) if perp is not None]
            valid_perplexities = [perp for perp in sparse_perps if perp is not None]
            
            plt.plot(valid_positions, valid_perplexities, 
                    color=colors[i], 
                    linewidth=2, 
                    label=f'Sparse Attention (p={p})', 
                    marker='s', 
                    markersize=3,
                    alpha=0.8)
        
        plt.xlabel('Token Position')
        plt.ylabel('Average Perplexity (-log P)')
        plt.title('Perplexity by Position: Causal vs Sparse Attention\n' + 
                 f'(Draft model attention → Target model, {perp_data["num_samples"]} samples)')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'perplexity_by_position.png'), 
                   dpi=300, bbox_inches='tight')
        plt.close()
        
        # Create a relative perplexity plot (difference from causal)
        plt.figure(figsize=(14, 8))
        
        for i, p in enumerate(p_values):
            sparse_perps = sparse_perplexities[p]
            # Calculate relative perplexity (difference from causal)
            relative_perplexities = []
            relative_positions = []
            
            for pos, causal_perp, sparse_perp in zip(positions, causal_perplexities, sparse_perps):
                if causal_perp is not None and sparse_perp is not None:
                    relative_perplexities.append(sparse_perp - causal_perp)
                    relative_positions.append(pos)
            
            plt.plot(relative_positions, relative_perplexities, 
                    color=colors[i], 
                    linewidth=2, 
                    label=f'Sparse - Causal (p={p})', 
                    marker='s', 
                    markersize=3,
                    alpha=0.8)
        
        plt.axhline(y=0, color='black', linestyle='--', alpha=0.5, label='Causal Baseline')
        plt.xlabel('Token Position')
        plt.ylabel('Perplexity Difference (Sparse - Causal)')
        plt.title('Relative Perplexity: How Sparse Attention Affects Performance by Position')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'relative_perplexity_by_position.png'), 
                   dpi=300, bbox_inches='tight')
        plt.close()


def main():
    parser = argparse.ArgumentParser(description='Analyze attention sparsity effects')
    parser.add_argument('--draft_model', default='JackFram/llama-160m', help='Draft model name')
    parser.add_argument('--target_model', default='meta-llama/Llama-2-7b-hf', help='Target model name')
    parser.add_argument('--mapping_file', default="../specattn/monotonic_mappings/monotonic_best_mapping.json", help='Path to layer mapping JSON file')
    parser.add_argument('--data_path', default="../data/longbench/gov_report.jsonl", help='Path to dataset')
    parser.add_argument('--output_dir', default='./results', help='Output directory for results')
    parser.add_argument('--num_samples', type=int, default=0, help='Number of samples to analyze')
    parser.add_argument('--p_values', nargs='+', type=float, default=[0.5, 0.7, 0.9, 0.95], 
                       help='List of p values for nucleus sampling')
    parser.add_argument('--k_values', nargs='+', type=int, default=[1, 5, 10], 
                       help='List of k values for top-k accuracy')
    parser.add_argument('--max_length', type=int, default=512, 
                       help='Maximum sequence length for perplexity analysis')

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
    args.num_samples = len(texts)
    print(f"Loaded {len(texts)} texts")
    
    if not texts:
        print("No texts loaded. Exiting.")
        return
    
    # Use first text for sparsity and distribution analysis
    sample_text = texts[0]
    tokens = analyzer.tokenizer(sample_text, return_tensors='pt', truncation=True, max_length=args.max_length)
    input_ids = tokens['input_ids'].cuda()
    
    results = {}
    
    # Analysis 1: Sparsity vs Tokens
    print("Analyzing sparsity vs tokens selected...")
    results['sparsity_results'] = analyzer.analyze_sparsity_vs_tokens(input_ids, args.p_values)
    
    # Analysis 2: Output Distribution
    print("Analyzing output distributions...")
    results['distribution_results'] = analyzer.analyze_output_distribution(input_ids, args.p_values)
    
    # Analysis 3: Top-k Accuracy
    print("Analyzing top-k accuracy...")
    results['accuracy_results'] = analyzer.analyze_topk_accuracy(texts[:args.num_samples], args.p_values, args.k_values)
    
    # NEW Analysis 4: Layerwise Attention Distribution
    print("Analyzing layerwise attention distributions...")
    results['layerwise_results'] = analyzer.analyze_layerwise_attention(input_ids)
    
    # NEW Analysis 5: Perplexity by Position
    print("Analyzing perplexity by position...")
    results['perplexity_results'] = analyzer.analyze_perplexity_by_position(
        texts[:args.num_samples], args.p_values, args.max_length
    )
    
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
        elif key == 'accuracy_results':
            # Handle the accuracy results structure
            json_results[key] = {
                'p_values': value['p_values'],
                'k_values': value['k_values'],
                'causal_accuracies': value['causal_accuracies'],
                'sparse_accuracies': {str(p): acc_dict for p, acc_dict in value['sparse_accuracies'].items()}
            }
        elif key == 'layerwise_results':
            # Handle layerwise results
            json_results[key] = {
                'layer_attention_distributions': [dist.tolist() for dist in value['layer_attention_distributions']],
                'seq_length': value['seq_length'],
                'positions': value['positions'],
                'tokens': value.get('tokens', [])
            }
        elif key == 'perplexity_results':
            # Handle perplexity results
            json_results[key] = {
                'positions': value['positions'],
                'causal_perplexities': value['causal_perplexities'],
                'sparse_perplexities': {str(p): perps for p, perps in value['sparse_perplexities'].items()},
                'p_values': value['p_values'],
                'num_samples': value['num_samples']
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
    print(f"- Layerwise analysis: {len(results['layerwise_results']['layer_attention_distributions'])} layers analyzed")
    print(f"- Perplexity analysis: {len(results['perplexity_results']['positions'])} positions, {results['perplexity_results']['num_samples']} samples")
    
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
    
    # Print perplexity summary
    perp_results = results['perplexity_results']
    print(f"\n- Perplexity analysis summary:")
    print(f"  Average causal perplexity: {np.mean([p for p in perp_results['causal_perplexities'] if p is not None]):.3f}")
    for p in args.p_values:
        sparse_perps = [p for p in perp_results['sparse_perplexities'][p] if p is not None]
        if sparse_perps:
            avg_sparse_perp = np.mean(sparse_perps)
            print(f"  Average sparse perplexity (p={p}): {avg_sparse_perp:.3f}")


if __name__ == "__main__":
    main()