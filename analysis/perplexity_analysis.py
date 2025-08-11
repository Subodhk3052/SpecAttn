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
from torch.nn import CrossEntropyLoss

# Import Quest attention function
import sys
sys.path.append('../third_party/Quest/evaluation')
from quest_attention import local_heavy_hitter_mask
TOKEN_BUDGET = 256

class SimpleLlamaModelWithKVCache(nn.Module):
    """Simplified Llama model with explicit KV cache management for analysis."""
    
    def __init__(self, model_name: str, max_gen_len: int = 128, device: str = "cuda", 
                 use_device_map: bool = False, use_quest: bool = False, chunk_size: int = 16):
        super().__init__()
        self.model_name = model_name  # Store the model name
        self.device = device
        self.use_device_map = use_device_map
        self.use_quest = use_quest
        self.chunk_size = chunk_size
        
        # Load model with appropriate device handling
        if use_device_map:
            # For very large models, use device_map but don't move afterwards
            self.model = LlamaForCausalLM.from_pretrained(
                model_name, 
                torch_dtype=torch.float16,
                device_map="auto",
            )
        else:
            # For smaller models, load and move to device manually
            self.model = LlamaForCausalLM.from_pretrained(
                model_name, 
                torch_dtype=torch.float16,
            )
            self.model = self.model.to(device)
        
        self.config = self.model.config
        self.max_gen_len = max_gen_len
        self.num_layers = len(self.model.model.layers)
        
        # Initialize KV caches for each layer
        self.kv_caches = {}
        self.reset_kv_cache()
        
    def reset_kv_cache(self):
        """Reset KV cache for all layers."""
        self.kv_caches = {}
        for layer_idx in range(self.num_layers):
            self.kv_caches[layer_idx] = {
                'k_cache': None,
                'v_cache': None,
                'cache_len': 0
            }
    
    def prefill(self, input_ids: torch.Tensor, return_attentions: bool = False) -> Dict:
        """
        Prefill phase: Process initial sequence and populate KV cache.
        
        Args:
            input_ids: Input token IDs [batch_size, seq_len]
            return_attentions: Whether to return attention weights
            
        Returns:
            Dict with logits and optionally attention weights
        """
        batch_size, seq_len = input_ids.shape
        
        # Get embeddings
        hidden_states = self.model.model.embed_tokens(input_ids)
        
        # Create position IDs and embeddings
        position_ids = torch.arange(seq_len, device=input_ids.device).unsqueeze(0).expand(batch_size, -1)
        position_embeddings = self.model.model.rotary_emb(hidden_states, position_ids)
        
        all_attentions = []
        
        # Forward through layers
        for layer_idx, layer in enumerate(self.model.model.layers):
            # Pre-attention norm
            residual = hidden_states
            normed_hidden_states = layer.input_layernorm(hidden_states)
            
            # Self attention with KV cache update
            attn_output, attn_weights = self._attention_forward_prefill(
                layer.self_attn, 
                normed_hidden_states, 
                position_embeddings,
                layer_idx,
                return_attentions
            )
            
            # Residual connection
            hidden_states = residual + attn_output
            if return_attentions:
                all_attentions.append(attn_weights)
            
            # MLP with residual connection
            residual = hidden_states
            normed_hidden_states = layer.post_attention_layernorm(hidden_states)
            mlp_output = layer.mlp(normed_hidden_states)
            hidden_states = residual + mlp_output
        
        # Final norm and projection
        hidden_states = self.model.model.norm(hidden_states)
        logits = self.model.lm_head(hidden_states)
        
        result = {
            'logits': logits,
            'hidden_states': hidden_states
        }
        if return_attentions:
            result['attentions'] = all_attentions
            
        return result
    
    def decoding(self, input_ids: torch.Tensor, sparse_masks: Optional[Dict[int, torch.Tensor]] = None, 
                return_attentions: bool = False) -> Dict:
        """
        Decoding phase: Process new tokens using KV cache.
        
        Args:
            input_ids: New token IDs [batch_size, new_seq_len] 
            sparse_masks: Dict mapping layer_idx to sparse attention mask
            return_attentions: Whether to return attention weights
            
        Returns:
            Dict with logits and optionally attention weights
        """
        batch_size, new_seq_len = input_ids.shape
        
        # Get embeddings for new tokens
        hidden_states = self.model.model.embed_tokens(input_ids)
        
        # Create position IDs for new tokens (offset by cache length)
        base_cache_len = self.kv_caches[0]['cache_len']
        position_ids = torch.arange(base_cache_len, base_cache_len + new_seq_len, 
                                  device=input_ids.device).unsqueeze(0).expand(batch_size, -1)
        position_embeddings = self.model.model.rotary_emb(hidden_states, position_ids)
        
        all_attentions = []
        
        # Forward through layers
        for layer_idx, layer in enumerate(self.model.model.layers):
            # Pre-attention norm
            residual = hidden_states
            normed_hidden_states = layer.input_layernorm(hidden_states)
            
            # Get sparse mask for this layer if available
            layer_mask = sparse_masks.get(layer_idx) if sparse_masks else None
            
            # Self attention with KV cache
            attn_output, attn_weights = self._attention_forward_decoding(
                layer.self_attn, 
                normed_hidden_states, 
                position_embeddings,
                layer_idx,
                layer_mask,
                return_attentions
            )
            
            # Residual connection
            hidden_states = residual + attn_output
            if return_attentions:
                all_attentions.append(attn_weights)
            
            # MLP with residual connection
            residual = hidden_states
            normed_hidden_states = layer.post_attention_layernorm(hidden_states)
            mlp_output = layer.mlp(normed_hidden_states)
            hidden_states = residual + mlp_output
        
        # Final norm and projection
        hidden_states = self.model.model.norm(hidden_states)
        logits = self.model.lm_head(hidden_states)
        
        result = {
            'logits': logits,
            'hidden_states': hidden_states
        }
        if return_attentions:
            result['attentions'] = all_attentions
            
        return result
    
    def _attention_forward_prefill(self, attention_layer, hidden_states, position_embeddings, 
                                 layer_idx, return_attentions=False):
        """Attention forward pass for prefill phase."""
        batch_size, seq_len, hidden_size = hidden_states.shape
        
        # Project to Q, K, V
        query_states = attention_layer.q_proj(hidden_states)
        key_states = attention_layer.k_proj(hidden_states)
        value_states = attention_layer.v_proj(hidden_states)
        
        # Reshape for multi-head attention
        query_states = query_states.view(batch_size, seq_len, attention_layer.num_heads, attention_layer.head_dim).transpose(1, 2)
        key_states = key_states.view(batch_size, seq_len, attention_layer.num_key_value_heads, attention_layer.head_dim).transpose(1, 2)
        value_states = value_states.view(batch_size, seq_len, attention_layer.num_key_value_heads, attention_layer.head_dim).transpose(1, 2)
        
        # Apply rotary embeddings
        cos, sin = position_embeddings
        query_states, key_states = self._apply_rotary_pos_emb(query_states, key_states, cos, sin)
        
        # Initialize KV cache with max length
        max_cache_len = seq_len + self.max_gen_len
        self.kv_caches[layer_idx]['k_cache'] = torch.zeros(
            (batch_size, attention_layer.num_key_value_heads, max_cache_len, attention_layer.head_dim),
            dtype=key_states.dtype, device=key_states.device
        )
        self.kv_caches[layer_idx]['v_cache'] = torch.zeros(
            (batch_size, attention_layer.num_key_value_heads, max_cache_len, attention_layer.head_dim),
            dtype=value_states.dtype, device=value_states.device
        )
        
        # Store current keys and values in cache
        self.kv_caches[layer_idx]['k_cache'][:, :, :seq_len, :] = key_states
        self.kv_caches[layer_idx]['v_cache'][:, :, :seq_len, :] = value_states
        self.kv_caches[layer_idx]['cache_len'] = seq_len
        
        # Repeat KV heads if needed (for GQA)
        if attention_layer.num_key_value_heads != attention_layer.num_heads:
            key_states = key_states.repeat_interleave(attention_layer.num_heads // attention_layer.num_key_value_heads, dim=1)
            value_states = value_states.repeat_interleave(attention_layer.num_heads // attention_layer.num_key_value_heads, dim=1)
        
        # Compute attention scores
        attn_weights = torch.matmul(query_states, key_states.transpose(2, 3)) / math.sqrt(attention_layer.head_dim)
        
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
        
        return attn_output, (attn_weights if return_attentions else None)
    
    def _attention_forward_decoding(self, attention_layer, hidden_states, position_embeddings, 
                                  layer_idx, sparse_mask=None, return_attentions=False):
        """Attention forward pass for decoding phase."""
        global TOKEN_BUDGET
        batch_size, new_seq_len, hidden_size = hidden_states.shape
        cache_len = self.kv_caches[layer_idx]['cache_len']
        device = hidden_states.device
        
        # Project to Q, K, V for new tokens
        query_states = attention_layer.q_proj(hidden_states)
        key_states = attention_layer.k_proj(hidden_states)
        value_states = attention_layer.v_proj(hidden_states)
        
        # Reshape for multi-head attention
        query_states = query_states.view(batch_size, new_seq_len, attention_layer.num_heads, attention_layer.head_dim).transpose(1, 2)
        key_states = key_states.view(batch_size, new_seq_len, attention_layer.num_key_value_heads, attention_layer.head_dim).transpose(1, 2)
        value_states = value_states.view(batch_size, new_seq_len, attention_layer.num_key_value_heads, attention_layer.head_dim).transpose(1, 2)
        
        # Apply rotary embeddings
        cos, sin = position_embeddings
        query_states, key_states = self._apply_rotary_pos_emb(query_states, key_states, cos, sin)
        
        # Update KV cache with new keys and values
        self.kv_caches[layer_idx]['k_cache'][:, :, cache_len:cache_len + new_seq_len, :] = key_states
        self.kv_caches[layer_idx]['v_cache'][:, :, cache_len:cache_len + new_seq_len, :] = value_states
        self.kv_caches[layer_idx]['cache_len'] += new_seq_len
        
        # Get full keys and values from cache
        total_seq_len = cache_len + new_seq_len
        full_keys = self.kv_caches[layer_idx]['k_cache'][:, :, :total_seq_len, :]
        full_values = self.kv_caches[layer_idx]['v_cache'][:, :, :total_seq_len, :]
        
        # Repeat KV heads if needed (for GQA)
        if attention_layer.num_key_value_heads != attention_layer.num_heads:
            full_keys = full_keys.repeat_interleave(attention_layer.num_heads // attention_layer.num_key_value_heads, dim=1)
            full_values = full_values.repeat_interleave(attention_layer.num_heads // attention_layer.num_key_value_heads, dim=1)
        
        # Compute attention scores
        attn_weights = torch.matmul(query_states, full_keys.transpose(2, 3)) / math.sqrt(attention_layer.head_dim)

        # Apply masks
        if self.use_quest and sparse_mask is not None and layer_idx >= 2:
            # Calculate dynamic token budget from sparse mask
                
            token_budget = sparse_mask.sum().item()
            
            # Quest attention process: create positive query and quantized weights
            sign = (query_states > 0) + (~(query_states > 0)) * -1
            max_key = full_keys * sign
            positive_query = query_states * sign
            
            # Extend max_key to be divisible by chunk_size
            seq_length = max_key.shape[-2]
            padding_length = self.chunk_size - ((seq_length - 1) % self.chunk_size + 1)
            max_key = torch.cat(
                [
                    max_key,
                    torch.ones(
                        (max_key.shape[0], max_key.shape[1], padding_length, max_key.shape[3]),
                        device=max_key.device,
                    )
                    * torch.tensor(torch.finfo(max_key.dtype).min),
                ],
                dim=-2,
            )
            
            # Chunk max_key into chunk_size tokens
            chunk_max_key = max_key.reshape(
                max_key.shape[0],
                max_key.shape[1],
                max_key.shape[2] // self.chunk_size,
                self.chunk_size,
                max_key.shape[3],
            ).amax(dim=-2)
            
            # Duplicate chunk_max_key chunk_size times
            chunk_max_key = chunk_max_key.unsqueeze(-2).repeat(1, 1, 1, self.chunk_size, 1)
            # Reshape chunk_max_key to the original shape
            chunk_max_key = chunk_max_key.reshape(
                chunk_max_key.shape[0], chunk_max_key.shape[1], -1, chunk_max_key.shape[-1]
            )[:, :, :seq_length, :]
            
            # Create quantized weights
            quantized_weight = torch.matmul(
                positive_query.float(),
                chunk_max_key.transpose(2, 3),
            )
            
            # Use Quest's local_heavy_hitter_mask with quantized weights
            quest_mask = local_heavy_hitter_mask(quantized_weight, token_budget, self.chunk_size)
            # Apply Quest mask to the original (non-quantized) attention weights
            attn_weights = attn_weights.masked_fill(~quest_mask, float('-inf'))
            
        elif sparse_mask is not None and layer_idx >= 2:
            # Ensure sparse mask is on the correct device and has correct dimensions
            if sparse_mask.device != device:
                sparse_mask = sparse_mask.to(device)
            
            # Apply sparse mask
            if sparse_mask.dim() == 2:  # [new_seq_len, total_seq_len]
                sparse_mask = sparse_mask.unsqueeze(0).unsqueeze(0)  # [1, 1, new_seq_len, total_seq_len]
            elif sparse_mask.dim() == 3:  # [batch, new_seq_len, total_seq_len]
                sparse_mask = sparse_mask.unsqueeze(1)  # [batch, 1, new_seq_len, total_seq_len]
            
            # Expand to match attention heads if needed
            if sparse_mask.shape[1] == 1 and attn_weights.shape[1] > 1:
                sparse_mask = sparse_mask.expand(-1, attn_weights.shape[1], -1, -1)
            
            attn_weights = attn_weights.masked_fill(~sparse_mask, float('-inf'))
        else:
            # Apply causal mask for new tokens
            causal_mask = torch.triu(torch.ones(new_seq_len, new_seq_len, device=device), diagonal=1).bool()
            # Create full mask: [new_seq_len, total_seq_len]
            full_mask = torch.cat([
                torch.zeros(new_seq_len, cache_len, device=device, dtype=torch.bool),
                causal_mask
            ], dim=1)
            attn_weights = attn_weights.masked_fill(full_mask.unsqueeze(0).unsqueeze(0), float('-inf'))
        
        # Softmax
        attn_weights = F.softmax(attn_weights, dim=-1)
        
        # Apply attention to values
        attn_output = torch.matmul(attn_weights, full_values)
        
        # Reshape and project
        attn_output = attn_output.transpose(1, 2).contiguous().view(batch_size, new_seq_len, hidden_size)
        attn_output = attention_layer.o_proj(attn_output)
        
        return attn_output, (attn_weights if return_attentions else None)
    
    def _apply_rotary_pos_emb(self, q, k, cos, sin):
        """Apply rotary position embeddings."""
        from transformers.models.llama.modeling_llama import apply_rotary_pos_emb
        q_embed, k_embed = apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1)
        return q_embed, k_embed


class PerplexityAnalyzer:
    """Analyzer for perplexity evaluation with sparse attention."""
    
    def __init__(self, draft_model_name: str, target_model_name: str, mapping_file: str, 
                 max_gen_len: int = 128, device: str = "cuda", use_device_map: bool = False,
                 use_quest: bool = False, chunk_size: int = 16):
        self.device = device
        self.max_gen_len = max_gen_len
        self.use_device_map = use_device_map
        self.use_quest = use_quest
        self.chunk_size = chunk_size
        
        # Determine if we should use device_map based on model size hints
        draft_use_device_map = use_device_map or self._should_use_device_map(draft_model_name)
        target_use_device_map = use_device_map or self._should_use_device_map(target_model_name)
        
        # Load models
        print(f"Loading draft model: {draft_model_name}")
        self.draft_model = SimpleLlamaModelWithKVCache(draft_model_name, max_gen_len, device, draft_use_device_map, use_quest, chunk_size)
        
        print(f"Loading target model: {target_model_name}")
        self.target_model = SimpleLlamaModelWithKVCache(target_model_name, max_gen_len, device, target_use_device_map, use_quest, chunk_size)
        
        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(target_model_name, use_fast=False)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # Load layer mapping
        with open(mapping_file, 'r') as f:
            draft_to_target_mapping = json.load(f)
        
        # Reverse the mapping: target_layer_idx -> draft_layer_idx
        self.layer_mapping = {}
        for draft_idx, target_indices in draft_to_target_mapping.items():
            draft_idx = int(draft_idx)
            for target_idx in target_indices:
                self.layer_mapping[target_idx] = draft_idx
        
        print(f"Layer mapping: {self.layer_mapping}")
        
        # Loss function for perplexity calculation
        self.loss_fn = CrossEntropyLoss(reduction="none")
    
    def _should_use_device_map(self, model_name: str) -> bool:
        """Determine if we should use device_map based on model name."""
        large_model_indicators = ['7b', '13b', '30b', '70b', 'large', 'xl']
        model_name_lower = model_name.lower()
        return any(indicator in model_name_lower for indicator in large_model_indicators)
    
    def create_sparse_mask(self, attention_weights: torch.Tensor, p: float, chunk_size: int = 16) -> torch.Tensor:
        """
        Create sparse attention mask using nucleus sampling with optional chunking.
        
        Args:
            attention_weights: Attention weights tensor [batch, heads, seq_len, total_seq_len]
            p: Nucleus sampling threshold
            chunk_size: Size of chunks for grouping attention weights (default=1)
        
        Returns:
            Sparse mask tensor [batch, seq_len, total_seq_len]
        """
        # attention_weights: [batch, heads, seq_len, total_seq_len]
        batch_size, num_heads, seq_len, total_seq_len = attention_weights.shape
        device = attention_weights.device
        
        # Average across heads
        avg_attention = attention_weights.mean(dim=1)  # [batch, seq_len, total_seq_len]
        
        # Create sparse mask on the same device
        sparse_mask = torch.zeros((batch_size, seq_len, total_seq_len), dtype=torch.bool, device=device)
        
        # Use vectorized operations instead of loops to avoid device issues
        for b in range(batch_size):
            for q in range(seq_len):
                # Get attention scores for this query position
                scores = avg_attention[b, q, :]  # Shape: [total_seq_len]
                
                if scores.numel() == 0:
                    continue
                
                if chunk_size == 1:
                    # Original implementation: per-token selection
                    sorted_scores, sorted_indices = torch.sort(scores, descending=True)
                    cumsum_scores = torch.cumsum(sorted_scores, dim=-1)
                    
                    # Find cutoff - use a safer approach
                    p_tensor = torch.full_like(cumsum_scores[:1], p)
                    cutoff_mask = cumsum_scores <= p_tensor
                    
                    # Ensure at least one token is selected
                    if not cutoff_mask.any():
                        cutoff_mask[0] = True
                    
                    # Apply mask using boolean indexing on the same device
                    selected_positions = sorted_indices[cutoff_mask]
                    sparse_mask[b, q, selected_positions] = True
                else:
                    # Chunked implementation
                    num_chunks = (total_seq_len + chunk_size - 1) // chunk_size  # ceil division
                    
                    # Create chunk indices
                    chunk_indices = torch.arange(total_seq_len, device=device)
                    chunk_ids = chunk_indices // chunk_size
                    
                    # Calculate average attention for each chunk
                    chunk_avg_scores = torch.zeros(num_chunks, device=device)
                    for chunk_id in range(num_chunks):
                        chunk_mask = chunk_ids == chunk_id
                        if chunk_mask.any():
                            chunk_avg_scores[chunk_id] = scores[chunk_mask].mean()
                    
                    # Identify the last chunk (may have fewer elements)
                    last_chunk_id = num_chunks - 1
                    
                    # Sort chunks by average attention (excluding last chunk from sorting)
                    if num_chunks > 1:
                        # Sort all chunks except the last one
                        chunk_scores_to_sort = chunk_avg_scores
                        sorted_chunk_scores, sorted_chunk_indices = torch.sort(chunk_scores_to_sort, descending=True)
                        
                        # Calculate cumulative sum for nucleus sampling
                        cumsum_chunk_scores = torch.cumsum(sorted_chunk_scores, dim=-1)
                        total_mass = chunk_scores_to_sort.sum()
                        
                        
                        if total_mass > 0:
                            normalized_cumsum = cumsum_chunk_scores / total_mass
                            # Adjust p for chunk-level selection
                            adjusted_p = p
                            p_tensor = torch.full_like(normalized_cumsum[:1], adjusted_p)
                            cutoff_mask = normalized_cumsum <= p_tensor
                            
                            # Ensure at least one chunk is selected
                            if not cutoff_mask.any():
                                cutoff_mask[0] = True
                            
                            # Get selected chunk IDs (excluding last chunk from this selection)
                            selected_chunk_ids = sorted_chunk_indices[cutoff_mask]
                            
                            # Set mask for selected chunks
                            for chunk_id in selected_chunk_ids:
                                token_mask = chunk_ids == chunk_id
                                sparse_mask[b, q, token_mask] = True
                    
                    # Always include the last chunk
                    last_chunk_mask = chunk_ids == last_chunk_id
                    sparse_mask[b, q, last_chunk_mask] = True
        return sparse_mask

    def create_sparse_mask_topk(self, attention_weights: torch.Tensor, k: int, chunk_size: int = 16) -> torch.Tensor:
        """
        Create sparse attention mask using top-k selection with optional chunking.
        
        Args:
            attention_weights: Attention weights tensor [batch, heads, seq_len, total_seq_len]
            k: Number of top tokens/chunks to select
            chunk_size: Size of chunks for grouping attention weights (default=16)
        
        Returns:
            Sparse mask tensor [batch, seq_len, total_seq_len]
        """
        # attention_weights: [batch, heads, seq_len, total_seq_len]
        batch_size, num_heads, seq_len, total_seq_len = attention_weights.shape
        device = attention_weights.device
        
        # Average across heads
        avg_attention = attention_weights.mean(dim=1)  # [batch, seq_len, total_seq_len]
        
        # Create sparse mask on the same device
        sparse_mask = torch.zeros((batch_size, seq_len, total_seq_len), dtype=torch.bool, device=device)
        
        # Use vectorized operations instead of loops to avoid device issues
        for b in range(batch_size):
            for q in range(seq_len):
                # Get attention scores for this query position
                scores = avg_attention[b, q, :]  # Shape: [total_seq_len]
                
                if scores.numel() == 0:
                    continue
                
                if chunk_size == 1:
                    # Per-token top-k selection
                    if k >= total_seq_len:
                        # If k is larger than sequence length, select all tokens
                        sparse_mask[b, q, :] = True
                    else:
                        # Select top-k tokens
                        _, top_k_indices = torch.topk(scores, k=k, largest=True)
                        sparse_mask[b, q, top_k_indices] = True
                else:
                    # Chunked implementation
                    num_chunks = (total_seq_len + chunk_size - 1) // chunk_size  # ceil division
                    
                    # Create chunk indices
                    chunk_indices = torch.arange(total_seq_len, device=device)
                    chunk_ids = chunk_indices // chunk_size
                    
                    # Calculate average attention for each chunk
                    chunk_avg_scores = torch.zeros(num_chunks, device=device)
                    for chunk_id in range(num_chunks):
                        chunk_mask = chunk_ids == chunk_id
                        if chunk_mask.any():
                            chunk_avg_scores[chunk_id] = scores[chunk_mask].mean()
                    
                    # Identify the last chunk (may have fewer elements)
                    last_chunk_id = num_chunks - 1
                    
                    # Sort chunks by average attention (excluding last chunk from sorting)
                    if num_chunks > 1:
                        # Sort all chunks except the last one
                        chunk_scores_to_sort = chunk_avg_scores
                        sorted_chunk_scores, sorted_chunk_indices = torch.sort(chunk_scores_to_sort, descending=True)
                        
                        # Select top-k chunks (excluding the last chunk from this selection)
                        num_chunks_to_select = min(k, num_chunks - 1)  # Don't include last chunk in top-k
                        if num_chunks_to_select > 0:
                            selected_chunk_ids = sorted_chunk_indices[:num_chunks_to_select]
                            
                            # Set mask for selected chunks
                            for chunk_id in selected_chunk_ids:
                                token_mask = chunk_ids == chunk_id
                                sparse_mask[b, q, token_mask] = True
                    
                    # Always include the last chunk
                    last_chunk_mask = chunk_ids == last_chunk_id
                    sparse_mask[b, q, last_chunk_mask] = True
                    
        return sparse_mask

    
    def evaluate_perplexity(self, text: str, max_decode_steps: int = 1024, p: float = 0.9, 
                          prefill_ratio: float = 0.1, use_sparse: bool = True, print_tokens: bool = True) -> Dict:
        """
        Evaluate perplexity with optional sparse attention.
        
        Args:
            text: Input text to evaluate
            max_decode_steps: Maximum number of decoding steps
            p: Nucleus sampling threshold for sparse attention
            prefill_ratio: Ratio of sequence to use for prefill (rest for decoding)
            use_sparse: Whether to use sparse attention
            print_tokens: Whether to print prefill and decoded tokens for debugging
            
        Returns:
            Dictionary with perplexity results
        """
        print(f"Evaluating perplexity with sparse={use_sparse}, p={p}, quest={self.use_quest}")
        
        # Open file for token output if requested
        token_file = None
        if print_tokens:
            token_file = open('outputs.tmp', 'w')
        
        # Tokenize input
        tokens = self.tokenizer(text, return_tensors='pt', truncation=True, max_length=2048)
        input_ids = tokens['input_ids'].to(self.device)
        seq_len = input_ids.shape[1]
        
        print(f"Sequence length: {seq_len}")
        
        # Determine prefill length
        prefill_len = max(1, int(seq_len * prefill_ratio))
        actual_decode_steps = min(max_decode_steps, seq_len - prefill_len - 1)
        
        if actual_decode_steps <= 0:
            raise ValueError("Not enough tokens for decoding phase")
        
        print(f"Prefill length: {prefill_len}, Decode steps: {actual_decode_steps}")
        
        # Split into prefill and decode sequences
        prefill_tokens = input_ids[:, :prefill_len]
        decode_tokens = input_ids[:, prefill_len:prefill_len + actual_decode_steps]
        target_tokens = input_ids[:, prefill_len + 1:prefill_len + actual_decode_steps + 1]
        
        # Print prefill tokens if requested
        if print_tokens:
            token_file.write("\n" + "="*60 + "\n")
            token_file.write("PREFILL TOKENS:\n")
            token_file.write("="*60 + "\n")
            prefill_text = self.tokenizer.decode(prefill_tokens[0], skip_special_tokens=True)
            token_file.write(f"Prefill text: {prefill_text}\n")
            token_file.write(f"Prefill token IDs: {prefill_tokens[0].tolist()}\n")
            token_file.write("="*60 + "\n")
        
        # Reset models
        self.draft_model.reset_kv_cache()
        self.target_model.reset_kv_cache()
        
        # Prefill phase
        print("Prefill phase...")
        if use_sparse:
            self.draft_model.prefill(prefill_tokens, return_attentions=False)
        self.target_model.prefill(prefill_tokens, return_attentions=False)
        
        # Store results
        results = {
            'use_sparse': use_sparse,
            'use_quest': self.use_quest,
            'p_value': p,
            'chunk_size': self.chunk_size,
            'prefill_len': prefill_len,
            'decode_steps': actual_decode_steps,
            'step_perplexities': [],
            'step_nlls': [],
            'cumulative_perplexities': [],
            'tokens': [],
            'target_tokens': [],
            'sparse_selected_tokens': 0,
            'sparse_total_tokens': 0,
            'sparse_selection_ratio': None
        }
        
        # Decoding phase
        print("Decoding phase...")
        cumulative_nlls = []
        
        # Print header for decoded tokens if requested
        if print_tokens:
            token_file.write("\n" + "="*60 + "\n")
            token_file.write("DECODED TOKENS:\n")
            token_file.write("="*60 + "\n")
            token_file.write(f"{'Step':<6} {'Input Token':<20} {'Target Token':<20} {'Decoded':<20} {'Step PPL':<10}\n")
            token_file.write("-" * 80 + "\n")
        
        # For sparse mask statistics
        total_selected_tokens = 0
        total_possible_tokens = 0
        
        for step in tqdm(range(actual_decode_steps), desc="Computing perplexity"):
            current_token = decode_tokens[:, step:step+1]
            target_token = target_tokens[:, step:step+1]
            
            try:
                if use_sparse:
                    # Get draft model attention for sparse mask
                    draft_output = self.draft_model.decoding(current_token, return_attentions=True)
                    
                    # Create sparse masks
                    sparse_masks = {}
                    for target_layer_idx in self.layer_mapping.keys():
                        
                        draft_layer_idx = self.layer_mapping[target_layer_idx]
                        
                        if draft_layer_idx < len(draft_output['attentions']):
                            draft_attention = draft_output['attentions'][draft_layer_idx]
                            if target_layer_idx < 2:
                                tmp_mask = torch.ones_like(draft_attention.mean(dim=1), device=draft_attention.device, dtype=torch.bool)
                            else:
                                # Check if p is float for nucleus sampling vs top-k
                                if isinstance(p, float):
                                    tmp_mask = self.create_sparse_mask(draft_attention, p)
                                else:
                                    tmp_mask = self.create_sparse_mask_topk(draft_attention, p)
                                # tmp_mask = self.create_sparse_mask(draft_attention, p)
                            sparse_masks[target_layer_idx] = tmp_mask
                            # Accumulate sparse mask stats
                            total_selected_tokens += tmp_mask.sum().item()
                            total_possible_tokens += tmp_mask.numel()
                    
                    # Target model with sparse attention
                    target_output = self.target_model.decoding(current_token, sparse_masks=sparse_masks)
                else:
                    # Target model without sparse attention
                    target_output = self.target_model.decoding(current_token)
                
                # Compute loss
                logits = target_output['logits'].view(-1, self.target_model.config.vocab_size)
                labels = target_token.view(-1)
                
                # Negative log likelihood
                nll = self.loss_fn(logits, labels)
                step_nll = nll.item()
                cumulative_nlls.append(step_nll)
                
                # Step perplexity
                step_ppl = nll.item()
                # if len(cumulative_nlls) == 1:
                #     breakpoint()
                # Cumulative perplexity
                cumulative_ppl = torch.tensor(cumulative_nlls).mean().item()
                
                # Decode tokens for printing
                input_token_text = self.tokenizer.decode(current_token[0].item())
                target_token_text = self.tokenizer.decode(target_token[0].item())
                
                # Print tokens if requested
                if print_tokens:
                    decoded_token_text = self.tokenizer.decode(torch.argmax(logits, dim=-1).item())
                    token_file.write(f"{step:<6} {input_token_text:<20} {target_token_text:<20} {decoded_token_text:<20} {step_ppl:<10.3f}\n")
                
                # Store results
                results['step_nlls'].append(step_nll)
                results['step_perplexities'].append(step_ppl)
                results['cumulative_perplexities'].append(cumulative_ppl)
                results['tokens'].append(input_token_text)
                results['target_tokens'].append(target_token_text)
                
                if step % 100 == 0:
                    print(f"Step {step}: step_ppl={step_ppl:.3f}, cum_ppl={cumulative_ppl:.3f}")
                
            except Exception as e:
                print(f"Error at step {step}: {e}")
                raise e
        
        # Save sparse mask stats in results
        if use_sparse and total_possible_tokens > 0:
            results['sparse_selected_tokens'] = total_selected_tokens
            results['sparse_total_tokens'] = total_possible_tokens
            results['sparse_selection_ratio'] = total_selected_tokens / total_possible_tokens
            print(f"Sparse mask selection ratio for this sample: {results['sparse_selection_ratio']:.4f}")
        
        # Close token file if opened
        if token_file:
            token_file.close()
        
        # Final perplexity
        if cumulative_nlls:
            final_ppl = torch.tensor(cumulative_nlls).mean().item()
            results['final_perplexity'] = final_ppl
            print(f"Final perplexity ({'sparse' if use_sparse else 'baseline'}): {final_ppl:.3f}")
        
        return results


def plot_perplexity_results(sparse_results: Dict, baseline_results: Dict, output_dir: str):
    """Create visualization plots for perplexity analysis."""
    os.makedirs(output_dir, exist_ok=True)
    
    # Extract data and clip outliers
    sparse_ppls = sparse_results['cumulative_perplexities']
    baseline_ppls = baseline_results['cumulative_perplexities']
    
    # Calculate mean and clip range for each
    sparse_mean = sum(sparse_ppls) / len(sparse_ppls)
    baseline_mean = sum(baseline_ppls) / len(baseline_ppls)
    
    # Clip values to mean ±10
    sparse_ppls = [min(max(x, sparse_mean - 10), sparse_mean + 10) for x in sparse_ppls]
    baseline_ppls = [min(max(x, baseline_mean - 10), baseline_mean + 10) for x in baseline_ppls]
    
    # Create step indices
    steps_sparse = list(range(1, len(sparse_ppls) + 1))
    steps_baseline = list(range(1, len(baseline_ppls) + 1))
    
    # Update results with clipped values
    sparse_results['cumulative_perplexities'] = sparse_ppls
    baseline_results['cumulative_perplexities'] = baseline_ppls
    
    # Create labels based on whether Quest is used
    if sparse_results.get('use_quest', False):
        sparse_label = f'Quest (p={sparse_results["p_value"]}, chunk={sparse_results.get("chunk_size", 16)})'
    else:
        sparse_label = f'Sparse (p={sparse_results["p_value"]})'
    
    # Plot 1: Cumulative Perplexity Comparison
    plt.figure(figsize=(12, 8))
    
    plt.plot(steps_sparse, sparse_results['cumulative_perplexities'], 
             'r-', label=sparse_label, linewidth=2)
    plt.plot(steps_baseline, baseline_results['cumulative_perplexities'], 
             'b-', label='Baseline (Full Attention)', linewidth=2)
    
    plt.xlabel('Decoding Step')
    plt.ylabel('Cumulative Perplexity')
    plt.title('Perplexity Comparison: Sparse vs Baseline')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'cumulative_perplexity.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # Plot 2: Step-wise Perplexity
    plt.figure(figsize=(12, 8))
    
    plt.plot(steps_sparse, sparse_results['step_perplexities'], 
             'r-', alpha=0.7, label=sparse_label)
    plt.plot(steps_baseline, baseline_results['step_perplexities'], 
             'b-', alpha=0.7, label='Baseline')
    
    plt.xlabel('Decoding Step')
    plt.ylabel('Step Perplexity')
    plt.title('Step-wise Perplexity Comparison')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.yscale('log')  # Log scale for better visualization
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'step_perplexity.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # Plot 3: Perplexity Difference
    min_steps = min(len(steps_sparse), len(steps_baseline))
    if min_steps > 0:
        plt.figure(figsize=(12, 8))
        
        sparse_ppl = sparse_results['cumulative_perplexities'][:min_steps]
        baseline_ppl = baseline_results['cumulative_perplexities'][:min_steps]
        ppl_diff = [s - b for s, b in zip(sparse_ppl, baseline_ppl)]
        
        plt.plot(range(1, min_steps + 1), ppl_diff, 'g-', linewidth=2)
        plt.axhline(y=0, color='k', linestyle='--', alpha=0.5)
        
        plt.xlabel('Decoding Step')
        plt.ylabel('Perplexity Difference (Sparse - Baseline)')
        plt.title('Perplexity Degradation due to Sparse Attention')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'perplexity_difference.png'), dpi=300, bbox_inches='tight')
        plt.close()
    
    # Plot 4: Rolling Average Perplexity (smoothed)
    window_size = max(1, min(50, min_steps // 10))
    if min_steps > window_size:
        plt.figure(figsize=(12, 8))
        
        def rolling_average(data, window):
            return [sum(data[i:i+window])/window for i in range(len(data)-window+1)]
        
        sparse_smooth = rolling_average(sparse_results['step_perplexities'][:min_steps], window_size) # some valure can be inf, leading to breaks in the grapph
        baseline_smooth = rolling_average(baseline_results['step_perplexities'][:min_steps], window_size)
        plt.plot(range(window_size, min_steps + 1), sparse_smooth, 
                'r-', label=f'{sparse_label} - Rolling Avg', linewidth=2)
        plt.plot(range(window_size, min_steps + 1), baseline_smooth, 
                'b-', label='Baseline - Rolling Avg', linewidth=2)
        
        plt.xlabel('Decoding Step')
        plt.ylabel(f'Rolling Average Perplexity (window={window_size})')
        plt.title('Smoothed Step-wise Perplexity Comparison')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'rolling_perplexity.png'), dpi=300, bbox_inches='tight')
        plt.close()
    
    print(f"Perplexity plots saved to {output_dir}")


def main():
    # JackFram/llama-160m
    # TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T
    # meta-llama/Llama-2-7b-hf
    # monotonic_best_mapping_tinyllama_llama7b.json
    parser = argparse.ArgumentParser(description='Perplexity analysis with sparse attention')
    parser.add_argument('--draft_model', default='JackFram/llama-160m', help='Draft model name')
    parser.add_argument('--target_model', default='meta-llama/Llama-2-7b-hf', help='Target model name')
    parser.add_argument('--mapping_file', default="../specattn/monotonic_mappings/monotonic_best_mapping.json", 
                       help='Path to layer mapping JSON file')
    parser.add_argument('--data_path', default="emozilla/pg19-test", help='Dataset path or name')
    parser.add_argument('--output_dir', default='./ppl_results', help='Output directory for results')
    parser.add_argument('--max_decode_steps', type=int, default=1024, help='Maximum number of decoding steps')
    parser.add_argument('--p_value', default=0.95, help='Nucleus sampling threshold or top k threshold if integer')
    parser.add_argument('--prefill_ratio', type=float, default=0.1, help='Ratio of sequence for prefill')
    parser.add_argument('--max_gen_len', type=int, default=1024, help='Maximum generation length')
    parser.add_argument('--use_device_map', action='store_true', 
                       help='Use device_map="auto" for large models')
    parser.add_argument('--use_quest', action='store_true', 
                       help='Use Quest attention for decoding')
    parser.add_argument('--chunk_size', type=int, default=16, help='Chunk size for Quest attention')
    parser.add_argument('--num_samples', type=int, default=100, help='Number of text samples to evaluate')
    parser.add_argument('--max_input_length', type=int, default=2048, help='Maximum input sequence length')

    args = parser.parse_args()
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Initialize analyzer
    print("Initializing perplexity analyzer...")
    analyzer = PerplexityAnalyzer(
        args.draft_model, 
        args.target_model, 
        args.mapping_file,
        args.max_gen_len,
        device="cuda",
        use_device_map=args.use_device_map,
        use_quest=args.use_quest,
        chunk_size=args.chunk_size
    )
    # Load dataset
    print(f"Loading dataset: {args.data_path}")
    if args.data_path == "emozilla/pg19-test":
        data = load_dataset("emozilla/pg19-test", split="test")
        texts = [data["text"][i] for i in range(min(args.num_samples, len(data["text"])))]
    else:
        raise ValueError(f"Unsupported data format: {args.data_path}")
    
    print(f"Loaded {len(texts)} text samples")
    
    # Store all results
    all_sparse_results = []
    all_baseline_results = []
    
    # Process each text sample
    for i, text in enumerate(texts):
        print(f"\n{'='*60}")
        print(f"Processing sample {i+1}/{len(texts)}")
        
        # Truncate text if too long
        tokens = analyzer.tokenizer(text, return_tensors='pt', truncation=True, max_length=args.max_input_length)
        if tokens['input_ids'].shape[1] < 20:  # Skip very short texts
            print("Text too short, skipping...")
            continue
            
        truncated_text = analyzer.tokenizer.decode(tokens['input_ids'][0], skip_special_tokens=True)
        print(f"Text length: {len(truncated_text)} characters")
        print(f"Token count: {tokens['input_ids'].shape[1]}")
        print(f"Preview: {truncated_text[:200]}...")
        
        try:
            # Evaluate with sparse attention
            print("\nEvaluating with sparse attention...")
            sparse_results = analyzer.evaluate_perplexity(
                truncated_text, 
                args.max_decode_steps, 
                args.p_value, 
                args.prefill_ratio,
                use_sparse=True
            )
            all_sparse_results.append(sparse_results)
            
            # Memory cleanup
            torch.cuda.empty_cache()
            
            # Evaluate baseline (full attention)
            print("\nEvaluating baseline (full attention)...")
            baseline_results = analyzer.evaluate_perplexity(
                truncated_text, 
                args.max_decode_steps, 
                args.p_value, 
                args.prefill_ratio,
                use_sparse=False
            )
            all_baseline_results.append(baseline_results)
            
            # Memory cleanup
            torch.cuda.empty_cache()
            
            # Create plots for this sample
            sample_output_dir = os.path.join(args.output_dir, f'sample_{i+1}')
            plot_perplexity_results(sparse_results, baseline_results, sample_output_dir)
            
            # Save individual results
            results_data = {
                'sample_id': i+1,
                'text_preview': truncated_text[:500],
                'sparse_results': sparse_results,
                'baseline_results': baseline_results,
                'parameters': {
                    'draft_model': args.draft_model,
                    'target_model': args.target_model,
                    'p_value': args.p_value,
                    'max_decode_steps': args.max_decode_steps,
                    'prefill_ratio': args.prefill_ratio,
                    'use_quest': args.use_quest,
                    'chunk_size': args.chunk_size
                }
            }
            
            with open(os.path.join(sample_output_dir, 'results.json'), 'w') as f:
                json.dump(results_data, f, indent=2, default=str)
            
            # Print summary
            print(f"\nSample {i+1} Results:")
            print(f"  Sparse perplexity: {sparse_results.get('final_perplexity', 'N/A'):.3f}")
            print(f"  Baseline perplexity: {baseline_results.get('final_perplexity', 'N/A'):.3f}")
            if 'final_perplexity' in sparse_results and 'final_perplexity' in baseline_results:
                diff = sparse_results['final_perplexity'] - baseline_results['final_perplexity']
                print(f"  Difference: {diff:.3f}")
                print(f"  Relative increase: {(diff/baseline_results['final_perplexity']*100):.2f}%")
            
        except Exception as e:
            print(f"Error processing sample {i+1}: {e}")
            import traceback
            traceback.print_exc()
            
            # Force cleanup on error
            torch.cuda.empty_cache()
            continue
    
    # After all samples, compute and print average sparse_selection_ratio
    if all_sparse_results:
        ratios = [r['sparse_selection_ratio'] for r in all_sparse_results if r.get('sparse_selection_ratio') is not None]
        if ratios:
            avg_ratio = sum(ratios) / len(ratios)
            print(f"\nAverage sparse selection ratio across all samples: {avg_ratio:.4f}")
            # Also write to a file in the output directory
            with open(os.path.join(args.output_dir, 'avg_sparse_selection_ratio.txt'), 'w') as f:
                f.write(f"Average sparse selection ratio: {avg_ratio:.6f}\n")

    # Create aggregated analysis
    if all_sparse_results and all_baseline_results:
        print(f"\n{'='*60}")
        print("Creating aggregated analysis...")
        
        try:
            # Aggregate results across samples
            aggregated_sparse = aggregate_perplexity_results(all_sparse_results)
            aggregated_baseline = aggregate_perplexity_results(all_baseline_results)
            
            # Create aggregated plots
            aggregated_dir = os.path.join(args.output_dir, 'aggregated')
            plot_perplexity_results(aggregated_sparse, aggregated_baseline, aggregated_dir)
            
            # Save aggregated results
            aggregated_data = {
                'num_samples': len(all_sparse_results),
                'aggregated_sparse': aggregated_sparse,
                'aggregated_baseline': aggregated_baseline,
                'individual_results': {
                    'sparse': all_sparse_results,
                    'baseline': all_baseline_results
                },
                'parameters': {
                    'draft_model': args.draft_model,
                    'target_model': args.target_model,
                    'p_value': args.p_value,
                    'max_decode_steps': args.max_decode_steps,
                    'prefill_ratio': args.prefill_ratio,
                    'use_quest': args.use_quest,
                    'chunk_size': args.chunk_size
                }
            }
            
            with open(os.path.join(args.output_dir, 'aggregated_results.json'), 'w') as f:
                json.dump(aggregated_data, f, indent=2, default=str)
            
            # Print final summary
            print("\nFinal Aggregated Results:")
            print(f"  Average sparse perplexity: {aggregated_sparse.get('final_perplexity', 'N/A'):.3f}")
            print(f"  Average baseline perplexity: {aggregated_baseline.get('final_perplexity', 'N/A'):.3f}")
            if 'final_perplexity' in aggregated_sparse and 'final_perplexity' in aggregated_baseline:
                diff = aggregated_sparse['final_perplexity'] - aggregated_baseline['final_perplexity']
                print(f"  Average difference: {diff:.3f}")
                print(f"  Average relative increase: {(diff/aggregated_baseline['final_perplexity']*100):.2f}%")
            
        except Exception as e:
            print(f"Error creating aggregated analysis: {e}")
            import traceback
            traceback.print_exc()
    
    # Create summary log
    with open(os.path.join(args.output_dir, 'log.txt'), 'w') as f:
        f.write("Perplexity Analysis Summary\n")
        f.write("="*50 + "\n\n")
        f.write(f"Draft model: {args.draft_model}\n")
        f.write(f"Target model: {args.target_model}\n")
        f.write(f"P-value: {args.p_value}\n")
        f.write(f"Max decode steps: {args.max_decode_steps}\n")
        f.write(f"Prefill ratio: {args.prefill_ratio}\n")
        f.write(f"Use Quest: {args.use_quest}\n")
        f.write(f"Chunk size: {args.chunk_size}\n")
        f.write(f"Samples processed: {len(all_sparse_results)}\n\n")
        
        for i, (sparse, baseline) in enumerate(zip(all_sparse_results, all_baseline_results)):
            f.write(f"Sample {i+1}:\n")
            f.write(f"  Sparse PPL: {sparse.get('final_perplexity', 'N/A')}\n")
            f.write(f"  Baseline PPL: {baseline.get('final_perplexity', 'N/A')}\n")
            if 'final_perplexity' in sparse and 'final_perplexity' in baseline:
                diff = sparse['final_perplexity'] - baseline['final_perplexity']
                f.write(f"  Difference: {diff:.3f}\n")
            f.write("\n")
    
    print(f"\nPerplexity analysis complete! Results saved to {args.output_dir}")
    print(f"Processed {len(all_sparse_results)} samples successfully")


def aggregate_perplexity_results(results_list: List[Dict]) -> Dict:
    """Aggregate perplexity results across multiple samples."""
    if not results_list:
        return {}
    
    # Find the minimum number of steps across all samples
    min_steps = min(len(result['cumulative_perplexities']) for result in results_list)
    
    if min_steps == 0:
        return {}
    
    # Initialize aggregated results
    aggregated = {
        'use_sparse': results_list[0]['use_sparse'],
        'use_quest': results_list[0]['use_quest'],
        'p_value': results_list[0]['p_value'],
        'chunk_size': results_list[0].get('chunk_size', 16),
        'decode_steps': min_steps,
        'step_perplexities': [],
        'step_nlls': [],
        'cumulative_perplexities': [],
        'num_samples': len(results_list)
    }
    
    # Aggregate step by step
    for step in range(min_steps):
        # Collect values for this step across all samples
        step_ppls = [result['step_perplexities'][step] for result in results_list 
                    if step < len(result['step_perplexities'])]
        step_nlls_vals = [result['step_nlls'][step] for result in results_list 
                         if step < len(result['step_nlls'])]
        cum_ppls = [result['cumulative_perplexities'][step] for result in results_list 
                   if step < len(result['cumulative_perplexities'])]
        
        # Average across samples
        if step_ppls:
            aggregated['step_perplexities'].append(np.mean(step_ppls))
        if step_nlls_vals:
            aggregated['step_nlls'].append(np.mean(step_nlls_vals))
        if cum_ppls:
            aggregated['cumulative_perplexities'].append(np.mean(cum_ppls))
    
    # Compute final perplexity
    if aggregated['step_nlls']:
        aggregated['final_perplexity'] = np.mean(np.exp(aggregated['step_nlls']))
    
    return aggregated


if __name__ == "__main__":
    main()