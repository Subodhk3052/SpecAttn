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

class SimpleLlamaModelWithKVCache(nn.Module):
    """Simplified Llama model with explicit KV cache management for analysis."""
    
    def __init__(self, model_name: str, max_gen_len: int = 128, device: str = "cuda", use_device_map: bool = False):
        super().__init__()
        self.model_name = model_name  # Store the model name
        self.device = device
        self.use_device_map = use_device_map
        
        # Load model with appropriate device handling
        if use_device_map:
            # For very large models, use device_map but don't move afterwards
            self.model = LlamaForCausalLM.from_pretrained(
                model_name, 
                torch_dtype=torch.float16,
                device_map="auto"
            )
        else:
            # For smaller models, load and move to device manually
            self.model = LlamaForCausalLM.from_pretrained(
                model_name, 
                torch_dtype=torch.float16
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
        if sparse_mask is not None:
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

    def get_kv_cache_state(self, layer_idx: int) -> Dict:
        """Get current KV cache state for a specific layer."""
        cache = self.kv_caches[layer_idx]
        cache_len = cache['cache_len']
        return {
            'k_cache': cache['k_cache'][:, :, :cache_len, :].clone(),
            'v_cache': cache['v_cache'][:, :, :cache_len, :].clone(),
            'cache_len': cache_len
        }


class KVCacheSparsityAnalyzer:
    """Analyzer for studying KV cache effects under sparse attention."""
    
    def __init__(self, draft_model_name: str, target_model_name: str, mapping_file: str, 
                 max_gen_len: int = 128, device: str = "cuda", use_device_map: bool = False):
        self.device = device
        self.max_gen_len = max_gen_len
        self.use_device_map = use_device_map
        
        # Determine if we should use device_map based on model size hints
        draft_use_device_map = use_device_map or self._should_use_device_map(draft_model_name)
        target_use_device_map = use_device_map or self._should_use_device_map(target_model_name)
        
        # Load models
        print(f"Loading draft model: {draft_model_name}")
        self.draft_model = SimpleLlamaModelWithKVCache(draft_model_name, max_gen_len, device, draft_use_device_map)
        
        print(f"Loading target model: {target_model_name}")
        self.target_model = SimpleLlamaModelWithKVCache(target_model_name, max_gen_len, device, target_use_device_map)
        
        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(target_model_name)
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
    
    def _should_use_device_map(self, model_name: str) -> bool:
        """Determine if we should use device_map based on model name."""
        large_model_indicators = ['7b', '13b', '30b', '70b', 'large', 'xl']
        model_name_lower = model_name.lower()
        return any(indicator in model_name_lower for indicator in large_model_indicators)
    
    def create_sparse_mask(self, attention_weights: torch.Tensor, p: float) -> torch.Tensor:
        """Create sparse attention mask using nucleus sampling."""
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
                scores = avg_attention[b, q, :]
                
                if scores.numel() == 0:
                    continue
                
                # Sort and apply nucleus sampling - ensure all operations are on same device
                sorted_scores, sorted_indices = torch.sort(scores, descending=True)
                sorted_probs = F.softmax(sorted_scores, dim=-1)
                cumsum_scores = torch.cumsum(sorted_probs, dim=-1)
                
                # Find cutoff - use a safer approach
                p_tensor = torch.full_like(cumsum_scores[:1], p)  # Create tensor with same device/dtype
                cutoff_mask = cumsum_scores <= p_tensor
                
                # Ensure at least one token is selected
                if not cutoff_mask.any():
                    cutoff_mask[0] = True
                
                # Apply mask using boolean indexing on the same device
                selected_positions = sorted_indices[cutoff_mask]
                sparse_mask[b, q, selected_positions] = True
        
        return sparse_mask
    
    def analysis_1_draft_guided_sparse_decoding(self, input_text: str, num_decode_steps: int = 10, 
                                               p: float = 0.9, use_gt_tokens_for_decoding: bool = False) -> Dict:
        """
        Analysis 1: Use draft model attention to guide sparse decoding in target model.
        """
        print(f"Running Analysis 1: Draft-guided sparse decoding (p={p})")
        
        # Tokenize input
        tokens = self.tokenizer(input_text, return_tensors='pt', truncation=True, max_length=256)
        input_ids = tokens['input_ids'].to(self.device)
        print(f"Input tokens device: {input_ids.device}")
        
        # If using GT tokens for decoding, split input_ids into prefill and decode parts
        if use_gt_tokens_for_decoding:
            if input_ids.shape[1] <= num_decode_steps:
                raise ValueError("Input sequence too short for the requested number of decoding steps.")
            prefill_len = input_ids.shape[1] - num_decode_steps
            prefill_input_ids = input_ids[:, :prefill_len]
            decode_tokens = input_ids[:, prefill_len:]
        else:
            prefill_input_ids = input_ids
            decode_tokens = None
        
        # Reset KV caches
        self.draft_model.reset_kv_cache()
        self.target_model.reset_kv_cache()
        
        # Phase 1: Prefill both models
        print("Phase 1: Prefill")
        try:
            draft_prefill = self.draft_model.prefill(prefill_input_ids, return_attentions=True)
            print(f"Draft prefill successful")
        except Exception as e:
            print(f"Draft prefill error: {e}")
            raise
            
        # Save the target model's initial state for ground truth comparison
        print("Saving initial target model state...")
        initial_target_state = {}
        for layer_idx in self.target_model.kv_caches:
            initial_target_state[layer_idx] = {
                'k_cache': self.target_model.kv_caches[layer_idx]['k_cache'].clone() if self.target_model.kv_caches[layer_idx]['k_cache'] is not None else None,
                'v_cache': self.target_model.kv_caches[layer_idx]['v_cache'].clone() if self.target_model.kv_caches[layer_idx]['v_cache'] is not None else None,
                'cache_len': self.target_model.kv_caches[layer_idx]['cache_len']
            }
        
        try:
            target_prefill = self.target_model.prefill(prefill_input_ids, return_attentions=False)
            print(f"Target prefill successful")
        except Exception as e:
            print(f"Target prefill error: {e}")
            raise
        
        # Save target state after prefill
        sparse_target_state = {}
        for layer_idx in self.target_model.kv_caches:
            sparse_target_state[layer_idx] = {
                'k_cache': self.target_model.kv_caches[layer_idx]['k_cache'].clone(),
                'v_cache': self.target_model.kv_caches[layer_idx]['v_cache'].clone(),
                'cache_len': self.target_model.kv_caches[layer_idx]['cache_len']
            }
        
        # Initialize results
        results = {
            'input_text': input_text,
            'input_tokens': self.tokenizer.convert_ids_to_tokens(input_ids[0].cpu().tolist()),
            'sparse_decoded_tokens': [],
            'ground_truth_tokens': [],
            'kv_distances': {layer_idx: [] for layer_idx in self.layer_mapping.keys()},
            'decode_steps': []
        }
        
        # Phase 2: Decoding loop
        print("Phase 2: Decoding")
        if use_gt_tokens_for_decoding:
            current_token_sparse = prefill_input_ids.clone()
            current_token_gt = prefill_input_ids.clone()
        else:
            current_token_sparse = input_ids.clone()
            current_token_gt = input_ids.clone()
        
        # Ground truth state (separate tracking)
        gt_target_state = {}
        for layer_idx in sparse_target_state:
            gt_target_state[layer_idx] = {
                'k_cache': sparse_target_state[layer_idx]['k_cache'].clone(),
                'v_cache': sparse_target_state[layer_idx]['v_cache'].clone(),
                'cache_len': sparse_target_state[layer_idx]['cache_len']
            }
        
        for step in range(num_decode_steps):
            print(f"  Decode step {step + 1}/{num_decode_steps}")
            
            try:
                # === SPARSE PATH ===
                # Set sparse state
                for layer_idx in self.target_model.kv_caches:
                    self.target_model.kv_caches[layer_idx] = {
                        'k_cache': sparse_target_state[layer_idx]['k_cache'].clone(),
                        'v_cache': sparse_target_state[layer_idx]['v_cache'].clone(),
                        'cache_len': sparse_target_state[layer_idx]['cache_len']
                    }
                
                # Draft model decoding to get attention
                current_draft_token = current_token_sparse[:, -1:].clone()
                draft_decode = self.draft_model.decoding(current_draft_token, return_attentions=True)
                
                # Create sparse masks from draft attention
                sparse_masks = {}
                for target_layer_idx in self.layer_mapping.keys():
                    draft_layer_idx = self.layer_mapping[target_layer_idx]
                    if draft_layer_idx < len(draft_decode['attentions']):
                        draft_attention = draft_decode['attentions'][draft_layer_idx]
                        sparse_masks[target_layer_idx] = self.create_sparse_mask(draft_attention, p)
                
                # Target model sparse decoding
                current_target_token = current_token_sparse[:, -1:].clone()
                target_sparse_decode = self.target_model.decoding(
                    current_target_token, sparse_masks=sparse_masks, return_attentions=False
                )
                
                # Save sparse state after decoding
                for layer_idx in self.target_model.kv_caches:
                    sparse_target_state[layer_idx] = {
                        'k_cache': self.target_model.kv_caches[layer_idx]['k_cache'].clone(),
                        'v_cache': self.target_model.kv_caches[layer_idx]['v_cache'].clone(),
                        'cache_len': self.target_model.kv_caches[layer_idx]['cache_len']
                    }
                
                # === GROUND TRUTH PATH ===
                # Set ground truth state
                for layer_idx in self.target_model.kv_caches:
                    self.target_model.kv_caches[layer_idx] = {
                        'k_cache': gt_target_state[layer_idx]['k_cache'].clone(),
                        'v_cache': gt_target_state[layer_idx]['v_cache'].clone(),
                        'cache_len': gt_target_state[layer_idx]['cache_len']
                    }
                
                # Ground truth decoding (no sparse mask)
                current_gt_token = current_token_gt[:, -1:].clone()
                target_gt_decode = self.target_model.decoding(current_gt_token, return_attentions=False)
                
                # Save ground truth state after decoding
                for layer_idx in self.target_model.kv_caches:
                    gt_target_state[layer_idx] = {
                        'k_cache': self.target_model.kv_caches[layer_idx]['k_cache'].clone(),
                        'v_cache': self.target_model.kv_caches[layer_idx]['v_cache'].clone(),
                        'cache_len': self.target_model.kv_caches[layer_idx]['cache_len']
                    }
                
            except Exception as e:
                print(f"    Error in decode step {step + 1}: {e}")
                import traceback
                traceback.print_exc()
                raise
            
            # Get next tokens
            if use_gt_tokens_for_decoding:
                # Use the next token from the original input_ids
                sparse_next_token = decode_tokens[:, step:step+1].clone()
                gt_next_token = decode_tokens[:, step:step+1].clone()
            else:
                sparse_next_token = torch.argmax(target_sparse_decode['logits'][:, -1, :], dim=-1, keepdim=True)
                gt_next_token = torch.argmax(target_gt_decode['logits'][:, -1, :], dim=-1, keepdim=True)
            
            # Update sequences
            current_token_sparse = torch.cat([current_token_sparse, sparse_next_token], dim=1)
            current_token_gt = torch.cat([current_token_gt, gt_next_token], dim=1)
            
            # Record tokens
            sparse_token_text = self.tokenizer.decode(sparse_next_token[0].item())
            gt_token_text = self.tokenizer.decode(gt_next_token[0].item())
            results['sparse_decoded_tokens'].append(sparse_token_text)
            results['ground_truth_tokens'].append(gt_token_text)
            
            # Compute KV cache distances
            step_distances = {}
            for target_layer_idx in self.layer_mapping.keys():
                # Compare the sparse and ground truth states
                sparse_k = sparse_target_state[target_layer_idx]['k_cache']
                gt_k = gt_target_state[target_layer_idx]['k_cache']
                
                # L2 distance between K values
                k_distance = torch.norm(sparse_k - gt_k, p=2).item()
                
                step_distances[target_layer_idx] = k_distance
                results['kv_distances'][target_layer_idx].append(k_distance)
            
            results['decode_steps'].append({
                'step': step + 1,
                'sparse_token': sparse_token_text,
                'gt_token': gt_token_text,
                'kv_distances': step_distances
            })
            
            print(f"    Step {step + 1} completed: sparse='{sparse_token_text}', gt='{gt_token_text}'")
        
        return results
    
    def analysis_2_self_guided_sparse_decoding(self, input_text: str, num_decode_steps: int = 10, 
                                             p: float = 0.9, use_gt_tokens_for_decoding: bool = False) -> Dict:
        """
        Analysis 2: Use target model's own attention to guide sparse attention.
        """
        print(f"Running Analysis 2: Self-guided sparse decoding (p={p})")
        
        # Tokenize input
        tokens = self.tokenizer(input_text, return_tensors='pt', truncation=True, max_length=256)
        input_ids = tokens['input_ids'].to(self.device)
        
        # If using GT tokens for decoding, split input_ids into prefill and decode parts
        if use_gt_tokens_for_decoding:
            if input_ids.shape[1] <= num_decode_steps:
                raise ValueError("Input sequence too short for the requested number of decoding steps.")
            prefill_len = input_ids.shape[1] - num_decode_steps
            prefill_input_ids = input_ids[:, :prefill_len]
            decode_tokens = input_ids[:, prefill_len:]
        else:
            prefill_input_ids = input_ids
            decode_tokens = None
        
        # Reset KV caches
        self.target_model.reset_kv_cache()
        
        # Phase 1: Prefill
        print("Phase 1: Prefill")
        target_prefill = self.target_model.prefill(prefill_input_ids, return_attentions=True)
        
        # Save target state after prefill for both sparse and ground truth paths
        sparse_target_state = {}
        gt_target_state = {}
        for layer_idx in self.target_model.kv_caches:
            sparse_target_state[layer_idx] = {
                'k_cache': self.target_model.kv_caches[layer_idx]['k_cache'].clone(),
                'v_cache': self.target_model.kv_caches[layer_idx]['v_cache'].clone(),
                'cache_len': self.target_model.kv_caches[layer_idx]['cache_len']
            }
            gt_target_state[layer_idx] = {
                'k_cache': self.target_model.kv_caches[layer_idx]['k_cache'].clone(),
                'v_cache': self.target_model.kv_caches[layer_idx]['v_cache'].clone(),
                'cache_len': self.target_model.kv_caches[layer_idx]['cache_len']
            }
        
        # Initialize results
        results = {
            'input_text': input_text,
            'input_tokens': self.tokenizer.convert_ids_to_tokens(input_ids[0].cpu().tolist()),
            'sparse_decoded_tokens': [],
            'ground_truth_tokens': [],
            'kv_distances': {layer_idx: [] for layer_idx in range(self.target_model.num_layers)},
            'decode_steps': []
        }
        
        # Phase 2: Decoding loop
        print("Phase 2: Decoding")
        if use_gt_tokens_for_decoding:
            current_token_sparse = prefill_input_ids.clone()
            current_token_gt = prefill_input_ids.clone()
        else:
            current_token_sparse = input_ids.clone()
            current_token_gt = input_ids.clone()
        
        for step in range(num_decode_steps):
            print(f"  Decode step {step + 1}/{num_decode_steps}")
            
            try:
                # === SPARSE PATH ===
                # Set sparse state
                for layer_idx in self.target_model.kv_caches:
                    self.target_model.kv_caches[layer_idx] = {
                        'k_cache': sparse_target_state[layer_idx]['k_cache'].clone(),
                        'v_cache': sparse_target_state[layer_idx]['v_cache'].clone(),
                        'cache_len': sparse_target_state[layer_idx]['cache_len']
                    }
                
                # First pass: Get target model attention (without sparse mask)
                current_target_token = current_token_sparse[:, -1:].clone()
                temp_decode = self.target_model.decoding(current_target_token, return_attentions=True)
                
                # Save the state after getting attention (but don't use this for final sparse state)
                temp_state = {}
                for layer_idx in self.target_model.kv_caches:
                    temp_state[layer_idx] = {
                        'k_cache': self.target_model.kv_caches[layer_idx]['k_cache'].clone(),
                        'v_cache': self.target_model.kv_caches[layer_idx]['v_cache'].clone(),
                        'cache_len': self.target_model.kv_caches[layer_idx]['cache_len']
                    }
                
                # Create sparse masks from target model's own attention
                sparse_masks = {}
                for layer_idx in range(self.target_model.num_layers):
                    if layer_idx < len(temp_decode['attentions']):
                        attention = temp_decode['attentions'][layer_idx]
                        sparse_masks[layer_idx] = self.create_sparse_mask(attention, p)
                
                # Restore sparse state before second pass
                for layer_idx in self.target_model.kv_caches:
                    self.target_model.kv_caches[layer_idx] = {
                        'k_cache': sparse_target_state[layer_idx]['k_cache'].clone(),
                        'v_cache': sparse_target_state[layer_idx]['v_cache'].clone(),
                        'cache_len': sparse_target_state[layer_idx]['cache_len']
                    }
                
                # Second pass: Target model sparse decoding with sparse masks
                target_sparse_decode = self.target_model.decoding(
                    current_target_token, sparse_masks=sparse_masks, return_attentions=False
                )
                
                # Save sparse state after decoding
                for layer_idx in self.target_model.kv_caches:
                    sparse_target_state[layer_idx] = {
                        'k_cache': self.target_model.kv_caches[layer_idx]['k_cache'].clone(),
                        'v_cache': self.target_model.kv_caches[layer_idx]['v_cache'].clone(),
                        'cache_len': self.target_model.kv_caches[layer_idx]['cache_len']
                    }
                
                # === GROUND TRUTH PATH ===
                # Set ground truth state
                for layer_idx in self.target_model.kv_caches:
                    self.target_model.kv_caches[layer_idx] = {
                        'k_cache': gt_target_state[layer_idx]['k_cache'].clone(),
                        'v_cache': gt_target_state[layer_idx]['v_cache'].clone(),
                        'cache_len': gt_target_state[layer_idx]['cache_len']
                    }
                
                # Ground truth decoding
                current_gt_token = current_token_gt[:, -1:].clone()
                target_gt_decode = self.target_model.decoding(current_gt_token, return_attentions=False)
                
                # Save ground truth state after decoding
                for layer_idx in self.target_model.kv_caches:
                    gt_target_state[layer_idx] = {
                        'k_cache': self.target_model.kv_caches[layer_idx]['k_cache'].clone(),
                        'v_cache': self.target_model.kv_caches[layer_idx]['v_cache'].clone(),
                        'cache_len': self.target_model.kv_caches[layer_idx]['cache_len']
                    }
                
                # Clean up temporary state to free memory
                del temp_state
                torch.cuda.empty_cache()
                
            except Exception as e:
                print(f"    Error in decode step {step + 1}: {e}")
                import traceback
                traceback.print_exc()
                raise
            
            # Get next tokens
            if use_gt_tokens_for_decoding:
                sparse_next_token = decode_tokens[:, step:step+1].clone()
                gt_next_token = decode_tokens[:, step:step+1].clone()
            else:
                sparse_next_token = torch.argmax(target_sparse_decode['logits'][:, -1, :], dim=-1, keepdim=True)
                gt_next_token = torch.argmax(target_gt_decode['logits'][:, -1, :], dim=-1, keepdim=True)
            
            # Update sequences
            current_token_sparse = torch.cat([current_token_sparse, sparse_next_token], dim=1)
            current_token_gt = torch.cat([current_token_gt, gt_next_token], dim=1)
            
            # Record tokens
            sparse_token_text = self.tokenizer.decode(sparse_next_token[0].item())
            gt_token_text = self.tokenizer.decode(gt_next_token[0].item())
            results['sparse_decoded_tokens'].append(sparse_token_text)
            results['ground_truth_tokens'].append(gt_token_text)
            
            # Compute KV cache distances
            step_distances = {}
            for layer_idx in range(self.target_model.num_layers):
                # Compare the sparse and ground truth states
                sparse_k = sparse_target_state[layer_idx]['k_cache']
                gt_k = gt_target_state[layer_idx]['k_cache']
                
                # L2 distance between K values
                k_distance = torch.norm(sparse_k - gt_k, p=2).item()
                
                step_distances[layer_idx] = k_distance
                results['kv_distances'][layer_idx].append(k_distance)
            
            results['decode_steps'].append({
                'step': step + 1,
                'sparse_token': sparse_token_text,
                'gt_token': gt_token_text,
                'kv_distances': step_distances
            })
            
            print(f"    Step {step + 1} completed: sparse='{sparse_token_text}', gt='{gt_token_text}'")
        
        return results


def plot_kv_analysis_results(results_1: Dict, results_2: Dict, output_dir: str):
    """Create visualization plots for KV cache analysis."""
    os.makedirs(output_dir, exist_ok=True)
    
    # Plot 1: Token comparison
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 10))
    
    steps = list(range(1, len(results_1['sparse_decoded_tokens']) + 1))
    
    # Analysis 1 tokens
    ax1.text(0.02, 0.9, 'Sparse (Draft-guided)', transform=ax1.transAxes, fontweight='bold', color='red')
    sparse_text_1 = ' '.join(results_1['sparse_decoded_tokens'])
    ax1.text(0.02, 0.8, sparse_text_1[:100] + '...', transform=ax1.transAxes, wrap=True)
    
    ax1.text(0.02, 0.6, 'Ground Truth', transform=ax1.transAxes, fontweight='bold', color='blue')
    gt_text_1 = ' '.join(results_1['ground_truth_tokens'])
    ax1.text(0.02, 0.5, gt_text_1[:100] + '...', transform=ax1.transAxes, wrap=True)
    ax1.set_title('Analysis 1: Draft-Guided Sparse Decoding - Token Comparison')
    ax1.set_xlim(0, 1)
    ax1.set_ylim(0, 1)
    ax1.axis('off')
    
    # Analysis 2 tokens
    ax2.text(0.02, 0.9, 'Sparse (Self-guided)', transform=ax2.transAxes, fontweight='bold', color='red')
    sparse_text_2 = ' '.join(results_2['sparse_decoded_tokens'])
    ax2.text(0.02, 0.8, sparse_text_2[:100] + '...', transform=ax2.transAxes, wrap=True)
    
    ax2.text(0.02, 0.6, 'Ground Truth', transform=ax2.transAxes, fontweight='bold', color='blue')
    gt_text_2 = ' '.join(results_2['ground_truth_tokens'])
    ax2.text(0.02, 0.5, gt_text_2[:100] + '...', transform=ax2.transAxes, wrap=True)
    ax2.set_title('Analysis 2: Self-Guided Sparse Decoding - Token Comparison')
    ax2.set_xlim(0, 1)
    ax2.set_ylim(0, 1)
    ax2.axis('off')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'token_comparison.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # Plot 2: KV Cache Distance Evolution - Analysis 1
    if 'kv_distances' in results_1 and results_1['kv_distances']:
        plt.figure(figsize=(14, 8))
        
        # Get the maximum number of steps from any layer
        max_steps_1 = 0
        for layer_idx, distances in results_1['kv_distances'].items():
            if distances:
                max_steps_1 = max(max_steps_1, len(distances))
        
        if max_steps_1 > 0:
            steps = list(range(1, max_steps_1 + 1))
            
            for layer_idx in sorted(results_1['kv_distances'].keys()):
                distances = results_1['kv_distances'][layer_idx]
                if distances and len(distances) > 0:
                    # Ensure steps and distances have the same length
                    plot_steps = list(range(1, len(distances) + 1))
                    plt.plot(plot_steps, distances, marker='o', label=f'Layer {layer_idx}', linewidth=2, markersize=4)
            
            plt.xlabel('Decoding Step')
            plt.ylabel('L2 Distance (K Cache)')
            plt.title('Analysis 1: KV Cache Drift - Draft-Guided Sparse vs Ground Truth')
            plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.savefig(os.path.join(output_dir, 'kv_distance_analysis1.png'), dpi=300, bbox_inches='tight')
        
        plt.close()
    
    # Plot 3: KV Cache Distance Evolution - Analysis 2
    if 'kv_distances' in results_2 and results_2['kv_distances']:
        plt.figure(figsize=(14, 8))
        
        # Get the maximum number of steps from any layer
        max_steps_2 = 0
        for layer_idx, distances in results_2['kv_distances'].items():
            if distances:
                max_steps_2 = max(max_steps_2, len(distances))
        
        if max_steps_2 > 0:
            for layer_idx in sorted(results_2['kv_distances'].keys()):
                distances = results_2['kv_distances'][layer_idx]
                if distances and len(distances) > 0:
                    # Ensure steps and distances have the same length
                    plot_steps = list(range(1, len(distances) + 1))
                    plt.plot(plot_steps, distances, marker='s', label=f'Layer {layer_idx}', linewidth=2, markersize=4)
            
            plt.xlabel('Decoding Step')
            plt.ylabel('L2 Distance (K Cache)')
            plt.title('Analysis 2: KV Cache Drift - Self-Guided Sparse vs Ground Truth')
            plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.savefig(os.path.join(output_dir, 'kv_distance_analysis2.png'), dpi=300, bbox_inches='tight')
        
        plt.close()
    
    # Plot 4: Comparative KV Distance Analysis
    if ('kv_distances' in results_1 and results_1['kv_distances'] and 
        'kv_distances' in results_2 and results_2['kv_distances']):
        
        plt.figure(figsize=(16, 10))
        
        # Get common layers between both analyses
        common_layers = set(results_1['kv_distances'].keys()) & set(results_2['kv_distances'].keys())
        # Filter out layers with empty data
        common_layers = {layer for layer in common_layers 
                        if (results_1['kv_distances'][layer] and 
                            results_2['kv_distances'][layer])}
        
        if common_layers:
            num_layers = len(common_layers)
            cols = min(4, num_layers)
            rows = (num_layers + cols - 1) // cols
            
            for i, layer_idx in enumerate(sorted(common_layers)):
                plt.subplot(rows, cols, i + 1)
                
                distances_1 = results_1['kv_distances'][layer_idx]
                distances_2 = results_2['kv_distances'][layer_idx]
                
                if distances_1 and distances_2:
                    steps_1 = list(range(1, len(distances_1) + 1))
                    steps_2 = list(range(1, len(distances_2) + 1))
                    
                    plt.plot(steps_1, distances_1, 'r-o', label='Draft-guided', linewidth=2, markersize=3)
                    plt.plot(steps_2, distances_2, 'b-s', label='Self-guided', linewidth=2, markersize=3)
                    
                    plt.xlabel('Decoding Step')
                    plt.ylabel('L2 Distance')
                    plt.title(f'Layer {layer_idx}')
                    plt.grid(True, alpha=0.3)
                    
                    if i == 0:
                        plt.legend()
            
            plt.suptitle('Comparative KV Cache Distance Analysis', fontsize=16)
            plt.tight_layout()
            plt.savefig(os.path.join(output_dir, 'comparative_kv_analysis.png'), dpi=300, bbox_inches='tight')
        
        plt.close()
    
    # Plot 5: Average KV Distance per Layer
    if ('kv_distances' in results_1 and results_1['kv_distances'] and 
        'kv_distances' in results_2 and results_2['kv_distances']):
        
        plt.figure(figsize=(12, 8))
        
        # Get layers with non-empty data
        layers_1 = [layer for layer in sorted(results_1['kv_distances'].keys()) 
                   if results_1['kv_distances'][layer]]
        layers_2 = [layer for layer in sorted(results_2['kv_distances'].keys()) 
                   if results_2['kv_distances'][layer]]
        
        if layers_1 or layers_2:
            avg_distances_1 = [np.mean(results_1['kv_distances'][layer]) for layer in layers_1]
            avg_distances_2 = [np.mean(results_2['kv_distances'][layer]) for layer in layers_2]
            
            all_layers = sorted(set(layers_1) | set(layers_2))
            x_positions = np.arange(len(all_layers))
            width = 0.35
            
            # Prepare data for plotting
            plot_data_1 = []
            plot_data_2 = []
            
            for layer in all_layers:
                if layer in layers_1:
                    plot_data_1.append(np.mean(results_1['kv_distances'][layer]))
                else:
                    plot_data_1.append(0)
                
                if layer in layers_2:
                    plot_data_2.append(np.mean(results_2['kv_distances'][layer]))
                else:
                    plot_data_2.append(0)
            
            plt.bar(x_positions - width/2, plot_data_1, width, 
                   label='Draft-guided', alpha=0.8, color='red')
            plt.bar(x_positions + width/2, plot_data_2, width, 
                   label='Self-guided', alpha=0.8, color='blue')
            
            plt.xlabel('Layer Index')
            plt.ylabel('Average L2 Distance')
            plt.title('Average KV Cache Distance by Layer')
            plt.xticks(x_positions, [f'L{layer}' for layer in all_layers])
            plt.legend()
            plt.grid(True, alpha=0.3, axis='y')
            plt.tight_layout()
            plt.savefig(os.path.join(output_dir, 'average_kv_distance_by_layer.png'), dpi=300, bbox_inches='tight')
        
        plt.close()
    
    print(f"All plots saved to {output_dir}")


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
    parser = argparse.ArgumentParser(description='Analyze KV cache effects under sparse attention')
    parser.add_argument('--draft_model', default='JackFram/llama-160m', help='Draft model name')
    parser.add_argument('--target_model', default='meta-llama/Llama-2-7b-hf', help='Target model name')
    parser.add_argument('--mapping_file', default="../specattn/monotonic_mappings/monotonic_best_mapping.json", 
                       help='Path to layer mapping JSON file')
    parser.add_argument('--data_path', default="../data/longbench/gov_report.jsonl", help='Path to dataset')
    parser.add_argument('--output_dir', default='./kv_cache_results', help='Output directory for results')
    parser.add_argument('--num_samples', type=int, default=2, help='Number of samples to analyze')
    parser.add_argument('--num_decode_steps', type=int, default=15, help='Number of decoding steps')
    parser.add_argument('--p_value', type=float, default=0.9, help='Nucleus sampling threshold')
    parser.add_argument('--max_gen_len', type=int, default=128, help='Maximum generation length')
    parser.add_argument('--max_input_len', type=int, default=256, help='Maximum input sequence length')
    parser.add_argument('--use_device_map', action='store_true', 
                       help='Use device_map="auto" for large models (may cause issues with model copying)')
    parser.add_argument('--analysis_type', choices=['1', '2', 'both'], default='both',
                       help='Which analysis to run: 1=draft-guided, 2=self-guided, both=run both')
    parser.add_argument('--use_gt_tokens_for_decoding', action='store_true',
                       help='Use ground truth tokens for decoding instead of argmax (for ablation analysis)')

    args = parser.parse_args()
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Initialize analyzer
    analyzer = KVCacheSparsityAnalyzer(
        args.draft_model, 
        args.target_model, 
        args.mapping_file,
        args.max_gen_len,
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
    all_results_1 = []
    all_results_2 = []
    
    # Run analyses on each text sample
    for i, text in enumerate(texts):
        print(f"\n{'='*50}")
        print(f"Processing sample {i+1}/{len(texts)}")
        
        # Memory cleanup before each sample
        torch.cuda.empty_cache()
        
        # Truncate text if too long
        tokens = analyzer.tokenizer(text, return_tensors='pt', truncation=True, max_length=args.max_input_len)
        if tokens['input_ids'].shape[1] < 10:  # Skip very short texts
            print("Text too short, skipping...")
            continue
            
        truncated_text = analyzer.tokenizer.decode(tokens['input_ids'][0], skip_special_tokens=True)
        print(f"Input text: {truncated_text[:100]}...")
        
        try:
            results_1 = None
            results_2 = None
            
            # Analysis 1: Draft-guided sparse decoding
            if args.analysis_type in ['1', 'both']:
                print("\n--- Starting Analysis 1 ---")
                results_1 = analyzer.analysis_1_draft_guided_sparse_decoding(
                    truncated_text, args.num_decode_steps, args.p_value, use_gt_tokens_for_decoding=args.use_gt_tokens_for_decoding
                )
                all_results_1.append(results_1)
                print("--- Analysis 1 Complete ---")
                
                # Memory cleanup between analyses
                torch.cuda.empty_cache()
            
            # Analysis 2: Self-guided sparse decoding  
            if args.analysis_type in ['2', 'both']:
                print("\n--- Starting Analysis 2 ---")
                results_2 = analyzer.analysis_2_self_guided_sparse_decoding(
                    truncated_text, args.num_decode_steps, args.p_value, use_gt_tokens_for_decoding=args.use_gt_tokens_for_decoding
                )
                all_results_2.append(results_2)
                print("--- Analysis 2 Complete ---")
                
                # Memory cleanup after analyses
                torch.cuda.empty_cache()
            
            # Create plots for this sample (only if both analyses were run)
            if results_1 is not None and results_2 is not None:
                sample_output_dir = os.path.join(args.output_dir, f'sample_{i+1}')
                plot_kv_analysis_results(results_1, results_2, sample_output_dir)
            
            # Print summary for this sample
            print(f"\nSample {i+1} Results:")
            if results_1 is not None:
                print(f"Analysis 1 - Draft-guided:")
                print(f"  Sparse tokens: {' '.join(results_1['sparse_decoded_tokens'])}")
                print(f"  Ground truth: {' '.join(results_1['ground_truth_tokens'])}")
                
                # Print average KV distances
                avg_dist_1 = {layer: np.mean(dists) for layer, dists in results_1['kv_distances'].items()}
                print(f"  Average KV distances: {avg_dist_1}")
            
            if results_2 is not None:
                print(f"Analysis 2 - Self-guided:")
                print(f"  Sparse tokens: {' '.join(results_2['sparse_decoded_tokens'])}")
                print(f"  Ground truth: {' '.join(results_2['ground_truth_tokens'])}")
                
                # Print average KV distances
                avg_dist_2 = {layer: np.mean(dists) for layer, dists in results_2['kv_distances'].items()}
                print(f"  Average KV distances: {avg_dist_2}")
            
        except Exception as e:
            print(f"Error processing sample {i+1}: {e}")
            # Print GPU memory info for debugging
            if torch.cuda.is_available():
                print(f"GPU memory: {torch.cuda.memory_allocated()/1e9:.2f}GB allocated, {torch.cuda.memory_reserved()/1e9:.2f}GB reserved")
            
            # Force cleanup on error
            torch.cuda.empty_cache()
            continue
    
    # Save aggregated results
    if all_results_1 and all_results_2:
        aggregated_results = {
            'analysis_1_results': all_results_1,
            'analysis_2_results': all_results_2,
            'parameters': {
                'draft_model': args.draft_model,
                'target_model': args.target_model,
                'p_value': args.p_value,
                'num_decode_steps': args.num_decode_steps,
                'num_samples': len(all_results_1)
            }
        }
        
        results_file = os.path.join(args.output_dir, 'aggregated_results.json')
        with open(results_file, 'w') as f:
            json.dump(aggregated_results, f, indent=2, default=str)
        
        # Create aggregated analysis plots
        if len(all_results_1) > 1:
            print("\nCreating aggregated analysis...")
            
            try:
                # Compute average KV distances across all samples
                avg_results_1 = aggregate_results(all_results_1)
                
                if all_results_2:  # Only aggregate if we have results_2
                    avg_results_2 = aggregate_results(all_results_2)
                else:
                    # Create dummy results_2 for plotting compatibility
                    avg_results_2 = {
                        'input_text': "No Analysis 2 data",
                        'sparse_decoded_tokens': [],
                        'ground_truth_tokens': [],
                        'kv_distances': {},
                        'decode_steps': []
                    }
                
                # Only create plots if we have meaningful data
                if (avg_results_1.get('kv_distances') and 
                    any(distances for distances in avg_results_1['kv_distances'].values())):
                    
                    aggregated_dir = os.path.join(args.output_dir, 'aggregated')
                    plot_kv_analysis_results(avg_results_1, avg_results_2, aggregated_dir)
                    print("Aggregated plots created successfully")
                else:
                    print("No meaningful aggregated data to plot")
                    
            except Exception as e:
                print(f"Error creating aggregated analysis: {e}")
                import traceback
                traceback.print_exc()
    
    print(f"\nAnalysis complete! Results saved to {args.output_dir}")
    print(f"Processed {len(all_results_1)} samples successfully")


def aggregate_results(results_list: List[Dict]) -> Dict:
    """Aggregate results across multiple samples."""
    if not results_list:
        return {}
    
    # Get common structure from first result
    template = results_list[0]
    
    aggregated = {
        'input_text': f"Aggregated across {len(results_list)} samples",
        'sparse_decoded_tokens': [],
        'ground_truth_tokens': [],
        'kv_distances': {},
        'decode_steps': []
    }
    
    # Aggregate KV distances
    all_layers = set()
    for result in results_list:
        all_layers.update(result['kv_distances'].keys())
    
    for layer in all_layers:
        layer_distances = []
        for result in results_list:
            if layer in result['kv_distances']:
                layer_distances.extend(result['kv_distances'][layer])
        
        if layer_distances:
            # Group by step and average
            max_steps = max(len(result['kv_distances'][layer]) for result in results_list 
                          if layer in result['kv_distances'])
            
            aggregated['kv_distances'][layer] = []
            for step in range(max_steps):
                step_distances = []
                for result in results_list:
                    if layer in result['kv_distances'] and step < len(result['kv_distances'][layer]):
                        step_distances.append(result['kv_distances'][layer][step])
                
                if step_distances:
                    aggregated['kv_distances'][layer].append(np.mean(step_distances))

    return aggregated
    
    def _create_model_copy(self, source_model, input_ids):
        """Create a copy of the model for ground truth comparison."""
        try:
            # Create new model instance
            copy_model = SimpleLlamaModelWithKVCache(
                source_model.model_name, self.max_gen_len, self.device, False
            )
            copy_model.reset_kv_cache()
            copy_model.prefill(input_ids, return_attentions=False)
            return copy_model
        except Exception as e:
            print(f"Model copy creation failed: {e}")
            return None
    
    def _create_fallback_model(self, input_ids):
        """Create a fallback model using a simpler approach."""
        try:
            # Use a very simple approach - just track the original model's KV cache state
            # and restore it when needed
            print("Fallback: Using state tracking approach")
            
            # Save original state
            original_kv_state = {}
            for layer_idx in self.target_model.kv_caches:
                original_kv_state[layer_idx] = {
                    'k_cache': self.target_model.kv_caches[layer_idx]['k_cache'].clone(),
                    'v_cache': self.target_model.kv_caches[layer_idx]['v_cache'].clone(),
                    'cache_len': self.target_model.kv_caches[layer_idx]['cache_len']
                }
            
            # Create a simple wrapper that uses the same model but different cache
            class FallbackModel:
                def __init__(self, base_model, original_state):
                    self.base_model = base_model
                    self.original_state = original_state
                    self.current_state = {}
                    # Initialize with original state
                    for layer_idx in original_state:
                        self.current_state[layer_idx] = {
                            'k_cache': original_state[layer_idx]['k_cache'].clone(),
                            'v_cache': original_state[layer_idx]['v_cache'].clone(),
                            'cache_len': original_state[layer_idx]['cache_len']
                        }
                
                def decoding(self, input_tokens, return_attentions=False):
                    # Temporarily swap the cache state
                    original_cache = self.base_model.kv_caches
                    self.base_model.kv_caches = self.current_state
                    
                    try:
                        result = self.base_model.decoding(input_tokens, return_attentions=return_attentions)
                        # Update our state
                        for layer_idx in self.current_state:
                            self.current_state[layer_idx] = {
                                'k_cache': self.base_model.kv_caches[layer_idx]['k_cache'].clone(),
                                'v_cache': self.base_model.kv_caches[layer_idx]['v_cache'].clone(),
                                'cache_len': self.base_model.kv_caches[layer_idx]['cache_len']
                            }
                        return result
                    finally:
                        # Restore original cache
                        self.base_model.kv_caches = original_cache
                
                def get_kv_cache_state(self, layer_idx):
                    cache = self.current_state[layer_idx]
                    cache_len = cache['cache_len']
                    return {
                        'k_cache': cache['k_cache'][:, :, :cache_len, :].clone(),
                        'v_cache': cache['v_cache'][:, :, :cache_len, :].clone(),
                        'cache_len': cache_len
                    }
            
            return FallbackModel(self.target_model, original_kv_state)
            
        except Exception as e:
            print(f"Fallback model creation failed: {e}")
            return None


if __name__ == "__main__":
    main()