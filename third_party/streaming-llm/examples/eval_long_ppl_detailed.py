import torch
from tqdm import tqdm
import os
import json
import math
import numpy as np
import matplotlib.pyplot as plt
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset
from torch.nn import CrossEntropyLoss
from streaming_llm.kv_cache import StartRecentKVCache
from streaming_llm.utils import parse_args, load
import argparse
from typing import Dict, List, Tuple, Optional

device = "cuda"

class StreamingLLMPerplexityAnalyzer:
    """Analyzer for perplexity evaluation with StreamingLLM method (StartRecentKVCache)."""
    
    def __init__(self, model_name_or_path: str, start_size: int = 4, recent_size: int = 512, 
                 device: str = "cuda", use_device_map: bool = True):
        self.device = device
        self.start_size = start_size
        self.recent_size = recent_size
        self.use_device_map = use_device_map
        
        # Load model and tokenizer
        print(f"Loading model: {model_name_or_path}")
        if use_device_map:
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name_or_path,
                device_map="auto",
                torch_dtype=torch.float16,
                trust_remote_code=True,
            )
        else:
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name_or_path,
                torch_dtype=torch.float16,
                trust_remote_code=True,
            )
            self.model = self.model.to(device)
        
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name_or_path,
            trust_remote_code=True,
        )
        
        if self.tokenizer.pad_token_id is None:
            if self.tokenizer.eos_token_id is not None:
                self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
            else:
                self.tokenizer.pad_token_id = 0
        
        self.model.eval()
        self.config = self.model.config
        
        # Initialize StreamingLLM KV cache
        self._setup_streamingllm_kv_cache()
        
        # Loss function for perplexity calculation
        self.loss_fn = CrossEntropyLoss(reduction="none")
        
        # Store results
        self.results = {
            'use_streamingllm': True,  # Flag to identify StreamingLLM method results
            'start_size': start_size,
            'recent_size': recent_size,
            'cache_size': start_size + recent_size,
            'step_perplexities': [],
            'step_nlls': [],
            'cumulative_perplexities': [],
            'tokens': [],
            'target_tokens': [],
            'cache_eviction_stats': [],
            'memory_usage': []
        }
    
    def _setup_streamingllm_kv_cache(self):
        """Setup StreamingLLM KV cache based on model type."""
        if "llama" in self.config.model_type:
            k_seq_dim = v_seq_dim = 2
        elif "mpt" in self.config.model_type:
            v_seq_dim = 2
            k_seq_dim = 3
        elif "pythia" in self.config.model_type:
            k_seq_dim = v_seq_dim = 2
        elif "falcon" in self.config.model_type:
            v_seq_dim = 1
            k_seq_dim = 1
        else:
            raise ValueError(f"Unsupported model type: {self.config.model_type}")
        
        self.kv_cache = StartRecentKVCache(
            start_size=self.start_size,
            recent_size=self.recent_size,
            k_seq_dim=k_seq_dim,
            v_seq_dim=v_seq_dim,
        )
        
        print(f"StreamingLLM KV Cache initialized: start_size={self.start_size}, recent_size={self.recent_size}, "
              f"cache_size={self.start_size + self.recent_size}")
    
    def print_gpu_memory_usage(self):
        """Print current GPU memory usage for debugging."""
        if torch.cuda.is_available():
            for i in range(torch.cuda.device_count()):
                allocated = torch.cuda.memory_allocated(i) / 1024**3
                reserved = torch.cuda.memory_reserved(i) / 1024**3
                total = torch.cuda.get_device_properties(i).total_memory / 1024**3
                free = total - allocated
                print(f"GPU {i}: {allocated:.2f}GB allocated, {reserved:.2f}GB reserved, "
                      f"{free:.2f}GB free, {total:.2f}GB total")
    
    def evaluate_perplexity(self, text: str, max_decode_steps: int = 1024, 
                           prefill_ratio: float = 0.1, print_tokens: bool = True) -> Dict:
        """
        Evaluate perplexity using StreamingLLM method (StartRecentKVCache).
        
        Args:
            text: Input text to evaluate
            max_decode_steps: Maximum number of decoding steps
            prefill_ratio: Ratio of sequence to use for prefill (rest for decoding)
            print_tokens: Whether to print prefill and decoded tokens for debugging
            
        Returns:
            Dictionary with perplexity results
        """
        print(f"Evaluating perplexity with StreamingLLM method: start_size={self.start_size}, "
              f"recent_size={self.recent_size}")
        
        # Ensure no gradients are computed during evaluation
        torch.set_grad_enabled(False)
        
        # Open file for token output if requested
        token_file = None
        if print_tokens:
            token_file = open('h2o_outputs.tmp', 'w')
        
        # Tokenize input
        tokens = self.tokenizer(text, return_tensors='pt', truncation=True, max_length=2048)
        input_ids = tokens['input_ids']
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
            token_file.write("PREFILL TOKENS (H2O Method):\n")
            token_file.write("="*60 + "\n")
            prefill_text = self.tokenizer.decode(prefill_tokens[0], skip_special_tokens=True)
            token_file.write(f"Prefill text: {prefill_text}\n")
            token_file.write(f"Prefill token IDs: {prefill_tokens[0].tolist()}\n")
            token_file.write("="*60 + "\n")
        
        # Reset results for this evaluation
        self.results['step_perplexities'] = []
        self.results['step_nlls'] = []
        self.results['cumulative_perplexities'] = []
        self.results['tokens'] = []
        self.results['target_tokens'] = []
        self.results['cache_eviction_stats'] = []
        self.results['memory_usage'] = []
        
        # Prefill phase
        print("Prefill phase...")
        print("Memory before prefill:")
        self.print_gpu_memory_usage()
        
        prefill_tokens = prefill_tokens.to(self.device)
        with torch.no_grad():
            outputs = self.model(prefill_tokens, use_cache=True)
            past_key_values = outputs.past_key_values
        
        print("Memory after prefill:")
        self.print_gpu_memory_usage()
        
        # Decoding phase
        print("Decoding phase...")
        cumulative_nlls = []
        
        # Print header for decoded tokens if requested
        if print_tokens:
            token_file.write("\n" + "="*60 + "\n")
            token_file.write("DECODED TOKENS (H2O Method):\n")
            token_file.write("="*60 + "\n")
            token_file.write(f"{'Step':<6} {'Input Token':<20} {'Target Token':<20} {'Decoded':<20} "
                           f"{'Step PPL':<10} {'Cache Size':<12}\n")
            token_file.write("-" * 90 + "\n")
        
        for step in tqdm(range(actual_decode_steps), desc="Computing perplexity with H2O"):
            current_token = decode_tokens[:, step:step+1].to(self.device)
            target_token = target_tokens[:, step:step+1].to(self.device)
            
            try:
                with torch.no_grad():
                    outputs = self.model(
                        current_token,
                        past_key_values=past_key_values,
                        use_cache=True,
                    )
                    logits = outputs.logits.view(-1, self.config.vocab_size)
                    past_key_values = outputs.past_key_values
                    # Apply StreamingLLM KV cache eviction
                    if past_key_values is not None:
                        cache_size_before = past_key_values[0][0].size(2) if past_key_values[0] else 0
                        past_key_values = self.kv_cache(past_key_values)
                        cache_size_after = past_key_values[0][0].size(2) if past_key_values[0] else 0
                        
                        # Record cache eviction stats
                        eviction_info = {
                            'step': step,
                            'cache_size_before': cache_size_before,
                            'cache_size_after': cache_size_after,
                            'evicted': cache_size_before > cache_size_after
                        }
                        self.results['cache_eviction_stats'].append(eviction_info)
                    
                    # Compute loss
                    label = target_token.view(-1)
                    nll = self.loss_fn(logits, label)
                    step_nll = nll.item()
                    cumulative_nlls.append(step_nll)
                    
                    # Step perplexity
                    step_ppl = torch.exp(nll).item()
                    
                    # Cumulative perplexity - should be exponentiated mean of NLLs
                    cumulative_ppl = torch.exp(torch.tensor(cumulative_nlls).mean()).item()
                    
                    # Decode tokens for printing
                    input_token_text = self.tokenizer.decode(current_token[0].item())
                    target_token_text = self.tokenizer.decode(target_token[0].item())
                    decoded_token_text = self.tokenizer.decode(torch.argmax(logits, dim=-1).item())
                    
                    # Print tokens if requested
                    if print_tokens:
                        cache_size = past_key_values[0][0].size(2) if past_key_values[0] else 0
                        token_file.write(f"{step:<6} {input_token_text:<20} {target_token_text:<20} "
                                       f"{decoded_token_text:<20} {step_ppl:<10.3f} {cache_size:<12}\n")
                    
                    # Store results
                    self.results['step_nlls'].append(step_nll)
                    self.results['step_perplexities'].append(step_ppl)
                    self.results['cumulative_perplexities'].append(cumulative_ppl)
                    self.results['tokens'].append(input_token_text)
                    self.results['target_tokens'].append(target_token_text)
                    
                    # Record memory usage
                    if torch.cuda.is_available():
                        memory_info = {
                            'step': step,
                            'allocated_gb': torch.cuda.memory_allocated() / 1024**3,
                            'reserved_gb': torch.cuda.memory_reserved() / 1024**3
                        }
                        self.results['memory_usage'].append(memory_info)
                    
                    if step % 100 == 0:
                        print(f"Step {step}: step_ppl={step_ppl:.3f}, cum_ppl={cumulative_ppl:.3f}")
                
                # Memory cleanup to prevent accumulation
                if step % 50 == 0:
                    # Force garbage collection every 50 steps
                    import gc
                    gc.collect()
                    
                    # Print memory usage every 100 steps
                    if step % 100 == 0:
                        print(f"Memory at step {step}:")
                        self.print_gpu_memory_usage()
                
            except Exception as e:
                print(f"Error at step {step}: {e}")
                raise e
        
        # Close token file if opened
        if token_file:
            token_file.close()
        
        # Final perplexity - use the same method as eval_long_ppl.py
        if cumulative_nlls:
            # Convert floats to tensors, then stack and compute mean, then exponentiate
            nll_tensors = [torch.tensor(nll) for nll in cumulative_nlls]
            final_ppl = torch.exp(torch.stack(nll_tensors).mean()).item()
            self.results['final_perplexity'] = final_ppl
            print(f"Final perplexity (StreamingLLM method): {final_ppl:.3f}")
        
        return self.results

    def evaluate_perplexity_full_attention(self, text: str, max_decode_steps: int = 1024, 
                                         prefill_ratio: float = 0.1, print_tokens: bool = True) -> Dict:
        """
        Evaluate perplexity with full attention (no H2O cache management) for comparison.
        
        Args:
            text: Input text to evaluate
            max_decode_steps: Maximum number of decoding steps
            prefill_ratio: Ratio of sequence to use for prefill (rest for decoding)
            print_tokens: Whether to print prefill and decoded tokens for debugging
            
        Returns:
            Dictionary with perplexity results
        """
        print(f"Evaluating perplexity with full attention (no H2O cache management)")
        
        # Ensure no gradients are computed during evaluation
        torch.set_grad_enabled(False)
        
        # Open file for token output if requested
        token_file = None
        if print_tokens:
            token_file = open('full_attention_outputs.tmp', 'w')
        
        # Tokenize input
        tokens = self.tokenizer(text, return_tensors='pt', truncation=True, max_length=2048)
        input_ids = tokens['input_ids']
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
            token_file.write("PREFILL TOKENS (Full Attention):\n")
            token_file.write("="*60 + "\n")
            prefill_text = self.tokenizer.decode(prefill_tokens[0], skip_special_tokens=True)
            token_file.write(f"Prefill text: {prefill_text}\n")
            token_file.write(f"Prefill token IDs: {prefill_tokens[0].tolist()}\n")
            token_file.write("="*60 + "\n")
        
        # Initialize results for full attention
        results = {
            'use_streamingllm': False,
            'start_size': None,
            'recent_size': None,
            'cache_size': None,
            'step_perplexities': [],
            'step_nlls': [],
            'cumulative_perplexities': [],
            'tokens': [],
            'target_tokens': [],
            'cache_eviction_stats': [],
            'memory_usage': []
        }
        
        # Prefill phase
        print("Prefill phase (full attention)...")
        print("Memory before prefill:")
        self.print_gpu_memory_usage()
        
        prefill_tokens = prefill_tokens.to(self.device)
        with torch.no_grad():
            outputs = self.model(prefill_tokens, use_cache=True)
            past_key_values = outputs.past_key_values
        
        print("Memory after prefill:")
        self.print_gpu_memory_usage()
        
        # Decoding phase
        print("Decoding phase (full attention)...")
        cumulative_nlls = []
        
        # Print header for decoded tokens if requested
        if print_tokens:
            token_file.write("\n" + "="*60 + "\n")
            token_file.write("DECODED TOKENS (Full Attention):\n")
            token_file.write("="*60 + "\n")
            token_file.write(f"{'Step':<6} {'Input Token':<20} {'Target Token':<20} {'Decoded':<20} "
                           f"{'Step PPL':<10} {'Cache Size':<12}\n")
            token_file.write("-" * 90 + "\n")
        
        for step in tqdm(range(actual_decode_steps), desc="Computing perplexity with full attention"):
            current_token = decode_tokens[:, step:step+1].to(self.device)
            target_token = target_tokens[:, step:step+1].to(self.device)
            
            try:
                with torch.no_grad():
                    outputs = self.model(
                        current_token,
                        past_key_values=past_key_values,
                        use_cache=True,
                    )
                    logits = outputs.logits.view(-1, self.config.vocab_size)
                    past_key_values = outputs.past_key_values
                    
                    # No StreamingLLM cache management - keep full cache
                    cache_size = past_key_values[0][0].size(2) if past_key_values[0] else 0
                    
                    # Record cache stats (no evictions in full attention)
                    eviction_info = {
                        'step': step,
                        'cache_size_before': cache_size,
                        'cache_size_after': cache_size,
                        'evicted': False
                    }
                    results['cache_eviction_stats'].append(eviction_info)
                    
                    # Compute loss
                    label = target_token.view(-1)
                    nll = self.loss_fn(logits, label)
                    step_nll = nll.item()
                    cumulative_nlls.append(step_nll)
                    
                    # Step perplexity
                    step_ppl = torch.exp(nll).item()
                    
                    # Cumulative perplexity - should be exponentiated mean of NLLs
                    cumulative_ppl = torch.exp(torch.tensor(cumulative_nlls).mean()).item()
                    
                    # Decode tokens for printing
                    input_token_text = self.tokenizer.decode(current_token[0].item())
                    target_token_text = self.tokenizer.decode(target_token[0].item())
                    decoded_token_text = self.tokenizer.decode(torch.argmax(logits, dim=-1).item())
                    
                    # Print tokens if requested
                    if print_tokens:
                        token_file.write(f"{step:<6} {input_token_text:<20} {target_token_text:<20} "
                                       f"{decoded_token_text:<20} {step_ppl:<10.3f} {cache_size:<12}\n")
                    
                    # Store results
                    results['step_nlls'].append(step_nll)
                    results['step_perplexities'].append(step_ppl)
                    results['cumulative_perplexities'].append(cumulative_ppl)
                    results['tokens'].append(input_token_text)
                    results['target_tokens'].append(target_token_text)
                    
                    # Record memory usage
                    if torch.cuda.is_available():
                        memory_info = {
                            'step': step,
                            'allocated_gb': torch.cuda.memory_allocated() / 1024**3,
                            'reserved_gb': torch.cuda.memory_reserved() / 1024**3
                        }
                        results['memory_usage'].append(memory_info)
                    
                    if step % 100 == 0:
                        print(f"Step {step}: step_ppl={step_ppl:.3f}, cum_ppl={cumulative_ppl:.3f}")
                
                # Memory cleanup to prevent accumulation
                if step % 50 == 0:
                    # Force garbage collection every 50 steps
                    import gc
                    gc.collect()
                    
                    # Print memory usage every 100 steps
                    if step % 100 == 0:
                        print(f"Memory at step {step}:")
                        self.print_gpu_memory_usage()
                
            except Exception as e:
                print(f"Error at step {step}: {e}")
                raise e
        
        # Close token file if opened
        if token_file:
            token_file.close()
        
        # Final perplexity - use the same method as eval_long_ppl.py
        if cumulative_nlls:
            # Convert floats to tensors, then stack and compute mean, then exponentiate
            nll_tensors = [torch.tensor(nll) for nll in cumulative_nlls]
            final_ppl = torch.exp(torch.stack(nll_tensors).mean()).item()
            results['final_perplexity'] = final_ppl
            print(f"Final perplexity (full attention): {final_ppl:.3f}")
        
        return results


def plot_perplexity_comparison(streamingllm_results: Dict, full_attention_results: Dict, output_dir: str):
    """Create visualization plots comparing StreamingLLM method vs full attention."""
    os.makedirs(output_dir, exist_ok=True)
    
    # Extract data
    streamingllm_step_ppls = streamingllm_results['step_perplexities']
    streamingllm_cumulative_ppls = streamingllm_results['cumulative_perplexities']
    streamingllm_cache_stats = streamingllm_results['cache_eviction_stats']
    streamingllm_memory_usage = streamingllm_results['memory_usage']
    
    full_step_ppls = full_attention_results['step_perplexities']
    full_cumulative_ppls = full_attention_results['cumulative_perplexities']
    full_cache_stats = full_attention_results['cache_eviction_stats']
    full_memory_usage = full_attention_results['memory_usage']
    
    # Create step indices
    streamingllm_steps = list(range(1, len(streamingllm_step_ppls) + 1))
    full_steps = list(range(1, len(full_step_ppls) + 1))
    
    # Plot 1: Step-wise Perplexity Comparison
    plt.figure(figsize=(12, 8))
    plt.plot(streamingllm_steps, streamingllm_step_ppls, 'b-', alpha=0.7, label='StreamingLLM Method', linewidth=2)
    plt.plot(full_steps, full_step_ppls, 'r-', alpha=0.7, label='Full Attention', linewidth=2)
    plt.xlabel('Decoding Step')
    plt.ylabel('Step Perplexity')
    plt.title(f'Step-wise Perplexity Comparison: StreamingLLM vs Full Attention\n'
              f'(StreamingLLM: start_size={streamingllm_results["start_size"]}, recent_size={streamingllm_results["recent_size"]})')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.yscale('log')  # Log scale for better visualization
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'step_perplexity_comparison.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # Plot 2: Cumulative Perplexity Comparison
    plt.figure(figsize=(12, 8))
    plt.plot(streamingllm_steps, streamingllm_cumulative_ppls, 'b-', label='StreamingLLM Method', linewidth=2)
    plt.plot(full_steps, full_cumulative_ppls, 'r-', label='Full Attention', linewidth=2)
    plt.xlabel('Decoding Step')
    plt.ylabel('Cumulative Perplexity')
    plt.title(f'Cumulative Perplexity Comparison: StreamingLLM vs Full Attention\n'
              f'(StreamingLLM: start_size={streamingllm_results["start_size"]}, recent_size={streamingllm_results["recent_size"]})')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'cumulative_perplexity_comparison.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # Plot 3: Cache Size Over Time Comparison
    if streamingllm_cache_stats and full_cache_stats:
        plt.figure(figsize=(12, 8))
        
        # StreamingLLM cache sizes
        streamingllm_steps_cache = [stat['step'] for stat in streamingllm_cache_stats]
        streamingllm_cache_sizes = [stat['cache_size_after'] for stat in streamingllm_cache_stats]
        streamingllm_evictions = [stat['evicted'] for stat in streamingllm_cache_stats]
        
        # Full attention cache sizes
        full_steps_cache = [stat['step'] for stat in full_cache_stats]
        full_cache_sizes = [stat['cache_size_after'] for stat in full_cache_stats]
        
        # Plot both
        plt.plot(streamingllm_steps_cache, streamingllm_cache_sizes, 'b-', label='StreamingLLM Method', linewidth=2)
        plt.plot(full_steps_cache, full_cache_sizes, 'r-', label='Full Attention', linewidth=2)
        
        # Mark StreamingLLM eviction points
        eviction_steps = [step for step, evicted in zip(streamingllm_steps_cache, streamingllm_evictions) if evicted]
        eviction_sizes = [size for step, size, evicted in zip(streamingllm_steps_cache, streamingllm_cache_sizes, streamingllm_evictions) if evicted]
        if eviction_steps:
            plt.scatter(eviction_steps, eviction_sizes, color='red', s=50, 
                       label='StreamingLLM Cache Eviction', zorder=5)
        
        # Add horizontal line for StreamingLLM cache size limit
        if streamingllm_results['cache_size']:
            plt.axhline(y=streamingllm_results['cache_size'], color='orange', linestyle='--', 
                       label=f'StreamingLLM Cache Limit ({streamingllm_results["cache_size"]})', alpha=0.7)
        
        plt.xlabel('Decoding Step')
        plt.ylabel('KV Cache Size')
        plt.title(f'KV Cache Size Comparison: StreamingLLM vs Full Attention\n'
                  f'(StreamingLLM: start_size={streamingllm_results["start_size"]}, recent_size={streamingllm_results["recent_size"]})')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'cache_size_comparison.png'), dpi=300, bbox_inches='tight')
        plt.close()
    
    # Plot 4: Memory Usage Over Time Comparison
    if streamingllm_memory_usage and full_memory_usage:
        plt.figure(figsize=(12, 8))
        
        # StreamingLLM memory usage
        streamingllm_steps_memory = [stat['step'] for stat in streamingllm_memory_usage]
        streamingllm_allocated = [stat['allocated_gb'] for stat in streamingllm_memory_usage]
        streamingllm_reserved = [stat['reserved_gb'] for stat in streamingllm_memory_usage]
        
        # Full attention memory usage
        full_steps_memory = [stat['step'] for stat in full_memory_usage]
        full_allocated = [stat['allocated_gb'] for stat in full_memory_usage]
        full_reserved = [stat['reserved_gb'] for stat in full_memory_usage]
        
        # Plot allocated memory
        plt.plot(streamingllm_steps_memory, streamingllm_allocated, 'b-', label='StreamingLLM Allocated (GB)', linewidth=2)
        plt.plot(full_steps_memory, full_allocated, 'r-', label='Full Attention Allocated (GB)', linewidth=2)
        
        # Plot reserved memory
        plt.plot(streamingllm_steps_memory, streamingllm_reserved, 'b--', label='StreamingLLM Reserved (GB)', linewidth=2, alpha=0.7)
        plt.plot(full_steps_memory, full_reserved, 'r--', label='Full Attention Reserved (GB)', linewidth=2, alpha=0.7)
        
        plt.xlabel('Decoding Step')
        plt.ylabel('GPU Memory (GB)')
        plt.title(f'GPU Memory Usage Comparison: StreamingLLM vs Full Attention\n'
                  f'(StreamingLLM: start_size={streamingllm_results["start_size"]}, recent_size={streamingllm_results["recent_size"]})')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'memory_usage_comparison.png'), dpi=300, bbox_inches='tight')
        plt.close()
    
    # Plot 5: Perplexity Difference (StreamingLLM - Full Attention)
    min_steps = min(len(streamingllm_cumulative_ppls), len(full_cumulative_ppls))
    if min_steps > 0:
        plt.figure(figsize=(12, 8))
        
        streamingllm_ppl = streamingllm_cumulative_ppls[:min_steps]
        full_ppl = full_cumulative_ppls[:min_steps]
        ppl_diff = [s - f for s, f in zip(streamingllm_ppl, full_ppl)]
        
        plt.plot(range(1, min_steps + 1), ppl_diff, 'g-', linewidth=2)
        plt.axhline(y=0, color='k', linestyle='--', alpha=0.5)
        
        plt.xlabel('Decoding Step')
        plt.ylabel('Perplexity Difference (StreamingLLM - Full Attention)')
        plt.title(f'Perplexity Degradation due to StreamingLLM Cache Management\n'
                  f'(start_size={streamingllm_results["start_size"]}, recent_size={streamingllm_results["recent_size"]})')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'perplexity_difference.png'), dpi=300, bbox_inches='tight')
        plt.close()
    
    # Plot 6: Rolling Average Perplexity (smoothed)
    window_size = max(1, min(50, min(len(streamingllm_step_ppls), len(full_step_ppls)) // 10))
    if len(streamingllm_step_ppls) > window_size and len(full_step_ppls) > window_size:
        plt.figure(figsize=(12, 8))
        
        def rolling_average(data, window):
            return [sum(data[i:i+window])/window for i in range(len(data)-window+1)]
        
        streamingllm_smooth = rolling_average(streamingllm_step_ppls, window_size)
        full_smooth = rolling_average(full_step_ppls, window_size)
        
        plt.plot(range(window_size, len(streamingllm_step_ppls) + 1), streamingllm_smooth, 
                'b-', label=f'StreamingLLM Method - Rolling Avg (window={window_size})', linewidth=2)
        plt.plot(range(window_size, len(full_step_ppls) + 1), full_smooth, 
                'r-', label=f'Full Attention - Rolling Avg (window={window_size})', linewidth=2)
        
        plt.xlabel('Decoding Step')
        plt.ylabel(f'Rolling Average Perplexity (window={window_size})')
        plt.title(f'Smoothed Step-wise Perplexity Comparison: StreamingLLM vs Full Attention\n'
                  f'(StreamingLLM: start_size={streamingllm_results["start_size"]}, recent_size={streamingllm_results["recent_size"]})')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'rolling_perplexity_comparison.png'), dpi=300, bbox_inches='tight')
        plt.close()
    
    print(f"Perplexity comparison plots saved to {output_dir}")


def plot_streamingllm_results(results: Dict, output_dir: str):
    """Create visualization plots for StreamingLLM perplexity analysis (standalone)."""
    os.makedirs(output_dir, exist_ok=True)
    
    # Extract data
    step_ppls = results['step_perplexities']
    cumulative_ppls = results['cumulative_perplexities']
    cache_stats = results['cache_eviction_stats']
    memory_usage = results['memory_usage']
    
    # Create step indices
    steps = list(range(1, len(step_ppls) + 1))
    
    # Plot 1: Step-wise Perplexity
    plt.figure(figsize=(12, 8))
    plt.plot(steps, step_ppls, 'b-', alpha=0.7, label='StreamingLLM Method', linewidth=2)
    plt.xlabel('Decoding Step')
    plt.ylabel('Step Perplexity')
    plt.title(f'StreamingLLM Method: Step-wise Perplexity (start_size={results["start_size"]}, '
              f'recent_size={results["recent_size"]})')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.yscale('log')  # Log scale for better visualization
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'streamingllm_step_perplexity.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # Plot 2: Cumulative Perplexity
    plt.figure(figsize=(12, 8))
    plt.plot(steps, cumulative_ppls, 'r-', label='StreamingLLM Method', linewidth=2)
    plt.xlabel('Decoding Step')
    plt.ylabel('Cumulative Perplexity')
    plt.title(f'StreamingLLM Method: Cumulative Perplexity (start_size={results["start_size"]}, '
              f'recent_size={results["recent_size"]})')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'streamingllm_cumulative_perplexity.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # Plot 3: Cache Size Over Time
    if cache_stats:
        plt.figure(figsize=(12, 8))
        steps_cache = [stat['step'] for stat in cache_stats]
        cache_sizes = [stat['cache_size_after'] for stat in cache_stats]
        evictions = [stat['evicted'] for stat in cache_stats]
        
        # Plot cache size
        plt.plot(steps_cache, cache_sizes, 'g-', label='Cache Size', linewidth=2)
        
        # Mark eviction points
        eviction_steps = [step for step, evicted in zip(steps_cache, evictions) if evicted]
        eviction_sizes = [size for step, size, evicted in zip(steps_cache, cache_sizes, evictions) if evicted]
        if eviction_steps:
            plt.scatter(eviction_steps, eviction_sizes, color='red', s=50, 
                       label='Cache Eviction', zorder=5)
        
        # Add horizontal line for cache size limit
        if results.get('cache_size'):
            plt.axhline(y=results['cache_size'], color='orange', linestyle='--', 
                       label=f'Cache Limit ({results["cache_size"]})', alpha=0.7)
        
        plt.xlabel('Decoding Step')
        plt.ylabel('KV Cache Size')
        plt.title(f'StreamingLLM Method: KV Cache Size Over Time (start_size={results["start_size"]}, '
                  f'recent_size={results["recent_size"]})')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'streamingllm_cache_size.png'), dpi=300, bbox_inches='tight')
        plt.close()
    
    # Plot 4: Memory Usage Over Time
    if memory_usage:
        plt.figure(figsize=(12, 8))
        steps_memory = [stat['step'] for stat in memory_usage]
        allocated = [stat['allocated_gb'] for stat in memory_usage]
        reserved = [stat['reserved_gb'] for stat in memory_usage]
        
        plt.plot(steps_memory, allocated, 'b-', label='Allocated Memory (GB)', linewidth=2)
        plt.plot(steps_memory, reserved, 'r-', label='Reserved Memory (GB)', linewidth=2)
        
        plt.xlabel('Decoding Step')
        plt.ylabel('GPU Memory (GB)')
        plt.title(f'StreamingLLM Method: GPU Memory Usage Over Time (start_size={results["start_size"]}, '
                  f'recent_size={results["recent_size"]})')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'streamingllm_memory_usage.png'), dpi=300, bbox_inches='tight')
        plt.close()
    
    # Plot 5: Rolling Average Perplexity (smoothed)
    window_size = max(1, min(50, len(step_ppls) // 10))
    if len(step_ppls) > window_size:
        plt.figure(figsize=(12, 8))
        
        def rolling_average(data, window):
            return [sum(data[i:i+window])/window for i in range(len(data)-window+1)]
        
        smooth_ppls = rolling_average(step_ppls, window_size)
        plt.plot(range(window_size, len(step_ppls) + 1), smooth_ppls, 
                'b-', label=f'H2O Method - Rolling Avg (window={window_size})', linewidth=2)
        
        plt.xlabel('Decoding Step')
        plt.ylabel(f'Rolling Average Perplexity (window={window_size})')
        plt.title(f'StreamingLLM Method: Smoothed Step-wise Perplexity (start_size={results["start_size"]}, '
                  f'recent_size={results["recent_size"]})')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'streamingllm_rolling_perplexity.png'), dpi=300, bbox_inches='tight')
        plt.close()
    
    print(f"StreamingLLM perplexity plots saved to {output_dir}")


def main():
    parser = argparse.ArgumentParser(description='StreamingLLM method perplexity analysis with detailed plots')
    parser.add_argument('--model_name_or_path', type=str, default='meta-llama/Llama-2-7b-hf', 
                       help='Model name or path')
    parser.add_argument('--data_path', default="emozilla/pg19-test", help='Dataset path or name')
    parser.add_argument('--output_dir', default='output/streamingllm_ppl_results', help='Output directory for results')
    parser.add_argument('--max_decode_steps', type=int, default=2048, help='Maximum number of decoding steps')
    parser.add_argument('--prefill_ratio', type=float, default=0.1, help='Ratio of sequence for prefill')
    parser.add_argument('--start_size', type=int, default=4, help='StreamingLLM start size (tokens to keep from beginning)')
    parser.add_argument('--recent_size', type=int, default=256, help='StreamingLLM recent size (tokens to keep from end)')
    parser.add_argument('--use_device_map', action='store_true', 
                       help='Use dcevice_map="auto" for large models')
    parser.add_argument('--num_samples', type=int, default=100, help='Number of text samples to evaluate')
    parser.add_argument('--max_input_length', type=int, default=2048, help='Maximum input sequence length')

    args = parser.parse_args()
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Save command line arguments to JSON file for reproducibility
    args_dict = vars(args)
    args_file_path = os.path.join(args.output_dir, 'command_line_args.json')
    with open(args_file_path, 'w') as f:
        json.dump(args_dict, f, indent=2, default=str)
    print(f"Command line arguments saved to: {args_file_path}")
    
    # Initialize analyzer
    print("Initializing StreamingLLM perplexity analyzer...")
    
    # Set device consistently
    if torch.cuda.is_available():
        device = "cuda"
        print(f"Using device: {device}")
        print("Initial GPU memory status:")
        if torch.cuda.device_count() > 1:
            print(f"Multiple GPUs detected ({torch.cuda.device_count()})")
    else:
        device = "cpu"
        print(f"Using device: {device}")
    
    analyzer = StreamingLLMPerplexityAnalyzer(
        args.model_name_or_path,
        start_size=args.start_size,
        recent_size=args.recent_size,
        device=device,
        use_device_map=args.use_device_map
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
    all_streamingllm_results = []
    all_full_attention_results = []
    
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
            # Evaluate with StreamingLLM method
            print(f"\nEvaluating with StreamingLLM method (start_size={args.start_size}, recent_size={args.recent_size})...")
            streamingllm_results = analyzer.evaluate_perplexity(
                truncated_text, 
                args.max_decode_steps, 
                args.prefill_ratio
            )
            all_streamingllm_results.append(streamingllm_results)
            
            # Memory cleanup
            torch.cuda.empty_cache()
            
            # Evaluate with full attention for comparison
            print(f"\nEvaluating with full attention (no cache management)...")
            full_attention_results = analyzer.evaluate_perplexity_full_attention(
                truncated_text, 
                args.max_decode_steps, 
                args.prefill_ratio
            )
            all_full_attention_results.append(full_attention_results)
            
            # Create comparison plots for this sample
            sample_output_dir = os.path.join(args.output_dir, f'sample_{i+1}')
            plot_perplexity_comparison(streamingllm_results, full_attention_results, sample_output_dir)
            
            # Also create individual StreamingLLM plots
            plot_streamingllm_results(streamingllm_results, os.path.join(sample_output_dir, 'streamingllm_only'))
            
            # Save individual results
            results_data = {
                'sample_id': i+1,
                'text_preview': truncated_text[:500],
                'streamingllm_results': streamingllm_results,
                'full_attention_results': full_attention_results,
                'parameters': {
                    'model_name': args.model_name_or_path,
                    'start_size': args.start_size,
                    'recent_size': args.recent_size,
                    'max_decode_steps': args.max_decode_steps,
                    'prefill_ratio': args.prefill_ratio,
                    'use_device_map': args.use_device_map
                }
            }
            
            with open(os.path.join(sample_output_dir, 'results.json'), 'w') as f:
                json.dump(results_data, f, indent=2, default=str)
            
            # Print summary
            print(f"\nSample {i+1} Results:")
            print(f"  StreamingLLM perplexity: {streamingllm_results.get('final_perplexity', 'N/A'):.3f}")
            print(f"  Full attention perplexity: {full_attention_results.get('final_perplexity', 'N/A'):.3f}")
            if 'final_perplexity' in streamingllm_results and 'final_perplexity' in full_attention_results:
                diff = streamingllm_results['final_perplexity'] - full_attention_results['final_perplexity']
                print(f"  Difference: {diff:.3f}")
                print(f"  Relative increase: {(diff/full_attention_results['final_perplexity']*100):.2f}%")
            print(f"  StreamingLLM cache size: {streamingllm_results['cache_size']}")
            print(f"  StreamingLLM cache evictions: {sum(1 for stat in streamingllm_results['cache_eviction_stats'] if stat['evicted'])}")
            
            # Memory cleanup
            torch.cuda.empty_cache()
            
        except Exception as e:
            print(f"Error processing sample {i+1}: {e}")
            import traceback
            traceback.print_exc()
            
            # Force cleanup on error
            torch.cuda.empty_cache()
            continue
    
    # Create aggregated analysis
    if all_streamingllm_results and all_full_attention_results:
        print(f"\n{'='*60}")
        print("Creating aggregated analysis...")
        
        try:
            # Aggregate results across samples
            aggregated_streamingllm = aggregate_streamingllm_results(all_streamingllm_results)
            aggregated_full_attention = aggregate_streamingllm_results(all_full_attention_results)
            
            # Create aggregated comparison plots
            aggregated_dir = os.path.join(args.output_dir, 'aggregated')
            plot_perplexity_comparison(aggregated_streamingllm, aggregated_full_attention, aggregated_dir)
            
            # Also create individual aggregated plots
            plot_streamingllm_results(aggregated_streamingllm, os.path.join(aggregated_dir, 'streamingllm_only'))
            
            # Save aggregated results
            aggregated_data = {
                'num_samples': len(all_streamingllm_results),
                'aggregated_streamingllm': aggregated_streamingllm,
                'aggregated_full_attention': aggregated_full_attention,
                'individual_results': {
                    'streamingllm': all_streamingllm_results,
                    'full_attention': all_full_attention_results
                },
                'parameters': {
                    'model_name': args.model_name_or_path,
                    'start_size': args.start_size,
                    'recent_size': args.recent_size,
                    'max_decode_steps': args.max_decode_steps,
                    'prefill_ratio': args.prefill_ratio,
                    'use_device_map': args.use_device_map
                }
            }
            
            with open(os.path.join(args.output_dir, 'aggregated_results.json'), 'w') as f:
                json.dump(aggregated_data, f, indent=2, default=str)
            
            # Print final summary
            print("\nFinal Aggregated Results:")
            print(f"  Average StreamingLLM perplexity: {aggregated_streamingllm.get('final_perplexity', 'N/A'):.3f}")
            print(f"  Average full attention perplexity: {aggregated_full_attention.get('final_perplexity', 'N/A'):.3f}")
            if 'final_perplexity' in aggregated_streamingllm and 'final_perplexity' in aggregated_full_attention:
                diff = aggregated_streamingllm['final_perplexity'] - aggregated_full_attention['final_perplexity']
                print(f"  Average difference: {diff:.3f}")
                print(f"  Average relative increase: {(diff/aggregated_full_attention['final_perplexity']*100):.2f}%")
            print(f"  Total StreamingLLM cache evictions: {sum(1 for stat in aggregated_streamingllm['cache_eviction_stats'] if stat['evicted'])}")
            
        except Exception as e:
            print(f"Error creating aggregated analysis: {e}")
            import traceback
            traceback.print_exc()
    
    # Create summary log
    with open(os.path.join(args.output_dir, 'log.txt'), 'w') as f:
        f.write("StreamingLLM Method vs Full Attention Perplexity Analysis Summary\n")
        f.write("="*60 + "\n\n")
        f.write(f"Model: {args.model_name_or_path}\n")
        f.write(f"Start size: {args.start_size}\n")
        f.write(f"Recent size: {args.recent_size}\n")
        f.write(f"Cache size: {args.start_size + args.recent_size}\n")
        f.write(f"Max decode steps: {args.max_decode_steps}\n")
        f.write(f"Prefill_ratio: {args.prefill_ratio}\n")
        f.write(f"Samples processed: {len(all_streamingllm_results)}\n\n")
        
        for i, (streamingllm_results, full_results) in enumerate(zip(all_streamingllm_results, all_full_attention_results)):
            f.write(f"Sample {i+1}:\n")
            f.write(f"  StreamingLLM PPL: {streamingllm_results.get('final_perplexity', 'N/A')}\n")
            f.write(f"  Full Attention PPL: {full_results.get('final_perplexity', 'N/A')}\n")
            if 'final_perplexity' in streamingllm_results and 'final_perplexity' in full_results:
                diff = streamingllm_results['final_perplexity'] - full_results['final_perplexity']
                f.write(f"  Difference: {diff:.3f}\n")
                f.write(f"  Relative increase: {(diff/full_results['final_perplexity']*100):.2f}%\n")
            f.write(f"  StreamingLLM Cache evictions: {sum(1 for stat in streamingllm_results['cache_eviction_stats'] if stat['evicted'])}\n")
            f.write("\n")
    
    print(f"\nStreamingLLM vs Full Attention perplexity analysis complete! Results saved to {args.output_dir}")
    print(f"Processed {len(all_streamingllm_results)} samples successfully")


def aggregate_streamingllm_results(results_list: List[Dict]) -> Dict:
    """Aggregate perplexity results across multiple samples (works for both StreamingLLM and full attention)."""
    if not results_list:
        return {}
    
    # Find the minimum number of steps across all samples
    min_steps = min(len(result['cumulative_perplexities']) for result in results_list)
    
    if min_steps == 0:
        return {}
    
    # Initialize aggregated results
    aggregated = {
        'use_streamingllm': results_list[0].get('use_streamingllm', True),  # Default to True for backward compatibility
        'start_size': results_list[0].get('start_size'),
        'recent_size': results_list[0].get('recent_size'),
        'cache_size': results_list[0].get('cache_size'),
        'decode_steps': min_steps,
        'step_perplexities': [],
        'step_nlls': [],
        'cumulative_perplexities': [],
        'num_samples': len(results_list),
        'cache_eviction_stats': [],
        'memory_usage': []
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
    
    # Compute final perplexity - use the same method as eval_long_ppl.py
    if aggregated['step_nlls']:
        # Convert to tensors, stack, compute mean, then exponentiate (same as original)
        nll_tensors = [torch.tensor(nll) for nll in aggregated['step_nlls']]
        aggregated['final_perplexity'] = torch.exp(torch.stack(nll_tensors).mean()).item()
    
    # Aggregate cache eviction stats (simplified - just count total evictions)
    total_evictions = 0
    for result in results_list:
        total_evictions += sum(1 for stat in result['cache_eviction_stats'] if stat['evicted'])
    
    aggregated['total_cache_evictions'] = total_evictions
    
    return aggregated


if __name__ == "__main__":
    main()
