import torch
import numpy as np
from transformers import AutoModelForCausalLM, AutoTokenizer, OPTForCausalLM
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, Dict, Any
import json
from datasets import load_dataset
from tqdm import tqdm
import os

SEQ_LENGTH = 512 
dataset_id = "wikitext"

TOTAL_KEEP_INDICES = 0
TOTAL_INDICES = 0

class CustomOPTAttention(nn.Module):
    """
    Custom OPT Attention module that uses small model attention to filter large model attention computation.
    Uses the original attention's forward method with a modified attention mask.
    """
    def __init__(self, original_attn, layer_idx=None, layer_mapping=None, threshold=0.9):
        super().__init__()
        
        # Store the original attention module
        self.original_attn = original_attn
        self.layer_idx = layer_idx
        
        # Store layer mapping and threshold
        self.layer_mapping = layer_mapping
        self.threshold = threshold
        self.small_model_attention = None
        
    def set_small_model_attention(self, small_attn):
        """Set the small model attention for filtering."""
        self.small_model_attention = small_attn
        
    def forward(
        self,
        hidden_states: torch.Tensor,
        past_key_value: Optional[Tuple[torch.Tensor]] = None,
        attention_mask: Optional[torch.Tensor] = None,
        layer_head_mask: Optional[torch.Tensor] = None,
        output_attentions: bool = False,
        position_ids: Optional[torch.Tensor] = None,
        cache_position: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        """
        Forward pass that modifies the attention mask based on small model attention,
        then delegates to the original attention's forward method.
        """
        # If we don't have small model attention, just use the original attention
        if self.small_model_attention is None or self.layer_mapping is None:
            return self.original_attn(
                hidden_states=hidden_states,
                past_key_value=past_key_value,
                attention_mask=attention_mask,
                layer_head_mask=layer_head_mask,
                output_attentions=output_attentions,
                position_ids=position_ids,
                cache_position=cache_position
            )
        
        bsz, tgt_len, _ = hidden_states.size()
        
        # Apply filtering in both autoregressive and non-autoregressive cases
        # Determine total sequence length and prepare custom attention mask
        if past_key_value is not None:
            try:
            # Autoregressive case - we have past keys and values
                total_seq_len = past_key_value[0].shape[-2] + tgt_len
            except Exception as e:
                total_seq_len = tgt_len
                # print(f"Error determining total sequence length: {e}")
                # print(f"Using fallback total sequence length: {total_seq_len}")
        else:
            # Non-autoregressive case - processing full sequence
            total_seq_len = tgt_len
        
        # Create custom attention masks for each token
        filter_mask = torch.zeros(
            (bsz, 1, tgt_len, total_seq_len), 
            dtype=hidden_states.dtype, 
            device=hidden_states.device
        )
        
        # In non-autoregressive case, apply filtering for each token
        for token_idx in range(tgt_len):
            # Skip the first token as it has no previous tokens to attend to
            if token_idx == 0 and past_key_value is None:
                continue
                
            # Process each relevant small model layer
            custom_attn_mask = None
            
            for small_layer_idx in self.layer_mapping:
                if small_layer_idx < len(self.small_model_attention):
                    # Get attention weights for current token
                    if past_key_value is not None and token_idx == tgt_len - 1:
                        # For the last token in autoregressive generation
                        small_attn = self.small_model_attention[small_layer_idx][-1, :total_seq_len]
                    else:
                        # For tokens in non-autoregressive processing
                        small_attn = self.small_model_attention[small_layer_idx][token_idx, :token_idx]
                        
                        # Skip if no previous tokens to filter
                        if small_attn.shape[0] == 0:
                            continue
                    
                    # Sort values in descending order
                    sorted_indices = torch.argsort(small_attn, descending=True)
                    sorted_attn = small_attn[sorted_indices]
                    
                    # Calculate cumulative probability
                    cumulative_prob = torch.cumsum(sorted_attn, dim=0) / torch.sum(sorted_attn)
                    
                    # Find indices to keep (within threshold)
                    threshold_mask = cumulative_prob <= self.threshold
                    indices_to_keep = sorted_indices[threshold_mask]
                    
                    # Create or update the filter mask
                    if custom_attn_mask is None:
                        custom_attn_mask = torch.zeros_like(small_attn, dtype=torch.bool)
                    
                    # Set indices to keep to True
                    custom_attn_mask[indices_to_keep] = True
            global TOTAL_KEEP_INDICES
            global TOTAL_INDICES
            # Apply the custom mask if we created one
            if custom_attn_mask is not None:
                max_idx = custom_attn_mask.shape[0]
                
                # Apply filter to current token's attention
                for i in range(max_idx):
                    if not custom_attn_mask[i]:
                        if past_key_value is not None:
                            # For autoregressive case
                            filter_mask[:, :, token_idx, i] = -10000.0
                        else:
                            # For non-autoregressive case
                            offset = 0 if token_idx == 0 else token_idx - max_idx
                            filter_mask[:, :, token_idx, offset + i] = -10000.0
                    else :
                        TOTAL_KEEP_INDICES += 1
                    TOTAL_INDICES += 1
                        
        
        # Combine with original attention mask if provided
        if attention_mask is not None:
            # Make sure the mask shapes match
            attn_mask_to_use = attention_mask
            if filter_mask.shape[-1] != attention_mask.shape[-1]:
                # If shapes don't match, it's likely due to past key values
                attn_mask_to_use = attention_mask[:, :, :, :filter_mask.shape[-1]]
            
            # Combine masks: both must allow attention (take the sum)
            combined_mask = attn_mask_to_use + filter_mask
        else:
            # Use only our filter mask
            combined_mask = filter_mask
        
        # Call original attention with modified mask
        return self.original_attn(
            hidden_states=hidden_states,
            past_key_value=past_key_value,
            attention_mask=combined_mask,
            layer_head_mask=layer_head_mask,
            output_attentions=output_attentions,
            position_ids=position_ids,
            cache_position=cache_position
        )


class SpecAttn:
    """
    Class to perform specialized attention where a small model is used to guide the attention of a large model.
    """
    def __init__(self, small_model_id, large_model_id, threshold=0.9):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32
        
        # Load the small model
        print(f"Loading small model: {small_model_id}...")
        self.small_model = AutoModelForCausalLM.from_pretrained(
            small_model_id,
            torch_dtype=self.dtype,
            device_map="auto",
            output_attentions=True
        )
        self.small_tokenizer = AutoTokenizer.from_pretrained(small_model_id)
        
        # Load the large model
        print(f"Loading large model: {large_model_id}...")
        self.large_model = AutoModelForCausalLM.from_pretrained(
            large_model_id,
            torch_dtype=self.dtype,
            device_map="auto",
            output_attentions=True
        )
        self.large_tokenizer = AutoTokenizer.from_pretrained(large_model_id)
        
        # Parameters
        self.threshold = threshold  # Nucleus sampling threshold
        self.small_model_attention = None  # Will store small model attention
        
        # Get layer mappings (best mapping from the original script)
        # This should be loaded from the output file of the original script
        # For now, we'll use a placeholder mapping (1-to-1 mapping)
        small_layers = len(self.small_model.model.decoder.layers)
        large_layers = len(self.large_model.model.decoder.layers)
        
        # Initialize a default mapping - This should be replaced with the actual best mapping
        self.best_mapping = {}
        
        # Replace the attention modules in the large model with custom ones
        self._replace_attention_modules()
        
    def _replace_attention_modules(self):
        """Replace attention modules in the large model with custom ones."""
        for i, layer in enumerate(self.large_model.model.decoder.layers):
            # Find which small model layer(s) map to this large model layer
            relevant_small_layers = []
            for small_layer, large_layers in self.best_mapping.items():
                if i in large_layers:
                    relevant_small_layers.append(small_layer)
            
            # Replace the attention module with our custom one
            layer.self_attn = CustomOPTAttention(
                original_attn=layer.self_attn,
                layer_idx=i,  # Pass the layer index for caching
                layer_mapping=relevant_small_layers,
                threshold=self.threshold
            )
    
    def load_best_mapping(self, mapping_file):
        """
        Load the best mapping from a file.
        Format expected: "Small Layer X: Mapped to Large Layers [Y, Z, ...]"
        """
        self.best_mapping = {}
        try:
            with open(mapping_file, "r") as f:
                mapping_data = json.load(f)

            # Convert the loaded JSON data into the expected format
            for small_layer, large_layers in mapping_data.items():
                self.best_mapping[int(small_layer)] = [int(layer) for layer in large_layers]
            
            # Update attention modules with the new mapping
            self._replace_attention_modules()
            
            print(f"Loaded best mapping: {self.best_mapping}")
            return True
        except Exception as e:
            print(f"Error loading mapping file: {e}")
            return False
    
    def _process_small_model_attention(self, small_model_outputs, seq_length):
        """Process attention outputs from the small model."""
        # Extract attention matrices from outputs
        attention_matrices = small_model_outputs.attentions
        
        # Create attention map averaged across all heads for each layer
        avg_attention_per_layer = []
        for layer_attention in attention_matrices:
            # Average across attention heads and move to CPU for easier manipulation
            avg_attention = layer_attention.mean(dim=1).squeeze().to(torch.float32).cpu()
            avg_attention_per_layer.append(avg_attention)
        
        return avg_attention_per_layer
    
    def _set_small_model_attention(self, small_attn):
        """Set the small model attention for all custom attention modules."""
        for layer in self.large_model.model.decoder.layers:
            if isinstance(layer.self_attn, CustomOPTAttention):
                layer.self_attn.set_small_model_attention(small_attn)
    
    def get_logits(self, input_text):
        """
        Get next token logits using the specialized attention mechanism and
        compare with the standard large model logits.
        
        Returns a tuple (spec_logits, standard_logits)
        """
        # Tokenize the input
        small_inputs = self.small_tokenizer(input_text, return_tensors="pt").to(self.device)
        large_inputs = self.large_tokenizer(input_text, return_tensors="pt").to(self.device)
        
        # Get small model attention
        with torch.no_grad():
            small_outputs = self.small_model(**small_inputs, output_attentions=True)
            small_attn = self._process_small_model_attention(small_outputs, len(small_inputs.input_ids[0]))
        # Reset the large model's attention modules to use the small model attention
        self._set_small_model_attention(small_attn)
        
        # Get specialized (filtered) logits
        with torch.no_grad():
            spec_outputs = self.large_model(**large_inputs)
            spec_logits = spec_outputs.logits[:, -1, :]  # logits for the next token
        
        # Clear small model attention for the standard run
        self._set_small_model_attention(None)
        
        # Get standard logits from the large model for comparison
        with torch.no_grad():
            standard_outputs = self.large_model(**large_inputs)
            standard_logits = standard_outputs.logits[:, -1, :]
        
        return spec_logits, standard_logits
    
    def generate_tokens(self, input_text, max_length=50, use_specialized=True):
        """
        Generate tokens using either specialized attention or standard large model.
        
        Args:
            input_text: The input text prompt
            max_length: Maximum number of tokens to generate
            use_specialized: Whether to use the specialized attention mechanism
            
        Returns:
            Generated text
        """
        # Tokenize the input
        large_inputs = self.large_tokenizer(input_text, return_tensors="pt").to(self.device)
        input_ids = large_inputs.input_ids
        
        # For generation, don't use caching initially to avoid the error
        # We'll start without using the specialized attention for the first token
        with torch.no_grad():
            # Generate the first token with standard attention
            outputs = self.large_model(input_ids=input_ids)
            next_token_logits = outputs.logits[:, -1, :]
            next_token = torch.argmax(next_token_logits, dim=-1).unsqueeze(-1)
            input_ids = torch.cat([input_ids, next_token], dim=-1)
        
        # Now we have one token, start the generation loop with specialized attention if requested
        for _ in range(max_length - 1):
            # If using specialized attention, get small model attention and set it
            if use_specialized:
                # Get small model attention for the current sequence
                with torch.no_grad():
                    # We need to tokenize the full sequence for the small model each time
                    current_text = self.large_tokenizer.decode(input_ids[0], skip_special_tokens=True)
                    small_inputs = self.small_tokenizer(current_text, return_tensors="pt").to(self.device)
                    small_outputs = self.small_model(**small_inputs, output_attentions=True)
                    small_attn = self._process_small_model_attention(small_outputs, len(small_inputs.input_ids[0]))
                
                # Set small model attention for the large model
                self._set_small_model_attention(small_attn)
            
            # Generate next token
            with torch.no_grad():
                outputs = self.large_model(input_ids=input_ids)
                next_token_logits = outputs.logits[:, -1, :]
                next_token = torch.argmax(next_token_logits, dim=-1).unsqueeze(-1)
                input_ids = torch.cat([input_ids, next_token], dim=-1)
            
            # Check if we've hit the EOS token
            if next_token.item() == self.large_tokenizer.eos_token_id:
                break
        
        # Decode the generated sequence
        generated_text = self.large_tokenizer.decode(input_ids[0], skip_special_tokens=True)
        return generated_text


def load_text_dataset(num_samples=1):
    # Option 1: Use HuggingFace dataset
    try:
        dataset = load_dataset(dataset_id, "wikitext-103-raw-v1", split="train")
        # Extract just the text portion and take a small sample
        texts = dataset.filter(lambda x: len(x["text"].split()) > SEQ_LENGTH)["text"][:num_samples]
    except Exception as e:
        # Option 2: Fallback to hardcoded examples if dataset loading fails
        texts = [
            "The new healthcare policy aims to provide coverage for all citizens by next year.",
            "Scientists discovered a new species of deep-sea creatures near the Mariana Trench.",
            "The stock market reached record highs following the Federal Reserve announcement.",
            "Plants create energy through a process known as photosynthesis using sunlight.",
            "The locally owned restaurant celebrated its tenth anniversary with special menu."
        ][:num_samples]
    
    return texts


if __name__ == "__main__":
    # Model initialization
    small_model_id = "facebook/opt-350m"
    large_model_id = "facebook/opt-6.7b"
    mapping_file = f"/zfsauton2/home/hshah2/mini_projects/attention_analysis/specAttn/LongSpec/longspec/attention_efficient_mapping_wikitext_opt-350m_opt-6.7b/monotonic_best_mapping.json"
    # small_model_id = "JackFram/llama-160m"
    # large_model_id = "meta-llama/Llama-2-7b-hf"
    # mapping_file = f"/zfsauton2/home/hshah2/mini_projects/attention_analysis/specAttn/LongSpec/longspec/attention_efficient_mapping_wikitext_llama-160m_Llama-2-7b-hf/monotonic_best_mapping.json"
    spec_attn = SpecAttn(small_model_id, large_model_id, threshold=0.9)
    SAVE_DIR = f"accuracy_analysis_{dataset_id}_{small_model_id.split('/')[-1]}_{large_model_id.split('/')[-1]}"
    os.makedirs(SAVE_DIR, exist_ok=True)    
    # Load best mapping from a file
    spec_attn.load_best_mapping(mapping_file)
    
    # Create output file
    output_file = "attention_comparison_results.txt"
    with open(os.path.join(SAVE_DIR, output_file), "w") as f:
        f.write("SPECIALIZED ATTENTION COMPARISON RESULTS\n")
        f.write("======================================\n\n")
        
        # Load the dataset
        texts = load_text_dataset(num_samples=100)
        
        # Initialize counters for accuracy calculation
        total_tokens = 0
        spec_correct = 0
        standard_correct = 0
        spec_standard_comparison = 0
        
        # Process each text in the dataset
        for text in tqdm(texts):
            # For each text, evaluate the last token prediction
            words = text.split()
            if len(words) <= 1:
                continue
                
            input_text = " ".join(words[:SEQ_LENGTH])
            target_word = words[SEQ_LENGTH]
            
            # Get logits for the input text
            spec_logits, standard_logits = spec_attn.get_logits(input_text)
            
            # Get top-1 token from specialized attention
            spec_top_value, spec_top_index = torch.topk(spec_logits, 1)
            spec_top_token = spec_attn.large_tokenizer.decode([spec_top_index[0].item()])
            
            # Get top-1 token from standard attention
            standard_top_value, standard_top_index = torch.topk(standard_logits, 1)
            standard_top_token = spec_attn.large_tokenizer.decode([standard_top_index[0].item()])
            
            # Check if predictions match target word (or start with target word)
            if target_word.startswith(spec_top_token.strip()):
                spec_correct += 1
                
            if target_word.startswith(standard_top_token.strip()):
                standard_correct += 1
                
            spec_top_id = spec_top_index[0].item()
            # Get top-5 tokens from standard attention
            standard_top_values, standard_top_indices = torch.topk(standard_logits, 5)
            standard_top_tokens = [spec_attn.large_tokenizer.decode([idx.item()]) for idx in standard_top_indices[0]]
            standard_top_ids = [idx.item() for idx in standard_top_indices[0]]
    
            # Check if specialized top token is in standard top-5
            if spec_top_id in standard_top_ids:
                spec_standard_comparison += 1
                
            total_tokens += 1
            
            # Write example details to file
            f.write(f"Example {total_tokens}:\n")
            f.write(f"Input: {input_text}\n")
            f.write(f"Target word: {target_word}\n")
            f.write(f"Specialized prediction: '{spec_top_token}' (score: {spec_top_value[0].item():.4f})\n")
            f.write(f"Standard prediction: '{standard_top_token}' (score: {standard_top_value[0].item():.4f})\n")
            f.write("-" * 50 + "\n")
        
        # Calculate and write accuracy results
        spec_accuracy = spec_correct / total_tokens if total_tokens > 0 else 0
        standard_accuracy = standard_correct / total_tokens if total_tokens > 0 else 0
        
        f.write("\nACCURACY RESULTS:\n")
        f.write(f"Total samples: {total_tokens}\n")
        f.write(f"Specialized Attention Accuracy: {spec_accuracy:.4f} ({spec_correct}/{total_tokens})\n")
        f.write(f"Standard Attention Accuracy: {standard_accuracy:.4f} ({standard_correct}/{total_tokens})\n")
        f.write(f"Specialized-Standard Accuracy Comparison: {spec_standard_comparison}/{total_tokens}\n")
        f.write(f"Computee USED {TOTAL_KEEP_INDICES} out of {TOTAL_INDICES} indices\n")
        f.write(f"Ratio of indices used: {TOTAL_KEEP_INDICES / TOTAL_INDICES:.4f}\n")
        
        # Write improvement metrics
        if spec_accuracy > standard_accuracy:
            improvement = ((spec_accuracy - standard_accuracy) / standard_accuracy) * 100
            f.write(f"Specialized attention improved accuracy by {improvement:.2f}%\n")
        elif standard_accuracy > spec_accuracy:
            reduction = ((standard_accuracy - spec_accuracy) / standard_accuracy) * 100
            f.write(f"Specialized attention reduced accuracy by {reduction:.2f}%\n")
        else:
            f.write("Both methods have equal accuracy\n")
    
    # Print a confirmation message to console
    print(f"Results written to {output_file}")


# if __name__ == "__main__":
#     # Example usage
#     small_model_id = "facebook/opt-350m"
#     large_model_id = "facebook/opt-6.7b"

#     spec_attn = SpecAttn(small_model_id, large_model_id, threshold=0.9)
    
#     # Load best mapping from a file
#     mapping_file = f"attention_jaccard_wikitext_opt-350m_opt-6.7b/monotonic_best_mapping.json"
#     # This file should contain the best mapping from the original script
#     spec_attn.load_best_mapping(mapping_file)
    
#     # Example: Get logits for a sample text
#     sample_text = "The quick brown fox jumps over the lazy dog."
#     spec_logits, standard_logits = spec_attn.get_logits(sample_text)
    
#     # Compare top predicted tokens
#     top_k = 5
    
#     # Get top-k tokens from specialized attention
#     spec_top_values, spec_top_indices = torch.topk(spec_logits, top_k)
#     spec_top_tokens = [spec_attn.large_tokenizer.decode([idx.item()]) for idx in spec_top_indices[0]]
    
#     # Get top-k tokens from standard attention
#     standard_top_values, standard_top_indices = torch.topk(standard_logits, top_k)
#     standard_top_tokens = [spec_attn.large_tokenizer.decode([idx.item()]) for idx in standard_top_indices[0]]
    
#     print(f"Input: {sample_text}")
#     print("\nTop-k next tokens (Specialized Attention):")
#     for i, (token, score) in enumerate(zip(spec_top_tokens, spec_top_values[0])):
#         print(f"{i+1}. '{token}' (score: {score.item():.4f})")
    
#     print("\nTop-k next tokens (Standard Attention):")
#     for i, (token, score) in enumerate(zip(standard_top_tokens, standard_top_values[0])):
#         print(f"{i+1}. '{token}' (score: {score.item():.4f})")
    
#     # # Example: Generate text with specialized attention
#     # print("\nGenerating text with specialized attention:")
#     # spec_generated = spec_attn.generate_tokens(
#     #     "Once upon a time", 
#     #     max_length=20, 
#     #     use_specialized=True
#     # )
#     # print(spec_generated)
    
#     # Example: Generate text with standard attention
#     print("\nGenerating text with standard attention:")
#     standard_generated = spec_attn.generate_tokens(
#         "Once upon a time ",
#         max_length=20, 
#         use_specialized=False
#     )
#     print(standard_generated)
    