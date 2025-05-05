import torch
import numpy as np
import matplotlib.pyplot as plt
from transformers import AutoModelForCausalLM, AutoTokenizer
import pandas as pd
import seaborn as sns
from datasets import load_dataset
import os
from collections import defaultdict

# Model IDs
# small_model_id = "JackFram/llama-160m"
# large_model_id = "meta-llama/Llama-2-7b-hf"
small_model_id = "facebook/opt-350m"
large_model_id = "facebook/opt-6.7b"
dataset_id = "wikitext"
SAVE_DIR = f"nucleus_jaccard_analysis_{dataset_id}_{small_model_id.split('/')[-1]}_{large_model_id.split('/')[-1]}"

# List of top-p values to analyze
P_VALUES = [0.9, 0.95, 0.99]

# Create output directory for visualizations
os.makedirs(f"{SAVE_DIR}", exist_ok=True)

# Check for CUDA availability
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

SEQ_LENGTH = 512 

# Load a small text dataset
def load_text_dataset(num_samples=5):
    # Load dataset from HuggingFace
    dataset = load_dataset(dataset_id, "wikitext-103-raw-v1", split="train")
    # Extract just the text portion and take a small sample, ensuring sufficient token length
    texts = dataset.filter(lambda x: len(x["text"].split()) > SEQ_LENGTH)["text"][:num_samples]
    return texts

# Function to load model and tokenizer with single inference step capability
def load_model_and_tokenizer(model_id):
    print(f"Loading {model_id}...")
    
    if "llama" in model_id.lower():
        # For Llama models
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        # Disable default system prompt
        if hasattr(tokenizer, 'use_default_system_prompt'):
            tokenizer.use_default_system_prompt = False
    else:
        # For other models
        tokenizer = AutoTokenizer.from_pretrained(model_id)
    
    # Load model with output attention
    dtype = torch.float16 if device == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=dtype,
        device_map="auto",
        output_attentions=True  # Important for capturing attention
    )
    
    return model, tokenizer

# Function to get attention from a single forward pass
def get_model_attention(model, tokenizer, text):
    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    
    # Only do a single forward pass, not a full generation
    with torch.no_grad():
        outputs = model(**inputs, output_attentions=True)
    
    # Extract attention matrices
    # outputs.attentions is a tuple of attention tensors for each layer
    # Each tensor has shape (batch_size, num_heads, seq_length, seq_length)
    attention_matrices = outputs.attentions
    
    # Create attention map averaged across all heads for each layer
    avg_attention_per_layer = []
    for layer_attention in attention_matrices:
        # Average across attention heads
        avg_attention = layer_attention.mean(dim=1).squeeze().cpu().numpy()
        avg_attention_per_layer.append(avg_attention)
    
    # Get input token representations for visualization
    tokens = tokenizer.convert_ids_to_tokens(inputs.input_ids[0])
    
    return avg_attention_per_layer, tokens, inputs.input_ids[0].cpu().numpy()

# Function to identify tokens in the top-p nucleus
def get_nucleus_tokens(attention_matrix, token_ids, tokens, p_value):
    """
    Identify tokens that fall within the top-p nucleus for a given attention matrix.
    
    Args:
        attention_matrix: Attention matrix for a layer
        token_ids: Tokenizer IDs for input tokens
        tokens: String representation of input tokens
        p_value: The p-value for nucleus sampling
        
    Returns:
        Dictionary with:
            - 'indices': List of token indices in the nucleus
            - 'tokens': List of token strings in the nucleus
            - 'token_ids': List of token IDs in the nucleus
            - 'fraction': Fraction of tokens in the nucleus
    """
    # Get the last token's attention to all previous tokens
    last_token_attn = attention_matrix[-1, :].copy()
    
    # Sort attention values in descending order
    sorted_indices = np.argsort(-last_token_attn)
    sorted_attn = last_token_attn[sorted_indices]
    
    # Calculate cumulative sum and normalize
    cumulative_prob = np.cumsum(sorted_attn) / np.sum(sorted_attn)
    
    # Find index where cumulative probability exceeds p
    cutoff_idx = np.searchsorted(cumulative_prob, p_value)
    
    # Get indices of tokens in the nucleus
    nucleus_indices = sorted_indices[:cutoff_idx + 1]
    
    # Get token strings and IDs that fall within the nucleus
    nucleus_tokens = [tokens[i] for i in nucleus_indices]
    nucleus_token_ids = [token_ids[i] for i in nucleus_indices]
    
    return {
        'indices': nucleus_indices,
        'tokens': nucleus_tokens,
        'token_ids': nucleus_token_ids,
        'fraction': (cutoff_idx + 1) / len(tokens)
    }

# Function to calculate Jaccard similarity between token sets
def calculate_jaccard_similarity(set1, set2):
    """
    Calculate Jaccard similarity between two sets.
    
    Args:
        set1: First set of tokens
        set2: Second set of tokens
        
    Returns:
        Jaccard similarity score
    """
    intersection = len(set1.intersection(set2))
    union = len(set1.union(set2))
    
    if union == 0:
        return 0.0
    
    return intersection / union

# Function to visualize Jaccard similarity as a heatmap
def visualize_jaccard_heatmap(jaccard_matrix, p_value, save_path=None):
    """
    Visualize Jaccard similarity between layers as a heatmap.
    
    Args:
        jaccard_matrix: 2D array of Jaccard similarities
        p_value: The p-value used for nucleus sampling
        save_path: Path to save the visualization
    """
    plt.figure(figsize=(12, 10))
    
    # Create labels for the heatmap
    small_labels = [f"Small Layer {i}" for i in range(jaccard_matrix.shape[0])]
    large_labels = [f"Large Layer {i}" for i in range(jaccard_matrix.shape[1])]
    
    # Create heatmap
    ax = sns.heatmap(
        jaccard_matrix,
        annot=True,
        fmt=".2f",
        cmap="viridis",
        xticklabels=large_labels,
        yticklabels=small_labels
    )
    
    plt.title(f"Jaccard Similarity of Top-{p_value} Nucleus Tokens Between Model Layers")
    plt.xlabel("Llama-2-7b Layers")
    plt.ylabel("Llama-160m Layers")
    
    # Rotate x-axis labels for better readability
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300)
        
    return plt.gcf()

# Main function to run the analysis
def main():
    # Load the dataset
    texts = load_text_dataset(num_samples=20)
    
    # Load models and tokenizers
    small_model, small_tokenizer = load_model_and_tokenizer(small_model_id)
    large_model, large_tokenizer = load_model_and_tokenizer(large_model_id)
    
    print(f"Loaded both models. Starting nucleus token analysis on {len(texts)} text samples...")
    
    # For each p-value, store Jaccard matrices for all texts
    jaccard_matrices = {p: [] for p in P_VALUES}
    
    # Process each text and analyze attention
    for i, text in enumerate(texts):
        print(f"\nAnalyzing text {i+1}/{len(texts)}")
        
        # Get attention from both models
        small_model_attn, small_tokens, small_token_ids = get_model_attention(small_model, small_tokenizer, text)
        large_model_attn, large_tokens, large_token_ids = get_model_attention(large_model, large_tokenizer, text)
        
        # Skip if sequence is too short
        if len(small_tokens) <= 2 or len(large_tokens) <= 2:
            print(f"Skipping text {i+1} - too short")
            continue
        
        # For each p-value
        for p_value in P_VALUES:
            print(f"  Analyzing with p-value = {p_value}")
            
            # Get nucleus tokens for each layer in small model
            small_nucleus_tokens = []
            for layer_idx, layer_attn in enumerate(small_model_attn):
                nucleus_data = get_nucleus_tokens(layer_attn, small_token_ids, small_tokens, p_value)
                small_nucleus_tokens.append(set(nucleus_data['token_ids']))
            
            # Get nucleus tokens for each layer in large model
            large_nucleus_tokens = []
            for layer_idx, layer_attn in enumerate(large_model_attn):
                nucleus_data = get_nucleus_tokens(layer_attn, large_token_ids, large_tokens, p_value)
                large_nucleus_tokens.append(set(nucleus_data['token_ids']))
            
            # Calculate Jaccard similarity between each small layer and each large layer
            num_small_layers = len(small_nucleus_tokens)
            num_large_layers = len(large_nucleus_tokens)
            jaccard_matrix = np.zeros((num_small_layers, num_large_layers))
            
            for s_idx in range(num_small_layers):
                for l_idx in range(num_large_layers):
                    jaccard_matrix[s_idx, l_idx] = calculate_jaccard_similarity(
                        small_nucleus_tokens[s_idx], 
                        large_nucleus_tokens[l_idx]
                    )
            
            # Save Jaccard matrix for this text
            jaccard_matrices[p_value].append(jaccard_matrix)
            
            # Save individual text results
            np.save(f"{SAVE_DIR}/jaccard_p{p_value}_text{i}.npy", jaccard_matrix)
            
            # Create visualization for individual text
            viz = visualize_jaccard_heatmap(
                jaccard_matrix,
                p_value,
                save_path=f"{SAVE_DIR}/jaccard_p{p_value}_text{i}.png"
            )
            plt.close(viz)
    
    # Average Jaccard matrices across all texts for each p-value
    for p_value in P_VALUES:
        avg_jaccard = np.mean(np.array(jaccard_matrices[p_value]), axis=0)
        
        # Save average Jaccard matrix
        np.save(f"{SAVE_DIR}/jaccard_p{p_value}_avg.npy", avg_jaccard)
        
        # Create visualization for average Jaccard similarity
        viz = visualize_jaccard_heatmap(
            avg_jaccard,
            p_value,
            save_path=f"{SAVE_DIR}/jaccard_p{p_value}_avg.png"
        )
        plt.close(viz)
    
    # Save token analysis for a sample text (last one analyzed)
    with open(f"{SAVE_DIR}/nucleus_token_analysis.txt", "w") as f:
        f.write("Nucleus Token Analysis\n")
        f.write("======================\n\n")
        f.write(f"Sample text: \"{text}\"\n\n")
        
        for p_value in P_VALUES:
            f.write(f"Analysis for p-value = {p_value}\n")
            f.write("-" * 40 + "\n\n")
            
            f.write("Small Model (Llama-160m):\n")
            for layer_idx, layer_attn in enumerate(small_model_attn):
                nucleus_data = get_nucleus_tokens(layer_attn, small_token_ids, small_tokens, p_value)
                f.write(f"  Layer {layer_idx}:\n")
                f.write(f"    Fraction of tokens in nucleus: {nucleus_data['fraction']:.4f}\n")
                f.write(f"    Number of tokens in nucleus: {len(nucleus_data['tokens'])}\n")
                f.write(f"    Sample tokens: {', '.join(nucleus_data['tokens'][:10])}...\n\n")
            
            f.write("Large Model (Llama-2-7b):\n")
            for layer_idx, layer_attn in enumerate(large_model_attn):
                nucleus_data = get_nucleus_tokens(layer_attn, large_token_ids, large_tokens, p_value)
                f.write(f"  Layer {layer_idx}:\n")
                f.write(f"    Fraction of tokens in nucleus: {nucleus_data['fraction']:.4f}\n")
                f.write(f"    Number of tokens in nucleus: {len(nucleus_data['tokens'])}\n")
                f.write(f"    Sample tokens: {', '.join(nucleus_data['tokens'][:10])}...\n\n")
            
            f.write("=" * 80 + "\n\n")
    breakpoint()
    
    # Clean up to free memory
    del small_model
    del large_model
    torch.cuda.empty_cache()
    
    print("\nNucleus token analysis and Jaccard similarity calculation complete.")
    print(f"Results saved to '{SAVE_DIR}/' directory.")
    
    
if __name__ == "__main__":
    main()