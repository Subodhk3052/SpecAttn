import torch
import numpy as np
import matplotlib.pyplot as plt
from transformers import AutoModelForCausalLM, AutoTokenizer
import pandas as pd
import seaborn as sns
from datasets import load_dataset
import os

# Model IDs
small_model_id = "JackFram/llama-160m"
large_model_id = "meta-llama/Llama-2-7b-hf"
small_model_id = "facebook/opt-350m"
large_model_id = "facebook/opt-6.7b"
dataset_id = "wikitext"
SAVE_DIR = f"attention_nucleus_analysis_{dataset_id}_{small_model_id.split('/')[-1]}_{large_model_id.split('/')[-1]}"

# List of top-p values to analyze
P_VALUES = [0.8, 0.9, 0.95, 0.99]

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
    
    return avg_attention_per_layer, tokens

# Function to calculate fraction of tokens in top-p nucleus
def calculate_nucleus_size(attention_matrices, p_values=None):
    """
    Calculate the fraction of tokens that fall within the top-p nucleus for each layer.
    
    Args:
        attention_matrices: List of attention matrices for each layer
        p_values: List of p values to analyze (if None, uses the global P_VALUES)
        
    Returns:
        Dictionary mapping p_value to a list of fraction values per layer
    """
    if p_values is None:
        p_values = P_VALUES
    num_layers = len(attention_matrices)
    results = {p: np.zeros(num_layers) for p in p_values}
    
    # For each layer, calculate the fraction of tokens in top-p nucleus
    for layer_idx, layer_attn in enumerate(attention_matrices):
        # Get the last token's attention to all previous tokens
        # This represents how the model attends to context when predicting the next token
        last_token_attn = layer_attn[-1, :].copy()  # last token's attention
        
        # Skip if sequence is too short
        if last_token_attn.size == 0:
            continue
            
        # Calculate the fraction for each p value
        for p in p_values:
            # Sort attention values in descending order
            sorted_attn = np.sort(last_token_attn)[::-1]
            
            # Calculate cumulative sum and normalize
            cumulative_prob = np.cumsum(sorted_attn) / np.sum(sorted_attn)
            
            # Find index where cumulative probability exceeds p
            cutoff_idx = np.searchsorted(cumulative_prob, p)
            
            # Calculate fraction of tokens that fall within top-p
            fraction = (cutoff_idx + 1) / last_token_attn.size
            
            # Store the result
            results[p][layer_idx] = fraction
    
    return results

# Function to visualize nucleus size across layers
def visualize_nucleus_size(nucleus_sizes, model_name, save_path=None):
    """
    Visualize fraction of tokens in nucleus across layers.
    
    Args:
        nucleus_sizes: Dictionary mapping p_value to list of fractions per layer
        model_name: Name of the model for the plot title
        save_path: Path to save the visualization
    """
    plt.figure(figsize=(12, 8))
    
    # Generate a colormap with distinct colors for each p-value
    num_p_values = len(nucleus_sizes)
    colors = plt.cm.viridis(np.linspace(0, 1, num_p_values))
    
    # Sort p-values for consistent plotting order
    sorted_p_values = sorted(nucleus_sizes.keys())
    
    for i, p in enumerate(sorted_p_values):
        fractions = nucleus_sizes[p]
        plt.plot(range(len(fractions)), fractions, marker='o', 
                 label=f'Top-p = {p}', color=colors[i], linewidth=2)
    
    plt.title(f"Fraction of Tokens in Top-p Nucleus Across Layers ({model_name})")
    plt.xlabel("Layer")
    plt.ylabel("Fraction of Tokens")
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.7)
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
    
    print(f"Loaded both models. Starting nucleus analysis on {len(texts)} text samples...")
    
    # Initialize data structures to store results
    small_model_results = {p: [] for p in P_VALUES}
    large_model_results = {p: [] for p in P_VALUES}
    
    # Process each text and analyze attention
    for i, text in enumerate(texts):
        print(f"\nAnalyzing text {i+1}/{len(texts)}")
        
        # Get attention from both models
        small_model_attn, small_tokens = get_model_attention(small_model, small_tokenizer, text)
        large_model_attn, large_tokens = get_model_attention(large_model, large_tokenizer, text)
        
        # Skip if sequence is too short
        if len(small_tokens) <= 2 or len(large_tokens) <= 2:
            print(f"Skipping text {i+1} - too short")
            continue
        
        # Calculate nucleus size for small model
        small_nucleus_sizes = calculate_nucleus_size(small_model_attn)
        
        # Calculate nucleus size for large model
        large_nucleus_sizes = calculate_nucleus_size(large_model_attn)
        
        # Store results for averaging later
        for p in P_VALUES:
            small_model_results[p].append(small_nucleus_sizes[p])
            large_model_results[p].append(large_nucleus_sizes[p])
    
    # Average results across all texts
    small_avg_results = {p: np.mean(np.array(fractions), axis=0) for p, fractions in small_model_results.items()}
    large_avg_results = {p: np.mean(np.array(fractions), axis=0) for p, fractions in large_model_results.items()}
    
    # Create visualizations
    small_viz = visualize_nucleus_size(
        small_avg_results,
        small_model_id.split('/')[-1],
        save_path=f"{SAVE_DIR}/small_model_nucleus_size.png"
    )
    plt.close(small_viz)
    
    large_viz = visualize_nucleus_size(
        large_avg_results,
        large_model_id.split('/')[-1],
        save_path=f"{SAVE_DIR}/large_model_nucleus_size.png"
    )
    plt.close(large_viz)
    
    # Save numerical results
    small_df = pd.DataFrame({f"p={p}": fractions for p, fractions in small_avg_results.items()})
    small_df.index.name = "Layer"
    small_df.to_csv(f"{SAVE_DIR}/small_model_nucleus_size.csv")
    
    large_df = pd.DataFrame({f"p={p}": fractions for p, fractions in large_avg_results.items()})
    large_df.index.name = "Layer"
    large_df.to_csv(f"{SAVE_DIR}/large_model_nucleus_size.csv")
    
    # Clean up to free memory
    del small_model
    del large_model
    torch.cuda.empty_cache()
    
    print("\nNucleus size analysis complete.")
    print(f"Visualizations saved to '{SAVE_DIR}/' directory.")
    print(f"Numerical results saved to '{SAVE_DIR}/small_model_nucleus_size.csv' and '{SAVE_DIR}/large_model_nucleus_size.csv'.")

if __name__ == "__main__":
    main()