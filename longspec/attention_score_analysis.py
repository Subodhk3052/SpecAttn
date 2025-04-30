import torch
import numpy as np
import matplotlib.pyplot as plt
from transformers import AutoModelForCausalLM, AutoTokenizer
import pandas as pd
import seaborn as sns
from datasets import load_dataset
from scipy.ndimage import zoom
import os

# Create output directory for visualizations
os.makedirs("attention_viz", exist_ok=True)

# Check for CUDA availability
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

# Load a small text dataset
def load_text_dataset(num_samples=5):
    # Option 1: Use HuggingFace dataset
    try:
        dataset = load_dataset("ag_news", split="test")
        # Extract just the text portion and take a small sample
        texts = [item["text"] for item in dataset[:num_samples]]
    except:
        # Option 2: Fallback to hardcoded examples if dataset loading fails
        texts = [
            "The new healthcare policy aims to provide coverage for all citizens by next year.",
            "Scientists discovered a new species of deep-sea creatures near the Mariana Trench.",
            "The stock market reached record highs following the Federal Reserve announcement.",
            "Plants create energy through a process known as photosynthesis using sunlight.",
            "The locally owned restaurant celebrated its tenth anniversary with special menu."
        ][:num_samples]
    
    # Truncate to approx. 20 words
    word_limit = 50
    truncated_texts = []
    for text in texts:
        words = text.split()
        if len(words) > word_limit:
            truncated_text = " ".join(words[:word_limit])
        else:
            truncated_text = text
        truncated_texts.append(truncated_text)
    
    return truncated_texts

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

# Function to get attention from a single forward pass (not generate)
def get_model_attention(model, tokenizer, text):
    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    
    # Only do a single forward pass, not a full generation
    with torch.no_grad():
        outputs = model(**inputs, output_attentions=True)
    
    # Extract attention matrices
    # outputs.attentions is a tuple of attention tensors for each layer
    # Each tensor has shape (batch_size, num_heads, seq_length, seq_length)
    attention_matrices = outputs.attentions
    breakpoint()
    # Create attention map averaged across all heads for each layer
    avg_attention_per_layer = []
    for layer_attention in attention_matrices:
        # Average across attention heads
        avg_attention = layer_attention.mean(dim=1).squeeze().cpu().numpy()
        avg_attention_per_layer.append(avg_attention)
    
    # Get input token representations for visualization
    tokens = tokenizer.convert_ids_to_tokens(inputs.input_ids[0])
    
    return avg_attention_per_layer, tokens

# Basic visualization function for attention comparison
def visualize_attention(attn_data_small, attn_data_large, text, save_path=None):
    small_model_attn, small_tokens = attn_data_small
    large_model_attn, large_tokens = attn_data_large
    
    # Select a representative layer (e.g., the last layer)
    small_last_layer = small_model_attn[-1]
    large_last_layer = large_model_attn[-1]
    
    # Create a figure with two subplots
    fig, axs = plt.subplots(1, 2, figsize=(20, 8))
    
    # Small model attention
    sns.heatmap(
        small_last_layer, 
        ax=axs[0], 
        cmap="viridis", 
        xticklabels=small_tokens, 
        yticklabels=small_tokens
    )
    axs[0].set_title(f"OPT-125m Attention (Last Layer)")
    axs[0].set_xlabel("Token Position")
    axs[0].set_ylabel("Token Position")
    plt.setp(axs[0].get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    
    # Large model attention
    sns.heatmap(
        large_last_layer, 
        ax=axs[1], 
        cmap="viridis", 
        xticklabels=large_tokens, 
        yticklabels=large_tokens
    )
    axs[1].set_title(f"Llama-2-7b Attention (Last Layer)")
    axs[1].set_xlabel("Token Position")
    axs[1].set_ylabel("Token Position")
    plt.setp(axs[1].get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    
    # Add the text as a subtitle
    plt.suptitle(f"Text: \"{text}\"", fontsize=14)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path)
    
    return fig

# Function to compare attention across layers
def compare_layer_attention(small_model_attn, large_model_attn, small_tokens, large_tokens, text, save_path=None):
    # Determine how many layers to visualize (use min to handle different model depths)
    num_small_layers = len(small_model_attn)
    num_large_layers = len(large_model_attn)
    
    # Let's visualize a selection of layers (first, middle, last)
    small_layers_to_viz = [0, num_small_layers // 2, num_small_layers - 1]
    large_layers_to_viz = [0, num_large_layers // 2, num_large_layers - 1]
    
    fig, axs = plt.subplots(2, 3, figsize=(20, 12))
    
    # Small model layers
    for i, layer_idx in enumerate(small_layers_to_viz):
        layer_name = "First" if i == 0 else "Middle" if i == 1 else "Last"
        sns.heatmap(
            small_model_attn[layer_idx], 
            ax=axs[0, i], 
            cmap="viridis", 
            xticklabels=small_tokens, 
            yticklabels=small_tokens
        )
        axs[0, i].set_title(f"OPT-125m {layer_name} Layer (Layer {layer_idx})")
        plt.setp(axs[0, i].get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    
    # Large model layers
    for i, layer_idx in enumerate(large_layers_to_viz):
        layer_name = "First" if i == 0 else "Middle" if i == 1 else "Last"
        sns.heatmap(
            large_model_attn[layer_idx], 
            ax=axs[1, i], 
            cmap="viridis", 
            xticklabels=large_tokens, 
            yticklabels=large_tokens
        )
        axs[1, i].set_title(f"Llama-2-7b {layer_name} Layer (Layer {layer_idx})")
        plt.setp(axs[1, i].get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    
    plt.suptitle(f"Attention Across Layers for: \"{text}\"", fontsize=14)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path)
    
    return fig

# Function to calculate attention differences
def calculate_attention_diff(small_model_attn, large_model_attn):
    # Get the last layer from each model
    small_last_layer = small_model_attn[-1]
    large_last_layer = large_model_attn[-1]
    
    # Since the token lengths might differ, we'll need to resize one matrix
    small_shape = small_last_layer.shape
    large_shape = large_last_layer.shape
    
    # If shapes match, we can directly subtract
    if small_shape == large_shape:
        diff_matrix = large_last_layer - small_last_layer
        return diff_matrix, small_shape[0]
    
    # If shapes don't match, we need to resize
    from scipy.ndimage import zoom
    
    target_size = max(small_shape[0], large_shape[0])
    
    # Convert to float32 before using zoom
    if small_shape[0] < target_size:
        zoom_factor = target_size / small_shape[0]
        # Add conversion to float32 here
        small_resized = zoom(small_last_layer.astype(np.float32), (zoom_factor, zoom_factor))
        diff_matrix = large_last_layer - small_resized
    else:
        zoom_factor = target_size / large_shape[0]
        # Add conversion to float32 here
        large_resized = zoom(large_last_layer.astype(np.float32), (zoom_factor, zoom_factor))
        diff_matrix = large_resized - small_last_layer
    
    return diff_matrix, target_size

# Function to visualize attention differences
def visualize_attention_diff(small_model_attn, large_model_attn, small_tokens, large_tokens, text, save_path=None):
    diff_matrix, target_size = calculate_attention_diff(small_model_attn, large_model_attn)
    
    # Create visualizations
    fig, axs = plt.subplots(1, 3, figsize=(24, 8))
    
    # Determine which tokens to use for visualization
    if len(small_tokens) == target_size:
        viz_tokens = small_tokens
    else:
        viz_tokens = large_tokens
    
    # Small model last layer
    sns.heatmap(
        small_model_attn[-1], 
        ax=axs[0], 
        cmap="viridis", 
        xticklabels=small_tokens, 
        yticklabels=small_tokens
    )
    axs[0].set_title("OPT-125m Last Layer")
    plt.setp(axs[0].get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    
    # Large model last layer
    sns.heatmap(
        large_model_attn[-1], 
        ax=axs[1], 
        cmap="viridis", 
        xticklabels=large_tokens, 
        yticklabels=large_tokens
    )
    axs[1].set_title("Llama-2-7b Last Layer")
    plt.setp(axs[1].get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    
    # Difference plot
    # Creating a diverging colormap centered at zero for the difference
    sns.heatmap(
        diff_matrix, 
        ax=axs[2], 
        cmap="coolwarm", 
        center=0,
        xticklabels=viz_tokens[:target_size], 
        yticklabels=viz_tokens[:target_size]
    )
    axs[2].set_title("Attention Difference (Llama-2-7b - OPT-125m)")
    plt.setp(axs[2].get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    
    plt.suptitle(f"Attention Pattern Comparison for: \"{text}\"", fontsize=14)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path)
    
    return fig

# Function to analyze attention statistics across all layers
def analyze_attention_stats(small_model_attn, large_model_attn):
    """
    Calculate and compare statistical properties of attention across all layers.
    """
    small_model_stats = []
    large_model_stats = []
    
    # Calculate statistics for each layer
    for layer_idx, layer_attn in enumerate(small_model_attn):
        stats = {
            'model': 'OPT-125m',
            'layer': layer_idx,
            'mean': np.mean(layer_attn),
            'std': np.std(layer_attn),
            'max': np.max(layer_attn),
            'entropy': np.sum(-layer_attn * np.log(layer_attn + 1e-5)),
            'sparsity': np.mean(layer_attn < 0.01)  # Proportion of near-zero attention
        }
        small_model_stats.append(stats)
    
    for layer_idx, layer_attn in enumerate(large_model_attn):
        stats = {
            'model': 'Llama-2-7b',
            'layer': layer_idx,
            'mean': np.mean(layer_attn),
            'std': np.std(layer_attn),
            'max': np.max(layer_attn),
            'entropy': np.sum(-layer_attn * np.log(layer_attn + 1e-5)),
            'sparsity': np.mean(layer_attn < 0.01)  # Proportion of near-zero attention
        }
        large_model_stats.append(stats)
    
    # Convert to DataFrame for easier analysis
    stats_df = pd.DataFrame(small_model_stats + large_model_stats)
    
    return stats_df

# Function to plot comparative statistics
def plot_attention_stats(stats_df, save_path=None):
    """
    Create visualizations of attention statistics across layers and models.
    """
    fig, axs = plt.subplots(2, 2, figsize=(16, 12))
    
    # Mean attention per layer
    sns.lineplot(
        data=stats_df, 
        x='layer', 
        y='mean', 
        hue='model', 
        ax=axs[0, 0],
        marker='o'
    )
    axs[0, 0].set_title('Mean Attention Value by Layer')
    axs[0, 0].set_xlabel('Layer')
    axs[0, 0].set_ylabel('Mean Attention')
    
    # Entropy per layer
    sns.lineplot(
        data=stats_df, 
        x='layer', 
        y='entropy', 
        hue='model', 
        ax=axs[0, 1],
        marker='o'
    )
    axs[0, 1].set_title('Attention Entropy by Layer')
    axs[0, 1].set_xlabel('Layer')
    axs[0, 1].set_ylabel('Entropy')
    
    # Attention sparsity per layer
    sns.lineplot(
        data=stats_df, 
        x='layer', 
        y='sparsity', 
        hue='model', 
        ax=axs[1, 0],
        marker='o'
    )
    axs[1, 0].set_title('Attention Sparsity by Layer')
    axs[1, 0].set_xlabel('Layer')
    axs[1, 0].set_ylabel('Proportion of Near-Zero Values')
    
    # Max attention per layer
    sns.lineplot(
        data=stats_df, 
        x='layer', 
        y='max', 
        hue='model', 
        ax=axs[1, 1],
        marker='o'
    )
    axs[1, 1].set_title('Max Attention Value by Layer')
    axs[1, 1].set_xlabel('Layer')
    axs[1, 1].set_ylabel('Max Attention')
    
    plt.suptitle('Comparative Attention Statistics Across Layers', fontsize=16)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path)
    
    return fig

# Main function to run all analyses
def main():
    # Model IDs
    small_model_id = "facebook/opt-125m"
    # small_model_id = "JackFram/llama-68m"
    # large_model_id = "meta-llama/Llama-2-7b-hf"
    large_model_id = "facebook/opt-6.7b"
    
    # Load the dataset
    texts = load_text_dataset(num_samples=5)
    
    # Load models and tokenizers
    small_model, small_tokenizer = load_model_and_tokenizer(small_model_id)
    large_model, large_tokenizer = load_model_and_tokenizer(large_model_id)
    
    print(f"Loaded both models. Starting analysis on {len(texts)} text samples...")
    
    # Process each text and analyze attention
    for i, text in enumerate(texts):
        print(f"\nAnalyzing text {i+1}/{len(texts)}: \"{text}\"")
        
        # Get attention from both models
        small_attn_data = get_model_attention(small_model, small_tokenizer, text)
        large_attn_data = get_model_attention(large_model, large_tokenizer, text)
        
        # Get components from attention data
        small_model_attn, small_tokens = small_attn_data
        large_model_attn, large_tokens = large_attn_data
        
        # Basic visualization
        basic_viz = visualize_attention(
            small_attn_data,
            large_attn_data,
            text,
            save_path=f"attention_viz/basic_comparison_{i}.png"
        )
        plt.close(basic_viz)
        
        # Layer comparison
        layer_viz = compare_layer_attention(
            small_model_attn,
            large_model_attn,
            small_tokens,
            large_tokens,
            text,
            save_path=f"attention_viz/layer_comparison_{i}.png"
        )
        plt.close(layer_viz)
        
        # Difference visualization
        diff_viz = visualize_attention_diff(
            small_model_attn,
            large_model_attn,
            small_tokens,
            large_tokens,
            text,
            save_path=f"attention_viz/attention_diff_{i}.png"
        )
        plt.close(diff_viz)
        
        # Statistical analysis
        stats_df = analyze_attention_stats(small_model_attn, large_model_attn)
        stats_viz = plot_attention_stats(
            stats_df,
            save_path=f"attention_viz/stats_comparison_{i}.png"
        )
        plt.close(stats_viz)
        
        # Print some high-level comparative statistics
        print(f"\nComparative Statistics for: \"{text}\"")
        
        # Compare last layer statistics
        small_last = small_model_attn[-1]
        large_last = large_model_attn[-1]
        
        print(f"OPT-125m (Last Layer):")
        print(f"  Mean Attention: {np.mean(small_last):.4f}")
        print(f"  Max Attention: {np.max(small_last):.4f}")
        print(f"  Sparsity: {np.mean(small_last < 0.01):.4f}")
        print(f"  Entropy: {np.sum(-small_last * np.log(small_last + 1e-5)):.4f}")
        
        print(f"Llama-2-7b (Last Layer):")
        print(f"  Mean Attention: {np.mean(large_last):.4f}")
        print(f"  Max Attention: {np.max(large_last):.4f}")
        print(f"  Sparsity: {np.mean(large_last < 0.01):.4f}")
        print(f"  Entropy: {np.sum(-large_last * np.log(large_last + 1e-5)):.4f}")
    
    # Clean up to free memory
    del small_model
    del large_model
    torch.cuda.empty_cache()
    
    print("\nAnalysis complete. Visualizations saved to 'attention_viz/' directory.")

if __name__ == "__main__":
    main()