import torch
import numpy as np
import matplotlib.pyplot as plt
from transformers import AutoModelForCausalLM, AutoTokenizer
import pandas as pd
import seaborn as sns
from datasets import load_dataset
from scipy.ndimage import zoom
import os
import json

# Create output directory for visualizations
os.makedirs("attention_viz", exist_ok=True)

# Check for CUDA availability
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

MAX_SEQ_LEN = 1024

# Load a small text dataset
def load_text_dataset(data_task, num_samples=5):
    """
    Load a list of texts from a list of dicts (data_task), using the 'context' key from each dict.
    Truncate each text to 50 words. Return up to num_samples texts.
    """
    texts = []
    for item in data_task[:num_samples]:
        text = item.get("context", "")
        words = text.split()
        if len(words) > MAX_SEQ_LEN:
            truncated_text = " ".join(words[:MAX_SEQ_LEN])
        else:
            truncated_text = text
        texts.append(truncated_text)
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
    # Create attention map averaged across all heads for each layer
    avg_attention_per_layer = []
    for layer_attention in attention_matrices:
        # Average across attention heads
        avg_attention = layer_attention.mean(dim=1).squeeze().cpu().numpy()
        avg_attention_per_layer.append(avg_attention)
    
    # Get input token representations for visualization
    tokens = tokenizer.convert_ids_to_tokens(inputs.input_ids[0])
    
    return avg_attention_per_layer, tokens

# Function to calculate top-p nucleus token counts
def calculate_top_p_nucleus(attention_matrices, p_values=[0.9, 0.95, 0.99]):
    """
    Calculate the average number of tokens in the top-p nucleus for each layer.
    
    Args:
        attention_matrices: List of attention matrices for each layer
        p_values: List of p values to analyze
    
    Returns:
        Dictionary with p values as keys and lists of average token counts per layer
    """
    nucleus_stats = {p: [] for p in p_values}
    
    for layer_idx, layer_attention in enumerate(attention_matrices):
        # For each layer, we'll analyze the attention distribution for each query position
        seq_len = layer_attention.shape[0]
        
        layer_nucleus_counts = {p: [] for p in p_values}
        
        # For each query position (row in attention matrix)
        for query_pos in range(seq_len-1, seq_len):
            attention_dist = layer_attention[query_pos]
            
            # Sort attention weights in descending order
            sorted_attention = np.sort(attention_dist)[::-1]
            cumsum_attention = np.cumsum(sorted_attention)
            
            # For each p value, find how many tokens are needed to reach cumulative probability p
            for p in p_values:
                # Find the number of tokens needed to reach cumulative probability >= p
                nucleus_size = np.argmax(cumsum_attention >= p) + 1
                # Handle edge case where p is never reached (shouldn't happen with valid attention)
                if cumsum_attention[-1] < p:
                    nucleus_size = seq_len
                layer_nucleus_counts[p].append(nucleus_size)
        
        # Average across all query positions for this layer
        for p in p_values:
            avg_nucleus_size = np.mean(layer_nucleus_counts[p])
            nucleus_stats[p].append(avg_nucleus_size)
    
    return nucleus_stats

# Function to plot top-p nucleus analysis
def plot_top_p_nucleus(small_nucleus_stats, large_nucleus_stats, small_model_name, large_model_name, p_values=[0.9, 0.95, 0.99], save_path=None):
    """
    Plot the average number of tokens in top-p nucleus across layers for both models.
    """
    fig, axes = plt.subplots(1, len(p_values), figsize=(18, 6))
    if len(p_values) == 1:
        axes = [axes]
    
    colors = {'small': '#1f77b4', 'large': '#ff7f0e'}
    
    for i, p in enumerate(p_values):
        ax = axes[i]
        
        # Get data for this p value
        small_data = small_nucleus_stats[p]
        large_data = large_nucleus_stats[p]
        
        # Create layer indices
        small_layers = list(range(len(small_data)))
        large_layers = list(range(len(large_data)))
        
        # Plot lines
        ax.plot(small_layers, small_data, marker='o', linewidth=2, 
                color=colors['small'], label=small_model_name, markersize=6)
        ax.plot(large_layers, large_data, marker='s', linewidth=2, 
                color=colors['large'], label=large_model_name, markersize=6)
        
        ax.set_title(f'Top-p Nucleus Size (p={p})', fontsize=14, fontweight='bold')
        ax.set_xlabel('Layer', fontsize=12)
        ax.set_ylabel('Average Number of Tokens', fontsize=12)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=10)
        
        # Set reasonable y-axis limits
        all_data = small_data + large_data
        y_min = max(0, min(all_data) - 1)
        y_max = max(all_data) + 1
        ax.set_ylim(y_min, y_max)
    
    plt.suptitle('Top-p Nucleus Token Count Analysis Across Layers', fontsize=16, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        try:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        except Exception as e:
            print(f"Failed to save figure to {save_path}: {e}")
    
    return fig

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
        try:
            plt.savefig(save_path)
        except Exception as e:
            print(f"Failed to save figure to {save_path}: {e}")
    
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
        try:
            plt.savefig(save_path)
        except Exception as e:
            print(f"Failed to save figure to {save_path}: {e}")
    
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
        try:
            plt.savefig(save_path)
        except Exception as e:
            print(f"Failed to save figure to {save_path}: {e}")
    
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
        try:
            plt.savefig(save_path)
        except Exception as e:
            print(f"Failed to save figure to {save_path}: {e}")
    
    return fig

# Main function to run all analyses
def main():
    # Model IDs
    small_model_id = "facebook/opt-350m"
    # small_model_id = "JackFram/llama-160m"
    # large_model_id = "meta-llama/Llama-2-7b-hf"
    large_model_id = "facebook/opt-6.7b"
    exp_name = small_model_id.split("/")[-1] + "_" + large_model_id.split("/")[-1]
    
    # Top-p values to analyze
    p_values = [0.9, 0.95, 0.99]
    
    # Example: Load data_task from a jsonl file (update path as needed)
    data_task_path = "/home/annanyac/ml_sys_project/SpecAttn/gov_report.jsonl"  # <-- update this path as needed
    try:
        with open(data_task_path, "r") as f:
            data_task = [json.loads(line) for line in f]
    except Exception as e:
        print(f"Failed to load data_task from {data_task_path}: {e}")
        data_task = []
    
    # Load the dataset from data_task
    texts = load_text_dataset(data_task, num_samples=5)
    
    # Load models and tokenizers
    small_model, small_tokenizer = load_model_and_tokenizer(small_model_id)
    large_model, large_tokenizer = load_model_and_tokenizer(large_model_id)
    
    print(f"Loaded both models. Starting analysis on {len(texts)} text samples...")
    
    # Initialize lists to store nucleus statistics across all texts
    all_small_nucleus_stats = {p: [] for p in p_values}
    all_large_nucleus_stats = {p: [] for p in p_values}
    
    # Process each text and analyze attention
    for i, text in enumerate(texts):
        print(f"\nAnalyzing text {i+1}/{len(texts)}: \"{text}\"")
        
        # Get attention from both models
        small_attn_data = get_model_attention(small_model, small_tokenizer, text)
        large_attn_data = get_model_attention(large_model, large_tokenizer, text)
        
        # Get components from attention data
        small_model_attn, small_tokens = small_attn_data
        large_model_attn, large_tokens = large_attn_data
        
        # Calculate top-p nucleus statistics
        small_nucleus_stats = calculate_top_p_nucleus(small_model_attn, p_values)
        large_nucleus_stats = calculate_top_p_nucleus(large_model_attn, p_values)
        
        # Accumulate nucleus statistics
        for p in p_values:
            if i == 0:
                all_small_nucleus_stats[p] = small_nucleus_stats[p].copy()
                all_large_nucleus_stats[p] = large_nucleus_stats[p].copy()
            else:
                # Average with previous results
                for layer_idx in range(len(all_small_nucleus_stats[p])):
                    all_small_nucleus_stats[p][layer_idx] = (
                        all_small_nucleus_stats[p][layer_idx] * i + small_nucleus_stats[p][layer_idx]
                    ) / (i + 1)
                for layer_idx in range(len(all_large_nucleus_stats[p])):
                    all_large_nucleus_stats[p][layer_idx] = (
                        all_large_nucleus_stats[p][layer_idx] * i + large_nucleus_stats[p][layer_idx]
                    ) / (i + 1)
        
        # Basic visualization
        basic_viz = visualize_attention(
            small_attn_data,
            large_attn_data,
            text,
            save_path=f"attention_viz_{exp_name}/basic_comparison_{exp_name}_{i}.png"
        )
        plt.close(basic_viz)
        
        # Layer comparison
        layer_viz = compare_layer_attention(
            small_model_attn,
            large_model_attn,
            small_tokens,
            large_tokens,
            text,
            save_path=f"attention_viz_{exp_name}/layer_comparison_{exp_name}_{i}.png"
        )
        plt.close(layer_viz)
        
        # Difference visualization
        diff_viz = visualize_attention_diff(
            small_model_attn,
            large_model_attn,
            small_tokens,
            large_tokens,
            text,
            save_path=f"attention_viz_{exp_name}/attention_diff_{exp_name}_{i}.png"
        )
        plt.close(diff_viz)
        
        # Statistical analysis
        stats_df = analyze_attention_stats(small_model_attn, large_model_attn)
        stats_viz = plot_attention_stats(
            stats_df,
            save_path=f"attention_viz_{exp_name}/stats_comparison_{exp_name}_{i}.png"
        )
        plt.close(stats_viz)
        
        # Top-p nucleus visualization for this specific text
        nucleus_viz = plot_top_p_nucleus(
            small_nucleus_stats,
            large_nucleus_stats,
            "OPT-125m",
            "OPT-6.7b",
            p_values,
            save_path=f"attention_viz_{exp_name}/top_p_nucleus_{exp_name}_{i}.png"
        )
        plt.close(nucleus_viz)
        
        # Print some high-level comparative statistics
        print(f"\nComparative Statistics for: \"{text}\"")
        
        # Compare last layer statistics
        small_last = small_model_attn[-1]
        large_last = large_model_attn[-1]
        
        print(f"{small_model_id} (Last Layer):")
        print(f"  Mean Attention: {np.mean(small_last):.4f}")
        print(f"  Max Attention: {np.max(small_last):.4f}")
        print(f"  Sparsity: {np.mean(small_last < 0.01):.4f}")
        print(f"  Entropy: {np.sum(-small_last * np.log(small_last + 1e-5)):.4f}")
        
        print(f"{large_model_id} (Last Layer):")
        print(f"  Mean Attention: {np.mean(large_last):.4f}")
        print(f"  Max Attention: {np.max(large_last):.4f}")
        print(f"  Sparsity: {np.mean(large_last < 0.01):.4f}")
        print(f"  Entropy: {np.sum(-large_last * np.log(large_last + 1e-5)):.4f}")
        
        # Print top-p nucleus statistics for this text
        print(f"\nTop-p Nucleus Statistics (Last Layer):")
        for p in p_values:
            small_nucleus_last = small_nucleus_stats[p][-1]
            large_nucleus_last = large_nucleus_stats[p][-1]
            print(f"  p={p}: {small_model_id}={small_nucleus_last:.1f} tokens, {large_model_id}={large_nucleus_last:.1f} tokens")
    
    # Create final averaged top-p nucleus visualization
    final_nucleus_viz = plot_top_p_nucleus(
        all_small_nucleus_stats,
        all_large_nucleus_stats,
        "OPT-125m",  
        "OPT-6.7b",
        p_values,
        save_path=f"attention_viz_{exp_name}/top_p_nucleus_averaged.png"
    )
    plt.close(final_nucleus_viz)
    
    # Print final averaged statistics
    print(f"\n" + "="*60)
    print("FINAL AVERAGED TOP-P NUCLEUS STATISTICS")
    print("="*60)
    
    for p in p_values:
        print(f"\nTop-p = {p}:")
        print(f"  OPT-125m average nucleus sizes across layers: {[f'{x:.1f}' for x in all_small_nucleus_stats[p]]}")
        print(f"  OPT-6.7b average nucleus sizes across layers: {[f'{x:.1f}' for x in all_large_nucleus_stats[p]]}")
        
        # Compare first, middle, and last layers
        small_first = all_small_nucleus_stats[p][0]
        small_middle = all_small_nucleus_stats[p][len(all_small_nucleus_stats[p])//2]
        small_last = all_small_nucleus_stats[p][-1]
        
        large_first = all_large_nucleus_stats[p][0]
        large_middle = all_large_nucleus_stats[p][len(all_large_nucleus_stats[p])//2]
        large_last = all_large_nucleus_stats[p][-1]
        
        print(f"  Key layer comparison:")
        print(f"    First layer: OPT-125m={small_first:.1f}, OPT-6.7b={large_first:.1f}")
        print(f"    Middle layer: OPT-125m={small_middle:.1f}, OPT-6.7b={large_middle:.1f}")
        print(f"    Last layer: OPT-125m={small_last:.1f}, OPT-6.7b={large_last:.1f}")
    
    # Clean up to free memory
    del small_model
    del large_model
    torch.cuda.empty_cache()
    
    print(f"\n" + "="*60)
    print("Analysis complete. Visualizations saved to 'attention_viz/' directory.")
    print("Key new visualizations:")
    print("- top_p_nucleus_averaged.png: Overall top-p nucleus analysis")
    print("- top_p_nucleus_X.png: Per-text nucleus analysis")
    print("="*60)

if __name__ == "__main__":
    main()