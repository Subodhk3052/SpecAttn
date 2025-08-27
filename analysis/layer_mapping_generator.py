import argparse
import torch
import numpy as np
import matplotlib.pyplot as plt
from transformers import AutoModelForCausalLM, AutoTokenizer
import pandas as pd
import seaborn as sns
from datasets import load_dataset
import os
import json
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from scipy.stats import entropy


def parse_arguments():
    """Parse command line arguments with appropriate default values."""
    parser = argparse.ArgumentParser(description='Layer mapping generator for attention analysis')
    
    # Model configuration
    parser.add_argument('--small_model_id', type=str, 
                       default="TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T",
                       help='Small model ID from HuggingFace')
    parser.add_argument('--large_model_id', type=str,
                       default="meta-llama/Llama-2-7b-hf",
                       help='Large model ID from HuggingFace')
    
    # Dataset configuration
    parser.add_argument('--dataset_id', type=str, default="wikitext",
                       help='Dataset ID for analysis')
    parser.add_argument('--num_samples', type=int, default=20,
                       help='Number of text samples to analyze')
    parser.add_argument('--seq_length', type=int, default=512,
                       help='Sequence length for analysis')
    
    # Analysis configuration
    parser.add_argument('--mapping_method', type=str, choices=['monotonic', 'argmax'], 
                       default='argmax',
                       help='Method for layer mapping: monotonic DTW or argmax along axis 0')
    parser.add_argument('--cost_method', type=str, choices=['default', 'kl_divergence', 'lcs'],
                       default='kl_divergence',
                       help='Cost method: default (fraction - compute_weight), KL divergence, or LCS (layer compatibility score)')
    parser.add_argument('--compute_weight', type=float, default=1.0,
                       help='Weight for compute cost in default cost method')
    
    # Threshold configuration (only for default cost method)
    parser.add_argument('--p_thresholds', type=float, nargs='+', 
                       default=[0.8, 0.85, 0.9],
                       help='Top-p thresholds for small model attention sampling')
    parser.add_argument('--nucleus_thresholds', type=float, nargs='+',
                       default=[0.85, 0.9],
                       help='Nucleus thresholds for large model attention sampling')
    
    # LCS configuration (only for LCS cost method)
    parser.add_argument('--lcs_top_p', type=float, default=0.95,
                       help='Top-p value for nucleus sampling in LCS calculation (default: 0.95)')
    parser.add_argument('--lcs_alpha', type=float, default=0.5,
                       help='Alpha parameter for LCS numerator calculation (default: 2.0)')
    
    # Output configuration
    parser.add_argument('--output_dir', type=str, default="../output",
                       help='Output directory (auto-generated if not specified)')
    
    return parser.parse_args()


def calculate_kl_divergence(small_model_attn, large_model_attn):
    """
    Calculate KL divergence between attention distributions of two models.
    
    Args:
        small_model_attn: List of attention matrices for each layer of the small model
        large_model_attn: List of attention matrices for each layer of the large model
        
    Returns:
        kl_matrix: Matrix of KL divergences between layers
        num_small_layers: Number of layers in the small model
        num_large_layers: Number of layers in the large model
    """
    num_small_layers = len(small_model_attn)
    num_large_layers = len(large_model_attn)
    
    # Initialize KL divergence matrix
    kl_matrix = np.zeros((num_small_layers, num_large_layers))
    
    # For each pair of layers, calculate KL divergence
    for i, small_layer_attn in enumerate(small_model_attn):
        # Get attention distribution for the last token
        small_layer_attn = small_layer_attn[SEQ_LENGTH].squeeze()
        small_dist = small_layer_attn.flatten()
        
        # Normalize to create probability distribution
        small_dist = small_dist / np.sum(small_dist)
        
        for j, large_layer_attn in enumerate(large_model_attn):
            large_layer_attn = large_layer_attn[SEQ_LENGTH].squeeze()
            large_dist = large_layer_attn.flatten()
            
            # Normalize to create probability distribution
            large_dist = large_dist / np.sum(large_dist)
            
            # Calculate KL divergence: KL(small || large)
            # Add small epsilon to avoid log(0)
            epsilon = 1e-10
            small_dist_safe = small_dist + epsilon
            large_dist_safe = large_dist + epsilon
            
            # Renormalize after adding epsilon
            small_dist_safe = small_dist_safe / np.sum(small_dist_safe)
            large_dist_safe = large_dist_safe / np.sum(large_dist_safe)
            
            try:
                kl_div = entropy(small_dist_safe, large_dist_safe)
                kl_matrix[i, j] = kl_div
            except ValueError:
                # Handle cases where distributions might have issues
                kl_matrix[i, j] = np.inf
    
    return kl_matrix, num_small_layers, num_large_layers


def argmax_mapping(cost_matrix, maximize=True):
    """
    Find optimal layer mapping using argmax along axis 0 (columns).
    This maps each large model layer (column) to its best matching small model layer (row).
    
    Args:
        cost_matrix: 2D numpy array where cost_matrix[i,j] is the score/cost of matching
                   row i (small model layer) to column j (large model layer)
        maximize: Boolean flag - if True, maximize score; if False, minimize cost
    
    Returns:
        Tuple containing:
        - Dictionary mapping row indices to lists of their corresponding column indices
        - Total score/cost of the mapping
    """
    rows, cols = cost_matrix.shape
    
    if rows < 1 or cols < 1:
        raise ValueError("Cost matrix must have at least one row and one column")
    
    # For each column (large model layer), find the row (small model layer) with best score
    if maximize:
        # Find row with maximum score for each column
        best_row_indices = np.argmax(cost_matrix, axis=0)
    else:
        # Find row with minimum cost for each column
        best_row_indices = np.argmin(cost_matrix, axis=0)
    
    # Create the mapping from rows to columns
    mapping = {}
    total_score = 0
    
    for col_idx, row_idx in enumerate(best_row_indices):
        if row_idx not in mapping:
            mapping[row_idx] = []
        mapping[row_idx].append(col_idx)
        total_score += cost_matrix[row_idx, col_idx]
    
    return mapping, total_score


def create_output_directory(args):
    """Create output directory with appropriate naming based on arguments."""

    # Auto-generate directory name
    small_model_name = args.small_model_id.split('/')[-1]
    large_model_name = args.large_model_id.split('/')[-1]
    mapping_method = args.mapping_method
    cost_method = args.cost_method
    
    # Add LCS-specific parameters to directory name if using LCS method
    if cost_method == 'lcs':
        base_dir = os.path.join(args.output_dir, f"attention_efficient_mapping_{args.dataset_id}_{small_model_name}_{large_model_name}_{mapping_method}_{cost_method}_top{args.lcs_top_p}_alpha{args.lcs_alpha}")
    else:
        base_dir = os.path.join(args.output_dir, f"attention_efficient_mapping_{args.dataset_id}_{small_model_name}_{large_model_name}_{mapping_method}_{cost_method}")
    
    os.makedirs(base_dir, exist_ok=True)
    return base_dir


def create_reverse_mapping(mapping, num_large_layers):
    """
    Create a reverse mapping from large model layers to small model layers.
    
    Args:
        mapping: Dictionary mapping small model layers to large model layers
        num_large_layers: Total number of large model layers
    
    Returns:
        Dictionary mapping large model layers to small model layers
    """
    reverse_mapping = {}
    
    # Initialize all large layers
    for i in range(num_large_layers):
        reverse_mapping[i] = []
    
    # Fill in the reverse mapping
    for small_layer, large_layers in mapping.items():
        for large_layer in large_layers:
            reverse_mapping[large_layer].append(small_layer)
    
    return reverse_mapping


# Load a small text dataset
def load_text_dataset(dataset_name="wikitext-103-raw-v1", num_samples=5):
    """
    Load text dataset with support for multiple dataset types.
    
    Args:
        dataset_name: Dataset name or path (e.g., "wikitext-103-raw-v1", "emozilla/pg19-test")
        num_samples: Number of text samples to load
        
    Returns:
        List of text strings
    """
    if dataset_name == "emozilla/pg19-test":
        # Load PG19 test dataset
        dataset = load_dataset("emozilla/pg19-test", split="test")
        # Extract text and filter by length
        texts = dataset.filter(lambda x: len(x["text"].split()) > SEQ_LENGTH)["text"][:num_samples]
    elif "wikitext" in dataset_name:
        # Load WikiText dataset
        dataset = load_dataset("wikitext", dataset_name, split="train")
        # Extract just the text portion and take a small sample
        texts = dataset.filter(lambda x: len(x["text"].split()) > SEQ_LENGTH)["text"][:num_samples]
    else:
        # Try to load as a generic text dataset
        try:
            dataset = load_dataset(dataset_name, split="train")
            texts = dataset.filter(lambda x: len(x["text"].split()) > SEQ_LENGTH)["text"][:num_samples]
        except:
            # Fallback to test split if train doesn't exist
            dataset = load_dataset(dataset_name, split="test")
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


def monotonic_dtw_mapping(score_array, visualize=False, save_path=None, maximize=True):
    """
    Perform dynamic time warping with monotonicity constraint and visualize the optimal path.
    This version allows skipping draft layers (rows) for more flexible mapping.
    
    Args:
        score_array: 2D numpy array where score_array[i,j] is the score of matching
                   row i to column j
        visualize: Boolean flag to enable visualization
        save_path: Path to save the visualization if needed
        maximize: Boolean flag - if True, maximize score; if False, minimize score
    
    Returns:
        Tuple containing:
        - Dictionary mapping row indices to lists of their corresponding column indices
        - Total score of the mapping
        - If visualize=True, also returns the matplotlib figure
    """
    rows, cols = score_array.shape
    
    if rows < 1 or cols < 1:
        raise ValueError("Score array must have at least one row and one column")
    
    # Handle maximize vs minimize logic
    if maximize:
        # We want to maximize score, but traditional DTW minimizes distance
        # So we'll negate the scores to convert to a minimization problem
        # (We'll negate the final result to get back to the correct score)
        distance_array = -score_array
    else:
        # We want to minimize score, so DTW will work directly
        distance_array = score_array
    
    # Initialize the dynamic programming table
    # dp[i,j] = minimum total distance for aligning sequences up to i,j
    dp = np.full((rows + 1, cols + 1), np.inf)
    dp[0, 0] = 0  # Base case: empty sequences
    
    # Initialize backtracking table
    # For each cell (i,j), store which previous cell was used (0: diagonal, 1: left, 2: from any row above)
    backtrack = np.zeros((rows + 1, cols + 1), dtype=int)
    
    # Fill the dp table
    for i in range(1, rows + 1):
        for j in range(1, cols + 1):
            cost = distance_array[i-1, j-1]
            
            # Consider three options:
            # 1. Coming from diagonal (i-1, j-1) -> means we match row i-1 to col j-1
            diag = dp[i-1, j-1] + cost
            
            # 2. Coming from left (i, j-1) -> means we match row i to col j-1
            left = dp[i, j-1] + cost
            
            # 3. Coming from any row above in the previous column -> means we can skip rows
            # Find the minimum among all rows in the previous column
            min_from_above = np.inf
            best_row_above = -1
            for k in range(1, rows + 1):
                if dp[k, j-1] < min_from_above:
                    min_from_above = dp[k, j-1]
                    best_row_above = k
            
            above = min_from_above + cost
            
            # Choose the minimum among all three options
            if diag <= left and diag <= above:
                dp[i, j] = diag
                backtrack[i, j] = 0  # Diagonal
            elif left <= above:
                dp[i, j] = left
                backtrack[i, j] = 1  # Left
            else:
                dp[i, j] = above
                backtrack[i, j] = 2  # From row above (with best_row_above stored)
                # Store the best row above in the backtrack table for later use
                # We'll use negative values to indicate this is a "from above" move
                backtrack[i, j] = -(best_row_above + 1)  # +1 to avoid 0, then negate
                
    # Find minimum cost in the last column (allowing to start from any row)
    min_idx = np.argmin(dp[1:, cols]) + 1
    total_distance = dp[min_idx, cols]
    
    # Convert back to score based on maximize flag
    if maximize:
        total_score = -total_distance  # Convert back to score
    else:
        total_score = total_distance  # Keep as is for minimization
    
    # Backtrack to find the mapping
    col_to_row = {}
    curr_row = min_idx
    curr_col = cols
    
    # Store the path for visualization
    path_coordinates = []
    
    while curr_col > 0:
        # Add current position to path (adjusted to 0-based indexing for visualization)
        path_coordinates.append((curr_row - 1, curr_col - 1))
        
        col_to_row[curr_col - 1] = curr_row - 1
        
        if backtrack[curr_row, curr_col] == 0:  # Diagonal
            curr_row -= 1
            curr_col -= 1
        elif backtrack[curr_row, curr_col] == 1:  # Left
            curr_col -= 1
        else:  # From above (negative value indicates this)
            # Extract the row we came from
            best_row_above = -backtrack[curr_row, curr_col] - 1
            curr_row = best_row_above
            curr_col -= 1
    
    # Convert from column-to-row to row-to-columns mapping
    row_to_cols = {}
    for col, row in col_to_row.items():
        if row not in row_to_cols:
            row_to_cols[row] = []
        row_to_cols[row].append(col)
    
    # Sort the column lists for each row
    for row in row_to_cols:
        row_to_cols[row].sort()
    
    # Visualize the DTW path if requested
    if visualize:
        fig = visualize_dtw_path(score_array, path_coordinates, row_to_cols, total_score, save_path)
        return row_to_cols, total_score, fig
    
    return row_to_cols, total_score


def visualize_dtw_path(score_array, path_coordinates, row_to_cols, total_score, save_path=None):
    """
    Visualize the DTW optimal path on a grid with the score matrix as background.
    
    Args:
        score_array: The original score matrix
        path_coordinates: List of (row, col) tuples representing the path
        row_to_cols: The mapping from rows to columns
        total_score: The total score of the mapping
        save_path: Path to save the visualization
        
    Returns:
        The matplotlib figure
    """
    rows, cols = score_array.shape
    
    # Create figure and axes
    fig, ax = plt.subplots(figsize=(12, 10))
    
    # Plot the score matrix as a heatmap
    im = ax.imshow(score_array, cmap='viridis', aspect='auto', origin='lower')
    plt.colorbar(im, ax=ax, label='Score')
    
    # Draw grid lines
    for i in range(rows + 1):
        ax.axhline(i - 0.5, color='gray', linestyle='-', alpha=0.3)
    for j in range(cols + 1):
        ax.axvline(j - 0.5, color='gray', linestyle='-', alpha=0.3)
    
    # Plot the path
    path_x = [col for _, col in path_coordinates]
    path_y = [row for row, _ in path_coordinates]
    ax.plot(path_x, path_y, 'r-', linewidth=2.5, label='Optimal Path')
    
    # Plot the start and end points
    if path_coordinates:
        ax.plot(path_coordinates[-1][1], path_coordinates[-1][0], 'ro', markersize=10, label='Start')
        ax.plot(path_coordinates[0][1], path_coordinates[0][0], 'rx', markersize=10, label='End')
    
    # Highlight cells that are part of the alignment
    for row, cols_list in row_to_cols.items():
        for col in cols_list:
            rect = patches.Rectangle((col - 0.5, row - 0.5), 1, 1, linewidth=2, edgecolor='red', facecolor='none')
            ax.add_patch(rect)
    
    # Add labels and title
    ax.set_xlabel('Columns (Large Model Layers)')
    ax.set_ylabel('Rows (Small Model Layers)')
    ax.set_title(f'Dynamic Time Warping Alignment\nTotal Score: {total_score:.4f}')
    
    # Add tick labels
    ax.set_xticks(np.arange(cols))
    ax.set_yticks(np.arange(rows))
    ax.set_xticklabels([f'L{j}' for j in range(cols)])
    ax.set_yticklabels([f'S{i}' for i in range(rows)])
    
    plt.legend()
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300)
    
    return fig


def modified_dtw_mapping(score_array):
    """
    Perform dynamic time warping with the constraint that each column must be
    mapped to exactly one row, maximizing the total score. Each row can be mapped
    to multiple columns.
    
    Args:
        score_array: 2D numpy array where score_array[i,j] is the score of matching
                    row i to column j
    
    Returns:
        Dictionary mapping row indices to lists of their corresponding column indices
    """
    rows, cols = score_array.shape
    
    # Check if we have enough rows to map to all columns
    if rows < 1:
        raise ValueError("Score array must have at least one row")
    
    # For each column, find the row with the maximum score
    # This ensures each column is mapped to exactly one row
    max_row_indices = np.argmax(score_array, axis=0)
    max_scores = np.array([score_array[max_row_indices[j], j] for j in range(cols)])
    total_score = np.sum(max_scores)
    # Create the mapping from rows to columns
    mapping = {}
    
    # Iterate through each column and its best row match
    for col, row in enumerate(max_row_indices):
        # Add this column to the row's mapping
        if row not in mapping:
            mapping[row] = []
        mapping[row].append(col)
    
    return mapping, total_score

# Function to get attention from a single forward pass (not generate)
def get_model_attention(model, tokenizer, text, return_full_attention=False):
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
    if return_full_attention:
        return avg_attention_per_layer, tokens, attention_matrices
    return avg_attention_per_layer, tokens

# Function to calculate Jaccard similarity using top-p sampling for the second model
def calculate_jaccard_similarity(small_model_attn, large_model_attn, p_value1, p_value2, return_jacard_metadata=False, return_intersection=False, return_prob=False):
    """
    Calculate Jaccard similarity between attention maps of two models.
    
    Args:
        small_model_attn: List of attention matrices for each layer of the small model
        large_model_attn: List of attention matrices for each layer of the large model
        p_value1: Top-p value (0-1) for sampling the small model's attention values
        p_value2: Top-p value (0-1) for sampling the large model's attention values
        return_jacard_metadata: Whether to return additional metadata
        return_intersection: Whether to return intersection values
        return_prob: Whether to return probability values
        
    Returns:
        jaccard_matrix: Matrix of Jaccard similarities between layers
        num_small_layers: Number of layers in the small model
        num_large_layers: Number of layers in the large model
        (optional) num_small: Number of elements in small model selections
        (optional) num_large: Number of elements in large model selections
        (optional) intersection_arr: Intersection sizes between selections
        (optional) prob_arr: Probability values for selected indices
    """
    num_small_layers = len(small_model_attn)
    num_large_layers = len(large_model_attn)
    
    # Initialize Jaccard similarity matrix
    jaccard_matrix = np.zeros((num_small_layers, num_large_layers))
    num_small = np.zeros((num_small_layers, num_large_layers))
    num_large = np.zeros((num_small_layers, num_large_layers))
    intersection_arr = np.zeros((num_small_layers, num_large_layers))
    prob_arr = np.zeros((num_small_layers, num_large_layers))
    
    # For each pair of layers, calculate Jaccard similarity
    for i, small_layer_attn in enumerate(small_model_attn):
        # Get indices where small model attention exceeds thresh1
        small_layer_attn = small_layer_attn[SEQ_LENGTH].squeeze()
        flat_attn = small_layer_attn.flatten()
        # Sort values in descending order
        sorted_indices = np.argsort(-flat_attn)
        sorted_attn = flat_attn[sorted_indices]
        # Calculate cumulative probability
        cumulative_prob = np.cumsum(sorted_attn) / np.sum(sorted_attn)
        # Find the cutoff index where cumulative probability exceeds p_value
        cutoff_idx = np.searchsorted(cumulative_prob, p_value1)
        # Get the selected indices
        selected_flat_indices = sorted_indices[:cutoff_idx + 1]
        small_indices = set(selected_flat_indices)
        small_selected_flat_indices = selected_flat_indices
        for j, large_layer_attn in enumerate(large_model_attn):
            # Handle different matrix sizes
            large_layer_attn = large_layer_attn[SEQ_LENGTH].squeeze()
            prob_arr[i, j] = large_layer_attn[small_selected_flat_indices].sum()
            if small_layer_attn.shape != large_layer_attn.shape:
                raise Exception(f"Layer size mismatch: {small_layer_attn.shape} vs {large_layer_attn.shape}")
            
            # Apply top-p sampling for large model
            # Flatten the attention matrix
            
            flat_attn = large_layer_attn.flatten()
            # Sort values in descending order
            sorted_indices = np.argsort(-flat_attn)
            sorted_attn = flat_attn[sorted_indices]
            # Calculate cumulative probability
            cumulative_prob = np.cumsum(sorted_attn) / np.sum(sorted_attn)
            # Find the cutoff index where cumulative probability exceeds p_value
            cutoff_idx = np.searchsorted(cumulative_prob, p_value2)
            # Get the selected indices
            selected_flat_indices = sorted_indices[:cutoff_idx + 1]
            large_indices = set(selected_flat_indices)

            # Calculate Jaccard similarity
            intersection = len(small_indices.intersection(large_indices))
            union = len(small_indices.union(large_indices))
            # Handle empty union case
            num_small[i, j] = len(small_indices)
            num_large[i, j] = len(large_indices)
            intersection_arr[i, j] = intersection
            # Avoid division by zero
            if union == 0:
                jaccard_matrix[i, j] = 1.0 if intersection == 0 else 0.0
                
            else:
                jaccard_matrix[i, j] = intersection / union
    
    # Handle different return formats based on flags
    if return_jacard_metadata:
        if return_intersection and return_prob:
            return jaccard_matrix, num_small_layers, num_large_layers, num_small, num_large, intersection_arr, prob_arr
        elif return_intersection:
            return jaccard_matrix, num_small_layers, num_large_layers, num_small, num_large, intersection_arr
        elif return_prob:
            return jaccard_matrix, num_small_layers, num_large_layers, num_small, num_large, prob_arr
        return jaccard_matrix, num_small_layers, num_large_layers
    
    if return_intersection and return_prob:
        return jaccard_matrix, num_small_layers, num_large_layers, intersection_arr, prob_arr
    elif return_intersection:
        return jaccard_matrix, num_small_layers, num_large_layers, intersection_arr
    elif return_prob:
        return jaccard_matrix, num_small_layers, num_large_layers, prob_arr
    
    return jaccard_matrix, num_small_layers, num_large_layers


def calculate_lcs(small_model_attn, large_model_attn, top_p=0.95, alpha=2.0):
    """
    Calculate Layer Compatibility Score (LCS) between attention distributions of two models.
    
    The LCS is calculated as follows:
    1. Take tokens that form top_p nucleus in small_model_attn
    2. Use those tokens to sum up attention weights in large_model_attn
    3. Raise the sum to power 1/alpha (numerator)
    4. Denominator is number of tokens selected by small model divided by total number of tokens
    
    Args:
        small_model_attn: List of attention matrices for each layer of the small model
        large_model_attn: List of attention matrices for each layer of the large model
        top_p: Top-p value (0-1) for nucleus sampling from small model attention (default: 0.95)
        alpha: Power parameter for the numerator calculation (default: 2.0)
        
    Returns:
        lcs_matrix: Matrix of LCS scores between layers
        num_small_layers: Number of layers in the small model
        num_large_layers: Number of layers in the large model
    """
    num_small_layers = len(small_model_attn)
    num_large_layers = len(large_model_attn)
    
    # Initialize LCS matrix
    lcs_matrix = np.zeros((num_small_layers, num_large_layers))
    
    # For each pair of layers, calculate LCS
    for i, small_layer_attn in enumerate(small_model_attn):
        # Get attention distribution for the last token
        small_layer_attn = small_layer_attn[SEQ_LENGTH].squeeze()
        small_dist = small_layer_attn.flatten()
        
        # Normalize to create probability distribution
        small_dist = small_dist / np.sum(small_dist)
        
        # Sort values in descending order for top-p sampling
        sorted_indices = np.argsort(-small_dist)
        sorted_attn = small_dist[sorted_indices]
        
        # Calculate cumulative probability
        cumulative_prob = np.cumsum(sorted_attn)
        
        # Find the cutoff index where cumulative probability exceeds top_p
        cutoff_idx = np.searchsorted(cumulative_prob, top_p)
        
        # Get the selected indices (nucleus tokens)
        selected_indices = sorted_indices[:cutoff_idx + 1]
        num_selected_tokens = len(selected_indices)
        total_tokens = len(small_dist)
        
        for j, large_layer_attn in enumerate(large_model_attn):
            large_layer_attn = large_layer_attn[SEQ_LENGTH].squeeze()
            large_dist = large_layer_attn.flatten()
            
            # Normalize to create probability distribution
            large_dist = large_dist / np.sum(large_dist)
            
            # Sum up attention weights in large model using the selected tokens from small model
            attention_sum = np.sum(large_dist[selected_indices])
            
            # Calculate numerator: (attention_sum)^(1/alpha)
            numerator = attention_sum ** (1.0 / alpha)
            
            # Calculate denominator: num_selected_tokens / total_tokens
            denominator = num_selected_tokens / total_tokens
            
            # Calculate LCS score
            if denominator > 0:
                lcs_matrix[i, j] = numerator / denominator
            else:
                lcs_matrix[i, j] = 0.0
    
    return lcs_matrix, num_small_layers, num_large_layers


# Function to visualize Jaccard similarity matrix
def visualize_jaccard_similarity(jaccard_matrix, num_small_layers, num_large_layers, text, 
                                thresh1, thresh2, save_path=None):
    """
    Visualize Jaccard similarity matrix between layers of two models.
    """
    plt.figure(figsize=(12, 10))
    
    # Create heatmap
    sns.heatmap(
        jaccard_matrix,
        annot=True,
        fmt=".2f",
        cmap="viridis",
        xticklabels=[f"Layer {j}" for j in range(num_large_layers)],
        yticklabels=[f"Layer {i}" for i in range(num_small_layers)]
    )
    
    plt.title(f"Jaccard Similarity (thresholds: {thresh1:.2f}, {thresh2:.2f}) for:\n\"{text}\"")
    plt.xlabel("Llama-2-7b Layers")
    plt.ylabel("OPT-125m Layers")
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path)
        
    return plt.gcf()


# Function to find optimal thresholds with highest average Jaccard similarity
def find_optimal_thresholds(small_model_attn, large_model_attn, len_tokens, p_thresholds, nucleus_thresholds):
    """
    Find threshold pair that maximizes average Jaccard similarity.
    """
    # Store results
    results = []
    
    # Test all threshold combinations
    for thresh1 in p_thresholds:
        for thresh2 in nucleus_thresholds:
            jaccard_matrix, _, _, num_small, num_large, intersection, prob_arr = calculate_jaccard_similarity(
                small_model_attn, large_model_attn, thresh1, thresh2, return_jacard_metadata=True, return_intersection=True, return_prob=True
            )
            
            # Calculate average Jaccard similarity (ignoring NaN values)
            avg_jaccard = np.nanmean(np.max(jaccard_matrix, axis=1))
            avg_fraction_of_large = np.nanmean(np.max(intersection/num_large, axis=1))
            
            results.append({
                'thresh_small': thresh1,
                'thresh_large': thresh2,
                'avg_jaccard': avg_jaccard,
                "avg_fraction_of_large" : avg_fraction_of_large
            })
    
    # Convert to DataFrame and find optimal thresholds
    results_df = pd.DataFrame(results)
    optimal_row = results_df.loc[results_df['avg_jaccard'].idxmax()]
    
    return optimal_row['thresh_small'], optimal_row['thresh_large'], optimal_row['avg_jaccard'], optimal_row['avg_fraction_of_large']


def visualize_kl_divergence(kl_matrix, num_small_layers, num_large_layers, text, save_path=None):
    """
    Visualize KL divergence matrix between layers of two models.
    """
    plt.figure(figsize=(12, 10))
    
    # Create heatmap
    sns.heatmap(
        kl_matrix,
        annot=True,
        fmt=".6f",
        cmap="viridis",
        xticklabels=[f"Layer {j}" for j in range(num_large_layers)],
        yticklabels=[f"Layer {i}" for i in range(num_small_layers)]
    )
    
    plt.title(f"KL Divergence Matrix for:\n\"{text}\"")
    plt.xlabel("Large Model Layers")
    plt.ylabel("Small Model Layers")
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path)
        
    return plt.gcf()


def visualize_lcs_matrix(lcs_matrix, num_small_layers, num_large_layers, text, top_p, alpha, save_path=None):
    """
    Visualize LCS matrix between layers of two models.
    """
    plt.figure(figsize=(12, 10))
    
    # Create heatmap
    sns.heatmap(
        lcs_matrix,
        annot=True,
        fmt=".4f",
        cmap="viridis",
        xticklabels=[f"Layer {j}" for j in range(num_large_layers)],
        yticklabels=[f"Layer {i}" for i in range(num_small_layers)]
    )
    
    plt.title(f"Layer Compatibility Score (LCS) Matrix for:\n\"{text}\"\n(top_p={top_p}, α={alpha})")
    plt.xlabel("Large Model Layers")
    plt.ylabel("Small Model Layers")
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path)
        
    return plt.gcf()


def visualize_aggregated_kl_divergence_with_mapping(kl_matrix, mapping, save_path=None):
    """
    Visualize aggregated KL divergence matrix with mapping shown as red boxes.
    
    Args:
        kl_matrix: Aggregated KL divergence matrix
        mapping: Dictionary mapping small model layers to large model layers
        save_path: Path to save the visualization
    """
    num_small_layers, num_large_layers = kl_matrix.shape
    
    # Create figure and axes
    fig, ax = plt.subplots(figsize=(12, 10))
    
    # Plot the KL divergence matrix as a heatmap
    im = ax.imshow(kl_matrix, cmap='viridis', aspect='auto', origin='lower')
    plt.colorbar(im, ax=ax, label='KL Divergence')
    
    # Draw grid lines
    for i in range(num_small_layers + 1):
        ax.axhline(i - 0.5, color='gray', linestyle='-', alpha=0.3)
    for j in range(num_large_layers + 1):
        ax.axvline(j - 0.5, color='gray', linestyle='-', alpha=0.3)
    
    # Highlight cells that are part of the mapping with red boxes
    for small_layer, large_layers in mapping.items():
        for large_layer in large_layers:
            rect = patches.Rectangle((large_layer - 0.5, small_layer - 0.5), 1, 1, 
                                   linewidth=2, edgecolor='red', facecolor='none')
            ax.add_patch(rect)
    
    # Add labels and title
    ax.set_xlabel('Large Model Layers')
    ax.set_ylabel('Small Model Layers')
    ax.set_title(f'Aggregated KL Divergence Matrix with Optimal Mapping\n(Red boxes show selected mappings)')
    
    # Add tick labels
    ax.set_xticks(np.arange(num_large_layers))
    ax.set_yticks(np.arange(num_small_layers))
    ax.set_xticklabels([f'L{j}' for j in range(num_large_layers)])
    ax.set_yticklabels([f'S{i}' for i in range(num_small_layers)])
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300)
    
    return fig


# Main function to run the analysis
def main():
    # Parse command line arguments
    args = parse_arguments()
    
    # Set global variables based on arguments
    global SEQ_LENGTH, COMPUTE_WEIGHT, dataset_id, device, SAVE_DIR
    SEQ_LENGTH = args.seq_length
    COMPUTE_WEIGHT = args.compute_weight
    dataset_id = args.dataset_id
    
    # Check for CUDA availability
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    # Create output directory
    SAVE_DIR = create_output_directory(args)
    
    # Load the dataset
    # Handle both dataset_id format and full dataset path
    if args.dataset_id == "emozilla/pg19-test":
        dataset_name = "emozilla/pg19-test"
    elif args.dataset_id == "wikitext":
        dataset_name = "wikitext-103-raw-v1"
    else:
        dataset_name = args.dataset_id
    
    texts = load_text_dataset(dataset_name=dataset_name, num_samples=args.num_samples)
    
    # Load models and tokenizers
    small_model, small_tokenizer = load_model_and_tokenizer(args.small_model_id)
    large_model, large_tokenizer = load_model_and_tokenizer(args.large_model_id)
    
    print(f"Loaded both models. Starting analysis on {len(texts)} text samples...")
    print(f"Mapping method: {args.mapping_method}")
    print(f"Cost method: {args.cost_method}")
    if args.mapping_method == 'argmax':
        print(f"Note: Using argmax mapping - each large model layer will be mapped to its best matching small model layer")
        
    score_arr = []
    
    # Open a file to write summary results
    with open(f"{SAVE_DIR}/analysis_results.txt", "w") as f:
        f.write("Layer Mapping Analysis Results\n")
        f.write("============================\n\n")
        f.write(f"Mapping Method: {args.mapping_method}\n")
        f.write(f"Cost Method: {args.cost_method}\n")
        if args.cost_method == 'lcs':
            f.write(f"LCS Top-p: {args.lcs_top_p}\n")
            f.write(f"LCS Alpha: {args.lcs_alpha}\n")
        f.write(f"Small Model: {args.small_model_id}\n")
        f.write(f"Large Model: {args.large_model_id}\n")
        f.write(f"Dataset: {args.dataset_id}\n")
        f.write(f"Sequence Length: {args.seq_length}\n")
        f.write(f"Compute Weight: {args.compute_weight}\n\n")
        
        # Process each text and analyze attention
        for text_idx, text in enumerate(texts):
            print(f"\nAnalyzing text {text_idx+1}/{len(texts)}: \"{text}\"")
            f.write(f"Text {text_idx+1}: \"{text}\"\n")
            f.write("-" * 80 + "\n")

            # Get attention from both models
            small_model_attn, small_tokens = get_model_attention(small_model, small_tokenizer, text)
            large_model_attn, large_tokens, large_full_attention = get_model_attention(large_model, large_tokenizer, text, return_full_attention=True)
            assert len(small_tokens) == len(large_tokens), "Token lengths do not match!"
            if len(small_tokens) <= SEQ_LENGTH:
                continue
            
            if args.cost_method == 'default':
                # Find optimal thresholds for default cost method
                optimal_thresh1, optimal_thresh2, max_avg_jaccard, avg_fraction_of_large = find_optimal_thresholds(
                    small_model_attn, large_model_attn, len(small_tokens), args.p_thresholds, args.nucleus_thresholds
                )
                
                # Write optimal thresholds to file
                f.write(f"Optimal thresholds: Small={optimal_thresh1:.6f}, Large={optimal_thresh2:.6f}\n")
                f.write(f"Maximum average Jaccard similarity: {max_avg_jaccard:.4f}\n")
                f.write(f"Average fraction of large model attention: {avg_fraction_of_large:.4f}\n\n")
                
                # Calculate Jaccard similarity with optimal thresholds
                jaccard_matrix, num_small_layers, num_large_layers, num_small, num_large, intersection, prob_arr = calculate_jaccard_similarity(
                    small_model_attn, large_model_attn, optimal_thresh1, optimal_thresh2, return_jacard_metadata=True, return_intersection=True, return_prob=True
                )
                fraction_of_large = intersection/num_large
                compute_cost = num_small/len(small_tokens)
                score_arr.append(fraction_of_large - COMPUTE_WEIGHT * compute_cost)
                
                # Write Jaccard similarity matrix to file
                f.write("Jaccard Similarity Matrix (optimal thresholds):\n")
                for layer_i in range(num_small_layers):
                    f.write(f"Small Layer {layer_i}: ")
                    for j in range(num_large_layers):
                        f.write(f"({jaccard_matrix[layer_i, j]:.4f}, {num_small[layer_i, j]}, {num_large[layer_i, j]}, {intersection[layer_i, j]}, {prob_arr[layer_i, j]}) ")
                    f.write("\n")
                f.write("\n")
                
                # Visualize Jaccard similarity with optimal thresholds
                jaccard_viz = visualize_jaccard_similarity(
                    jaccard_matrix,
                    num_small_layers,
                    num_large_layers,
                    text,
                    optimal_thresh1,
                    optimal_thresh2,
                    save_path=f"{SAVE_DIR}/optimal_jaccard_{text_idx}.png"
                )
                plt.close(jaccard_viz)
                
            elif args.cost_method == 'kl_divergence':  # KL divergence method
                # Calculate KL divergence matrix
                kl_matrix, num_small_layers, num_large_layers = calculate_kl_divergence(
                    small_model_attn, large_model_attn
                )
                
                # For KL divergence, we want to minimize (lower is better)
                # So we'll use the KL divergence directly as our cost
                score_arr.append(kl_matrix)
                
                # Write KL divergence matrix to file
                f.write("KL Divergence Matrix:\n")
                for layer_i in range(num_small_layers):
                    f.write(f"Small Layer {layer_i}: ")
                    for j in range(num_large_layers):
                        f.write(f"{kl_matrix[layer_i, j]:.4f} ")
                    f.write("\n")
                f.write("\n")
                
                # Visualize KL divergence matrix
                kl_viz = visualize_kl_divergence(
                    kl_matrix,
                    num_small_layers,
                    num_large_layers,
                    text,
                    save_path=f"{SAVE_DIR}/kl_divergence_{text_idx}.png"
                )
                plt.close(kl_viz)
            elif args.cost_method == 'lcs':  # LCS method
                # Calculate LCS matrix
                lcs_matrix, num_small_layers, num_large_layers = calculate_lcs(
                    small_model_attn, large_model_attn, args.lcs_top_p, args.lcs_alpha
                )
                
                # For LCS, we want to maximize (higher is better)
                # So we'll use the LCS directly as our score
                score_arr.append(lcs_matrix)
                
                # Write LCS matrix to file
                f.write(f"Layer Compatibility Score (LCS) Matrix (top_p={args.lcs_top_p}, α={args.lcs_alpha}):\n")
                for layer_i in range(num_small_layers):
                    f.write(f"Small Layer {layer_i}: ")
                    for j in range(num_large_layers):
                        f.write(f"{lcs_matrix[layer_i, j]:.4f} ")
                    f.write("\n")
                f.write("\n")
                
                # Visualize LCS matrix
                lcs_viz = visualize_lcs_matrix(
                    lcs_matrix,
                    num_small_layers,
                    num_large_layers,
                    text,
                    args.lcs_top_p,
                    args.lcs_alpha,
                    save_path=f"{SAVE_DIR}/lcs_matrix_{text_idx}.png"
                )
                plt.close(lcs_viz)
            else:
                raise ValueError(f"Invalid cost method: {args.cost_method}")

            # Additional analysis: find layers with highest similarity/lowest KL/highest LCS
            if args.cost_method == 'default':
                max_similarity = np.nanmax(jaccard_matrix)
                max_indices = np.where(jaccard_matrix == max_similarity)
                small_layer_idx = max_indices[0][0]
                large_layer_idx = max_indices[1][0]
                
                f.write(f"Highest Jaccard similarity: {max_similarity:.4f}\n")
                f.write(f"Between Small Layer {small_layer_idx} and Large Layer {large_layer_idx}\n\n")
            elif args.cost_method == 'kl_divergence':
                min_kl = np.nanmin(kl_matrix)
                min_indices = np.where(kl_matrix == min_kl)
                small_layer_idx = min_indices[0][0]
                large_layer_idx = min_indices[1][0]
                
                f.write(f"Lowest KL divergence: {min_kl:.6f}\n")
                f.write(f"Between Small Layer {small_layer_idx} and Large Layer {large_layer_idx}\n\n")
            elif args.cost_method == 'lcs':
                max_lcs = np.nanmax(lcs_matrix)
                max_indices = np.where(lcs_matrix == max_lcs)
                small_layer_idx = max_indices[0][0]
                large_layer_idx = max_indices[1][0]
                
                f.write(f"Highest LCS score: {max_lcs:.4f}\n")
                f.write(f"Between Small Layer {small_layer_idx} and Large Layer {large_layer_idx}\n\n")
            
            f.write("=" * 80 + "\n\n")
            
    # Average the scores across all texts
    score_arr = np.array(score_arr).mean(axis=0)
    
    # Find the best layer mapping based on method
    if args.mapping_method == 'monotonic':
        # For KL divergence, we want to minimize; for default and LCS, we want to maximize
        maximize = (args.cost_method != 'kl_divergence')  # True for default and LCS, False for KL divergence
        best_mapping, best_score, fig = monotonic_dtw_mapping(
            score_arr, visualize=True, save_path=f"{SAVE_DIR}/monotonic_dtw_path.png", maximize=maximize
        )
        mapping_name = "monotonic_dtw"
    elif args.mapping_method == 'argmax':  # argmax
        # For KL divergence, we want to minimize; for default and LCS, we want to maximize
        maximize = (args.cost_method != 'kl_divergence')  # True for default and LCS, False for KL divergence
        best_mapping, best_score = argmax_mapping(score_arr, maximize=maximize)
        mapping_name = "argmax"
    else:
        raise ValueError(f"Invalid mapping method: {args.mapping_method}")
    
    # Save the best mapping as a JSON file
    # Convert all numpy types to native Python types for JSON serialization
    best_mapping_json = {}
    for key, val in best_mapping.items():
        # Convert key to native Python int
        py_key = int(key.item()) if hasattr(key, 'item') else int(key)
        # Convert values to native Python ints
        py_val = [int(v) if hasattr(v, 'item') else int(v) for v in val]
        best_mapping_json[py_key] = py_val
    
    with open(f"{SAVE_DIR}/{mapping_name}_best_mapping.json", "w") as json_file:
        json.dump(best_mapping_json, json_file, indent=4)
    
    # Create aggregated visualization with mapping for KL divergence and LCS methods
    if args.cost_method == 'kl_divergence':
        # Create aggregated visualization showing the mapping
        agg_viz = visualize_aggregated_kl_divergence_with_mapping(
            score_arr, best_mapping,
            save_path=f"{SAVE_DIR}/aggregated_kl_divergence_with_mapping.png"
        )
        plt.close(agg_viz)
    elif args.cost_method == 'lcs':
        # Create aggregated visualization showing the mapping for LCS
        agg_viz = visualize_aggregated_kl_divergence_with_mapping(
            score_arr, best_mapping,
            save_path=f"{SAVE_DIR}/aggregated_lcs_with_mapping.png"
        )
        plt.close(agg_viz)
    
    # Write mapping results to file
    with open(f"{SAVE_DIR}/best_mapping.txt", "w") as f:
        f.write(f"Best Layer Mapping ({args.mapping_method.upper()}):\n")
        
        # Verify that all large model layers are mapped
        all_mapped_layers = set()
        for key, val in best_mapping.items():
            py_key = int(key.item()) if hasattr(key, 'item') else int(key)
            py_val = [int(v) if hasattr(v, 'item') else int(v) for v in val]
            all_mapped_layers.update(py_val)
            f.write(f"Small Layer {py_key}: Mapped to Large Layers {py_val}\n")
        
        # Check if all large model layers are mapped
        total_large_layers = score_arr.shape[1]
        unmapped_layers = set(range(total_large_layers)) - all_mapped_layers
        
        f.write(f"\nMapping Coverage:\n")
        f.write(f"Total Large Model Layers: {total_large_layers}\n")
        f.write(f"Mapped Large Model Layers: {len(all_mapped_layers)}\n")
        f.write(f"Unmapped Large Model Layers: {list(unmapped_layers) if unmapped_layers else 'None'}\n")
        
        # Add reverse mapping information
        reverse_mapping = create_reverse_mapping(best_mapping, total_large_layers)
        f.write(f"\nReverse Mapping (Large Model Layers -> Small Model Layers):\n")
        for large_layer, small_layers in reverse_mapping.items():
            if small_layers:
                f.write(f"Large Layer {large_layer}: Mapped from Small Layers {small_layers}\n")
            else:
                f.write(f"Large Layer {large_layer}: UNMAPPED\n")
        
        f.write(f"\nBest Score: {best_score:.4f}\n")
        f.write("=" * 80 + "\n")
        f.write("Score Array:\n")
        
        # Create column headers
        precision = 4
        rows, cols = score_arr.shape
        # Create column headers
        col_width = precision + 6  # Width for each number (+6 for sign, decimal point, and spaces)
        header = "      "  # Space for row indices
        for j in range(cols):
            header += f"Col {j}".ljust(col_width)
        f.write(header + "\n")
        f.write("-" * len(header) + "\n")
        
        # Format each row
        for i in range(rows):
            row_str = f"Row {i}".ljust(6)
            for j in range(cols):
                # Format each number with fixed precision and width
                cell_value = f"{score_arr[i, j]:.{precision}f}"
                row_str += cell_value.rjust(col_width)
            f.write(row_str + "\n")
        f.write("\n")
        
    # Clean up to free memory
    del small_model
    del large_model
    torch.cuda.empty_cache()
    
    print("\nLayer mapping analysis complete.")
    
    # Print mapping coverage information
    if args.cost_method in ['kl_divergence', 'lcs']:
        all_mapped_layers = set()
        for key, val in best_mapping.items():
            py_key = int(key.item()) if hasattr(key, 'item') else int(key)
            py_val = [int(v) if hasattr(v, 'item') else int(v) for v in val]
            all_mapped_layers.update(py_val)
        
        total_large_layers = score_arr.shape[1]
        unmapped_layers = set(range(total_large_layers)) - all_mapped_layers
        
        print(f"\nMapping Coverage:")
        print(f"Total Large Model Layers: {total_large_layers}")
        print(f"Mapped Large Model Layers: {len(all_mapped_layers)}")
        print(f"Unmapped Large Model Layers: {list(unmapped_layers) if unmapped_layers else 'None'}")
        
        # Print reverse mapping
        reverse_mapping = create_reverse_mapping(best_mapping, total_large_layers)
        print(f"\nReverse Mapping (Large Model Layers -> Small Model Layers):")
        for large_layer, small_layers in reverse_mapping.items():
            if small_layers:
                print(f"  Large Layer {large_layer}: Mapped from Small Model Layers {small_layers}")
            else:
                print(f"  Large Layer {large_layer}: UNMAPPED")
    
    print(f"\nResults saved to '{SAVE_DIR}/' directory.")
    print(f"Summary results written to '{SAVE_DIR}/analysis_results.txt'.")


if __name__ == "__main__":
    main()