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


# small_model_id = "JackFram/llama-160m"
large_model_id = "meta-llama/Llama-2-7b-hf"
small_model_id = "TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T"
# large_model_id = "lmsys/longchat-7b-v1.5-32k"
# small_model_id = "facebook/opt-350m"
# large_model_id = "facebook/opt-6.7b"
dataset_id = "wikitext"
SAVE_DIR = f"attention_efficient_mapping_{dataset_id}_{small_model_id.split('/')[-1]}_{large_model_id.split('/')[-1]}"
COMPUTE_WEIGHT = 1.0
# Create output directory for visualizations
os.makedirs(f"{SAVE_DIR}", exist_ok=True)

# Check for CUDA availability
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

SEQ_LENGTH = 512 

# Load a small text dataset
def load_text_dataset(num_samples=5):
    # Option 1: Use HuggingFace dataset
    dataset = load_dataset(dataset_id, "wikitext-103-raw-v1", split="train")
    # Extract just the text portion and take a small sample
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



def monotonic_dtw_mapping(score_array, visualize=False, save_path=None):
    """
    Perform dynamic time warping with monotonicity constraint and visualize the optimal path.
    
    Args:
        score_array: 2D numpy array where score_array[i,j] is the score of matching
                   row i to column j
        visualize: Boolean flag to enable visualization
        save_path: Path to save the visualization if needed
    
    Returns:
        Tuple containing:
        - Dictionary mapping row indices to lists of their corresponding column indices
        - Total score of the mapping
        - If visualize=True, also returns the matplotlib figure
    """
    rows, cols = score_array.shape
    
    if rows < 1 or cols < 1:
        raise ValueError("Score array must have at least one row and one column")
    
    # We want to maximize score, but traditional DTW minimizes distance
    # So we'll negate the scores to convert to a minimization problem
    # (We'll negate the final result to get back to the correct score)
    distance_array = -score_array
    
    # Initialize the dynamic programming table
    # dp[i,j] = minimum total distance for aligning sequences up to i,j
    dp = np.full((rows + 1, cols + 1), np.inf)
    dp[0, 0] = 0  # Base case: empty sequences
    
    # Initialize backtracking table
    # For each cell (i,j), store which previous cell was used (0: diagonal, 1: left)
    backtrack = np.zeros((rows + 1, cols + 1), dtype=int)
    
    # Fill the dp table
    for i in range(1, rows + 1):
        for j in range(1, cols + 1):
            cost = distance_array[i-1, j-1]
            
            # Consider two options:
            # 1. Coming from diagonal (i-1, j-1) -> means we match row i-1 to col j-1
            diag = dp[i-1, j-1] + cost
            
            # 2. Coming from left (i, j-1) -> means we match row i to col j-1
            left = dp[i, j-1] + cost
            
            # Choose the minimum
            if diag <= left:
                dp[i, j] = diag
                backtrack[i, j] = 0  # Diagonal
            else:
                dp[i, j] = left
                backtrack[i, j] = 1  # Left
                
    # Find minimum cost in the last column
    min_idx = np.argmin(dp[1:, cols]) + 1
    total_distance = dp[min_idx, cols]
    total_score = -total_distance  # Convert back to score
    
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
        else:  # Left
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

# Function to calculate Jaccard similarity between thresholded attention maps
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
        return jaccard_matrix, num_small_layers, num_large_layers, num_small, num_large
    
    if return_intersection and return_prob:
        return jaccard_matrix, num_small_layers, num_large_layers, intersection_arr, prob_arr
    elif return_intersection:
        return jaccard_matrix, num_small_layers, num_large_layers, intersection_arr
    elif return_prob:
        return jaccard_matrix, num_small_layers, num_large_layers, prob_arr
    
    return jaccard_matrix, num_small_layers, num_large_layers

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
def find_optimal_thresholds(small_model_attn, large_model_attn, len_tokens):
    """
    Find threshold pair that maximizes average Jaccard similarity.
    """
    # Define threshold ranges to test
    
    # p_thresholds = [1/(3*len_tokens), 1/(2*len_tokens), 1/len_tokens, 2/len_tokens, 3/len_tokens]
    p_thresholds = [0.8, 0.85, 0.9]
    nucleus_thresholds = [0.85,0.9]
    # nucleus_thresholds = [0.85]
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

# Main function to run the analysis
def main():

    # Load the dataset
    texts = load_text_dataset(num_samples=20)
    
    # Load models and tokenizers
    small_model, small_tokenizer = load_model_and_tokenizer(small_model_id)
    large_model, large_tokenizer = load_model_and_tokenizer(large_model_id)
    
    print(f"Loaded both models. Starting Jaccard similarity analysis on {len(texts)} text samples...")
        
    score_arr = []
    
    # Open a file to write summary results
    with open(f"{SAVE_DIR}/jaccard_similarity_results.txt", "w") as f:
        f.write("Jaccard Similarity Analysis Results\n")
        f.write("==================================\n\n")
        
        # Process each text and analyze attention
        for i, text in enumerate(texts):
            print(f"\nAnalyzing text {i+1}/{len(texts)}: \"{text}\"")
            f.write(f"Text {i+1}: \"{text}\"\n")
            f.write("-" * 80 + "\n")

            # Get attention from both models
            small_model_attn, small_tokens = get_model_attention(small_model, small_tokenizer, text)
            large_model_attn, large_tokens, large_full_attention = get_model_attention(large_model, large_tokenizer, text, return_full_attention=True)
            assert len(small_tokens) == len(large_tokens), "Token lengths do not match!"
            if len(small_tokens) <= SEQ_LENGTH:
                continue
            # Find optimal thresholds
            optimal_thresh1, optimal_thresh2, max_avg_jaccard, avg_fraction_of_large = find_optimal_thresholds(
                small_model_attn, large_model_attn, len(small_tokens)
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
            for i in range(num_small_layers):
                f.write(f"Small Layer {i}: ")
                for j in range(num_large_layers):
                    f.write(f"({jaccard_matrix[i, j]:.4f}, {num_small[i, j]}, {num_large[i, j]}, {intersection[i, j]}, {prob_arr[i, j]}) ")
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
                save_path=f"{SAVE_DIR}/optimal_jaccard_{i}.png"
            )
            plt.close(jaccard_viz)
            
            
            # Additional analysis: find layers with highest similarity
            max_similarity = np.nanmax(jaccard_matrix)
            max_indices = np.where(jaccard_matrix == max_similarity)
            small_layer_idx = max_indices[0][0]
            large_layer_idx = max_indices[1][0]
            
            f.write(f"Highest Jaccard similarity: {max_similarity:.4f}\n")
            f.write(f"Between Small Layer {small_layer_idx} and Large Layer {large_layer_idx}\n\n")
            
            # breakpoint()
            # Additional analysis: find average similarity per layer
            small_layer_avg = jaccard_matrix[:,0]
            large_layer_avg = jaccard_matrix[0,:]
            
            f.write("Average Jaccard similarity per Small Layer:\n")
            for i, avg in enumerate(small_layer_avg):
                f.write(f"Layer {i}: {avg:.4f}\n")
            f.write("\n")
            
            f.write("Average Jaccard similarity per Large Layer:\n")
            for i, avg in enumerate(large_layer_avg):
                f.write(f"Layer {i}: {avg:.4f}\n")
            f.write("\n")
            
            f.write("=" * 80 + "\n\n")
            
    score_arr = np.array(score_arr).mean(axis=0)
    # Find the best layer mapping
    best_mapping_argmax, best_score_argmax = modified_dtw_mapping(score_arr)

    # Find the best layer mapping
    best_mapping_monotonic, best_score_monotonic, fig = monotonic_dtw_mapping(score_arr, visualize=True, save_path=f"{SAVE_DIR}/monotonic_dtw_path.png")

    # Save the monotonic best mapping as a JSON file
    monotonic_best_mapping_json = {key.item(): val for key, val in best_mapping_monotonic.items()}
    with open(f"{SAVE_DIR}/monotonic_best_mapping.json", "w") as json_file:
        json.dump(monotonic_best_mapping_json, json_file, indent=4)
    
    with open(f"{SAVE_DIR}/best_mapping.txt", "w") as f:
        f.write("Best Layer Mapping (Non-monotonic):\n")
        for key, val in best_mapping_argmax.items():
            f.write(f"Small Layer {key.item()}: Mapped to Large Layers {val}\n")
        f.write(f"Best Score: {best_score_argmax:.4f}\n")
        f.write("=" * 80 + "\n")
        f.write("\n\n\n")
        
        f.write("Best Layer Mapping (monotonic):\n")
        for key, val in best_mapping_monotonic.items():
            f.write(f"Small Layer {key.item()}: Mapped to Large Layers {val}\n")
        f.write(f"Best Score: {best_score_monotonic:.4f}\n")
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
    
    print("\nJaccard similarity analysis complete.")
    print(f"Visualizations saved to '{SAVE_DIR}/' directory.")
    print(f"Summary results written to '{SAVE_DIR}/jaccard_similarity_results.txt'.")

if __name__ == "__main__":
    main()