import torch
import numpy as np
import matplotlib.pyplot as plt
from transformers import AutoModelForCausalLM, AutoTokenizer
import pandas as pd
import seaborn as sns
from datasets import load_dataset
import os
import json
from scipy.optimize import linear_sum_assignment
from itertools import combinations

# Model configuration
small_model_id = "JackFram/llama-160m"
large_model_id = "meta-llama/Llama-2-7b-hf"
dataset_id = "wikitext"
SAVE_DIR = f"head_attention_analysis_{dataset_id}_{small_model_id.split('/')[-1]}_{large_model_id.split('/')[-1]}"

# Create output directory
os.makedirs(f"{SAVE_DIR}", exist_ok=True)

# Check for CUDA availability
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

SEQ_LENGTH = 512
NUCLEUS_P = 0.9

def load_text_dataset(num_samples=10):
    """Load text dataset for analysis"""
    dataset = load_dataset(dataset_id, "wikitext-103-raw-v1", split="train")
    texts = dataset.filter(lambda x: len(x["text"].split()) > SEQ_LENGTH)["text"][:num_samples]
    return texts

def load_model_and_tokenizer(model_id):
    """Load model and tokenizer with attention output enabled"""
    print(f"Loading {model_id}...")
    
    if "llama" in model_id.lower():
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        if hasattr(tokenizer, 'use_default_system_prompt'):
            tokenizer.use_default_system_prompt = False
    else:
        tokenizer = AutoTokenizer.from_pretrained(model_id)
    
    dtype = torch.float16 if device == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=dtype,
        device_map="auto",
        output_attentions=True
    )
    
    return model, tokenizer

def get_model_attention_heads(model, tokenizer, text):
    """Get attention from all heads without averaging"""
    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    
    with torch.no_grad():
        outputs = model(**inputs, output_attentions=True)
    
    # Extract attention matrices - keep head dimension
    # outputs.attentions: tuple of (batch_size, num_heads, seq_length, seq_length)
    attention_by_layer_and_head = []
    for layer_attention in outputs.attentions:
        # Remove batch dimension, keep (num_heads, seq_length, seq_length)
        layer_heads = layer_attention.squeeze(0).cpu().numpy()
        attention_by_layer_and_head.append(layer_heads)
    
    tokens = tokenizer.convert_ids_to_tokens(inputs.input_ids[0])
    return attention_by_layer_and_head, tokens

def calculate_head_jaccard_similarity(attention1, attention2, p_value=0.9):
    """
    Calculate Jaccard similarity between two attention heads using nucleus sampling
    
    Args:
        attention1, attention2: 2D attention matrices (seq_length, seq_length)
        p_value: nucleus sampling threshold
    
    Returns:
        jaccard_similarity: float
    """
    if attention1.shape != attention2.shape:
        raise ValueError(f"Attention shapes don't match: {attention1.shape} vs {attention2.shape}")
    
    # Use the last token's attention (like in original script)
    attn1 = attention1[SEQ_LENGTH].flatten()
    attn2 = attention2[SEQ_LENGTH].flatten()
    
    # Apply nucleus sampling to get indices for both attentions
    def get_nucleus_indices(flat_attn, p):
        sorted_indices = np.argsort(-flat_attn)
        sorted_attn = flat_attn[sorted_indices]
        cumulative_prob = np.cumsum(sorted_attn) / np.sum(sorted_attn)
        cutoff_idx = np.searchsorted(cumulative_prob, p)
        return set(sorted_indices[:cutoff_idx + 1])
    
    indices1 = get_nucleus_indices(attn1, p_value)
    indices2 = get_nucleus_indices(attn2, p_value)
    
    # Calculate Jaccard similarity
    intersection = len(indices1.intersection(indices2))
    union = len(indices1.union(indices2))
    
    if union == 0:
        return 1.0 if intersection == 0 else 0.0
    
    return intersection / union

def analyze_within_layer_similarity(attention_heads, layer_idx):
    """
    Analyze similarity between all pairs of heads within a single layer
    
    Args:
        attention_heads: numpy array of shape (num_heads, seq_length, seq_length)
        layer_idx: layer index for logging
    
    Returns:
        dict with max, min, mean, std of similarities
    """
    num_heads = attention_heads.shape[0]
    similarities = []
    
    # Calculate similarity for all pairs of heads
    for i, j in combinations(range(num_heads), 2):
        similarity = calculate_head_jaccard_similarity(
            attention_heads[i], attention_heads[j], NUCLEUS_P
        )
        similarities.append(similarity)
    
    if not similarities:
        return {'max': 0.0, 'min': 0.0, 'mean': 0.0, 'std': 0.0}
    
    return {
        'max': np.max(similarities),
        'min': np.min(similarities),
        'mean': np.mean(similarities),
        'std': np.std(similarities)
    }

def find_optimal_head_mapping(small_heads, large_heads):
    """
    Find optimal mapping between heads of small and large model using Hungarian algorithm
    
    Args:
        small_heads: numpy array (num_small_heads, seq_length, seq_length)
        large_heads: numpy array (num_large_heads, seq_length, seq_length)
    
    Returns:
        mapping: list of tuples (small_head_idx, large_head_idx, similarity)
        total_similarity: sum of similarities for optimal mapping
    """
    num_small_heads = small_heads.shape[0]
    num_large_heads = large_heads.shape[0]
    
    # Create similarity matrix
    similarity_matrix = np.zeros((num_small_heads, num_large_heads))
    
    for i in range(num_small_heads):
        for j in range(num_large_heads):
            similarity_matrix[i, j] = calculate_head_jaccard_similarity(
                small_heads[i], large_heads[j], NUCLEUS_P
            )
    
    # Use Hungarian algorithm to find optimal assignment
    # Note: scipy minimizes, so we use negative similarities
    small_indices, large_indices = linear_sum_assignment(-similarity_matrix)
    
    # Create mapping results
    mapping = []
    total_similarity = 0.0
    
    for s_idx, l_idx in zip(small_indices, large_indices):
        similarity = similarity_matrix[s_idx, l_idx]
        mapping.append((s_idx, l_idx, similarity))
        total_similarity += similarity
    
    return mapping, total_similarity, similarity_matrix

def plot_within_layer_analysis(small_stats, large_stats, save_path):
    """Plot within-layer similarity statistics"""
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
    
    # Extract statistics
    small_layers = list(small_stats.keys())
    large_layers = list(large_stats.keys())
    
    small_max = [small_stats[l]['max'] for l in small_layers]
    small_min = [small_stats[l]['min'] for l in small_layers]
    small_mean = [small_stats[l]['mean'] for l in small_layers]
    small_std = [small_stats[l]['std'] for l in small_layers]
    
    large_max = [large_stats[l]['max'] for l in large_layers]
    large_min = [large_stats[l]['min'] for l in large_layers]
    large_mean = [large_stats[l]['mean'] for l in large_layers]
    large_std = [large_stats[l]['std'] for l in large_layers]
    
    # Plot 1: Max and Min similarities
    ax1.plot(small_layers, small_max, 'b-o', label='Small Model Max', linewidth=2)
    ax1.plot(small_layers, small_min, 'b--s', label='Small Model Min', linewidth=2)
    ax1.fill_between(small_layers, small_min, small_max, alpha=0.2, color='blue')
    ax1.set_xlabel('Layer Index')
    ax1.set_ylabel('Jaccard Similarity')
    ax1.set_title('Small Model: Max/Min Head Similarities Within Layer')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    ax2.plot(large_layers, large_max, 'r-o', label='Large Model Max', linewidth=2)
    ax2.plot(large_layers, large_min, 'r--s', label='Large Model Min', linewidth=2)
    ax2.fill_between(large_layers, large_min, large_max, alpha=0.2, color='red')
    ax2.set_xlabel('Layer Index')
    ax2.set_ylabel('Jaccard Similarity')
    ax2.set_title('Large Model: Max/Min Head Similarities Within Layer')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Plot 3: Mean similarities with error bars
    ax3.errorbar(small_layers, small_mean, yerr=small_std, 
                fmt='b-o', capsize=5, capthick=2, label='Small Model')
    ax3.errorbar(large_layers, large_mean, yerr=large_std, 
                fmt='r-o', capsize=5, capthick=2, label='Large Model')
    ax3.set_xlabel('Layer Index')
    ax3.set_ylabel('Mean Jaccard Similarity')
    ax3.set_title('Mean Head Similarities Within Layer (±1 std)')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # Plot 4: Standard deviation comparison
    ax4.plot(small_layers, small_std, 'b-o', label='Small Model', linewidth=2)
    ax4.plot(large_layers, large_std, 'r-o', label='Large Model', linewidth=2)
    ax4.set_xlabel('Layer Index')
    ax4.set_ylabel('Standard Deviation')
    ax4.set_title('Variability of Head Similarities Within Layer')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    return fig

def plot_head_mapping_analysis(mapping_results, save_path):
    """Plot optimal head mapping results"""
    num_layers = len(mapping_results)
    
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
    
    layers = list(range(num_layers))
    total_similarities = [mapping_results[l]['total_similarity'] for l in layers]
    avg_similarities = [mapping_results[l]['avg_similarity'] for l in layers]
    max_similarities = [mapping_results[l]['max_individual'] for l in layers]
    min_similarities = [mapping_results[l]['min_individual'] for l in layers]
    
    # Plot 1: Total similarity per layer
    ax1.plot(layers, total_similarities, 'g-o', linewidth=2, markersize=6)
    ax1.set_xlabel('Layer Index')
    ax1.set_ylabel('Total Similarity')
    ax1.set_title('Total Head Mapping Similarity by Layer')
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Average similarity per layer
    ax2.plot(layers, avg_similarities, 'purple', marker='s', linewidth=2, markersize=6)
    ax2.set_xlabel('Layer Index')
    ax2.set_ylabel('Average Similarity')
    ax2.set_title('Average Head Mapping Similarity by Layer')
    ax2.grid(True, alpha=0.3)
    
    # Plot 3: Max and Min individual similarities
    ax3.plot(layers, max_similarities, 'orange', marker='^', linewidth=2, 
             markersize=6, label='Max Individual')
    ax3.plot(layers, min_similarities, 'brown', marker='v', linewidth=2, 
             markersize=6, label='Min Individual')
    ax3.fill_between(layers, min_similarities, max_similarities, alpha=0.2, color='orange')
    ax3.set_xlabel('Layer Index')
    ax3.set_ylabel('Similarity')
    ax3.set_title('Range of Individual Head Mapping Similarities')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # Plot 4: Similarity matrix heatmap for a representative layer (middle layer)
    mid_layer = num_layers // 2
    sim_matrix = mapping_results[mid_layer]['similarity_matrix']
    im = ax4.imshow(sim_matrix, cmap='viridis', aspect='auto')
    ax4.set_xlabel('Large Model Heads')
    ax4.set_ylabel('Small Model Heads')
    ax4.set_title(f'Head Similarity Matrix (Layer {mid_layer})')
    plt.colorbar(im, ax=ax4, label='Jaccard Similarity')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    return fig

def main():
    # Load dataset and models
    texts = load_text_dataset(num_samples=15)
    small_model, small_tokenizer = load_model_and_tokenizer(small_model_id)
    large_model, large_tokenizer = load_model_and_tokenizer(large_model_id)
    
    print(f"Starting head-level attention analysis on {len(texts)} text samples...")
    
    # Initialize storage for results
    small_within_layer_stats = {}
    large_within_layer_stats = {}
    head_mapping_results = {}
    
    # Process each text sample
    for text_idx, text in enumerate(texts):
        print(f"\nProcessing text {text_idx + 1}/{len(texts)}")
        
        # Get attention heads from both models
        small_attention, small_tokens = get_model_attention_heads(small_model, small_tokenizer, text)
        large_attention, large_tokens = get_model_attention_heads(large_model, large_tokenizer, text)
        
        # Ensure token lengths match
        if len(small_tokens) != len(large_tokens) or len(small_tokens) <= SEQ_LENGTH:
            print(f"Skipping text {text_idx + 1} due to token length mismatch or insufficient length")
            continue
        
        # Analyze within-layer similarities
        for layer_idx, heads in enumerate(small_attention):
            stats = analyze_within_layer_similarity(heads, layer_idx)
            if layer_idx not in small_within_layer_stats:
                small_within_layer_stats[layer_idx] = []
            small_within_layer_stats[layer_idx].append(stats)
        
        for layer_idx, heads in enumerate(large_attention):
            stats = analyze_within_layer_similarity(heads, layer_idx)
            if layer_idx not in large_within_layer_stats:
                large_within_layer_stats[layer_idx] = []
            large_within_layer_stats[layer_idx].append(stats)
        
        # Analyze head mappings between models (layer by layer)
        min_layers = min(len(small_attention), len(large_attention))
        for layer_idx in range(min_layers):
            mapping, total_sim, sim_matrix = find_optimal_head_mapping(
                small_attention[layer_idx], large_attention[layer_idx]
            )
            
            if layer_idx not in head_mapping_results:
                head_mapping_results[layer_idx] = []
            
            # Store mapping results
            individual_similarities = [sim for _, _, sim in mapping]
            head_mapping_results[layer_idx].append({
                'mapping': mapping,
                'total_similarity': total_sim,
                'avg_similarity': np.mean(individual_similarities),
                'max_individual': np.max(individual_similarities),
                'min_individual': np.min(individual_similarities),
                'similarity_matrix': sim_matrix
            })
    
    # Average results across all texts
    def average_stats(stats_dict):
        averaged = {}
        for layer_idx, stats_list in stats_dict.items():
            avg_stats = {}
            for key in ['max', 'min', 'mean', 'std']:
                values = [stats[key] for stats in stats_list]
                avg_stats[key] = np.mean(values)
            averaged[layer_idx] = avg_stats
        return averaged
    
    small_avg_stats = average_stats(small_within_layer_stats)
    large_avg_stats = average_stats(large_within_layer_stats)
    
    # Average head mapping results
    head_mapping_avg = {}
    for layer_idx, results_list in head_mapping_results.items():
        avg_result = {}
        for key in ['total_similarity', 'avg_similarity', 'max_individual', 'min_individual']:
            values = [result[key] for result in results_list]
            avg_result[key] = np.mean(values)
        
        # Average similarity matrices
        matrices = [result['similarity_matrix'] for result in results_list]
        avg_result['similarity_matrix'] = np.mean(matrices, axis=0)
        
        head_mapping_avg[layer_idx] = avg_result
    
    # Create visualizations
    print("\nCreating visualizations...")
    
    # Plot within-layer analysis
    within_layer_fig = plot_within_layer_analysis(
        small_avg_stats, large_avg_stats, 
        f"{SAVE_DIR}/within_layer_similarity_analysis.png"
    )
    plt.close(within_layer_fig)
    
    # Plot head mapping analysis
    mapping_fig = plot_head_mapping_analysis(
        head_mapping_avg,
        f"{SAVE_DIR}/head_mapping_analysis.png"
    )
    plt.close(mapping_fig)
    
    # Save detailed results to files
    print("Saving detailed results...")
    
    # Save within-layer statistics
    with open(f"{SAVE_DIR}/within_layer_statistics.json", "w") as f:
        results = {
            'small_model': small_avg_stats,
            'large_model': large_avg_stats,
            'nucleus_p': NUCLEUS_P
        }
        json.dump(results, f, indent=4)
    
    # Save head mapping results
    with open(f"{SAVE_DIR}/head_mapping_results.json", "w") as f:
        # Convert numpy arrays to lists for JSON serialization
        serializable_results = {}
        for layer_idx, result in head_mapping_avg.items():
            serializable_results[str(layer_idx)] = {
                'total_similarity': float(result['total_similarity']),
                'avg_similarity': float(result['avg_similarity']),
                'max_individual': float(result['max_individual']),
                'min_individual': float(result['min_individual']),
                'similarity_matrix': result['similarity_matrix'].tolist()
            }
        
        final_results = {
            'head_mapping_results': serializable_results,
            'nucleus_p': NUCLEUS_P
        }
        json.dump(final_results, f, indent=4)
    
    # Create summary report
    with open(f"{SAVE_DIR}/summary_report.txt", "w") as f:
        f.write("HEAD-LEVEL ATTENTION ANALYSIS SUMMARY\n")
        f.write("=" * 50 + "\n\n")
        
        f.write(f"Models analyzed:\n")
        f.write(f"  Small: {small_model_id}\n")
        f.write(f"  Large: {large_model_id}\n")
        f.write(f"Nucleus sampling p: {NUCLEUS_P}\n")
        f.write(f"Number of text samples: {len(texts)}\n\n")
        
        f.write("WITHIN-LAYER SIMILARITY ANALYSIS\n")
        f.write("-" * 30 + "\n\n")
        
        f.write("Small Model - Average statistics across layers:\n")
        for layer_idx in sorted(small_avg_stats.keys()):
            stats = small_avg_stats[layer_idx]
            f.write(f"  Layer {layer_idx}: Max={stats['max']:.4f}, Min={stats['min']:.4f}, "
                   f"Mean={stats['mean']:.4f}, Std={stats['std']:.4f}\n")
        
        f.write("\nLarge Model - Average statistics across layers:\n")
        for layer_idx in sorted(large_avg_stats.keys()):
            stats = large_avg_stats[layer_idx]
            f.write(f"  Layer {layer_idx}: Max={stats['max']:.4f}, Min={stats['min']:.4f}, "
                   f"Mean={stats['mean']:.4f}, Std={stats['std']:.4f}\n")
        
        f.write("\n\nHEAD MAPPING ANALYSIS\n")
        f.write("-" * 20 + "\n\n")
        
        f.write("Optimal head mappings between models:\n")
        for layer_idx in sorted(head_mapping_avg.keys()):
            result = head_mapping_avg[layer_idx]
            f.write(f"  Layer {layer_idx}: Total={result['total_similarity']:.4f}, "
                   f"Avg={result['avg_similarity']:.4f}, Max={result['max_individual']:.4f}, "
                   f"Min={result['min_individual']:.4f}\n")
    
    # Clean up memory
    del small_model
    del large_model
    torch.cuda.empty_cache()
    
    print(f"\nAnalysis complete! Results saved to '{SAVE_DIR}/' directory.")
    print("Key findings:")
    print(f"1. Within-layer analysis shows head similarity patterns for both models")
    print(f"2. Optimal head mappings found using Hungarian algorithm")
    print(f"3. Visualizations and detailed results saved")

if __name__ == "__main__":
    main()