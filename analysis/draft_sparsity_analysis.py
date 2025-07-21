import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, LlamaForCausalLM
import argparse
import json
import numpy as np
import matplotlib.pyplot as plt
from datasets import load_dataset
from tqdm import tqdm

def create_sparse_mask(attention_weights, p):
    """Create sparse attention mask using nucleus sampling."""
    batch_size, num_heads, seq_len, total_seq_len = attention_weights.shape
    device = attention_weights.device
    
    # Average across heads
    avg_attention = attention_weights.mean(dim=1)  # [batch, seq_len, total_seq_len]
    
    # Create sparse mask
    sparse_mask = torch.zeros((batch_size, seq_len, total_seq_len), dtype=torch.bool, device=device)
    
    for b in range(batch_size):
        for q in range(seq_len):
            scores = avg_attention[b, q, :]
            if scores.numel() == 0:
                continue
            
            # Sort and apply nucleus sampling
            sorted_scores, sorted_indices = torch.sort(scores, descending=True)
            
            # Plot sorted scores
            # plt.figure(figsize=(16, 8), dpi=300)
            # plt.plot(sorted_scores.cpu().numpy()[10:], marker='.', markersize=2)
            # plt.xlabel('Index', fontsize=12)
            # plt.ylabel('Attention Score', fontsize=12) 
            # plt.title(f'Sorted Attention Scores (batch={b}, pos={q})', fontsize=14)
            # plt.grid(True, alpha=0.3)
            # plt.tight_layout()
            # plt.savefig('sorted_scores.png', dpi=300, bbox_inches='tight')
            # plt.close()
            # breakpoint()
            
            cumsum_scores = torch.cumsum(sorted_scores, dim=-1)
            
            # Find cutoff
            cutoff_mask = cumsum_scores <= p
            
            # Ensure at least one token is selected
            if not cutoff_mask.any():
                cutoff_mask[0] = True
            
            selected_positions = sorted_indices[cutoff_mask]
            sparse_mask[b, q, selected_positions] = True
    
    return sparse_mask

def analyze_draft_sparsity(draft_model_name, mapping_file, data_path, p_values, num_samples=10, max_decode_steps=100):
    """Analyze sparsity patterns of draft model."""
    
    # Load draft model
    print(f"Loading draft model: {draft_model_name}")
    draft_model = LlamaForCausalLM.from_pretrained(draft_model_name, torch_dtype=torch.float16).cuda()
    tokenizer = AutoTokenizer.from_pretrained(draft_model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # Load layer mapping
    with open(mapping_file, 'r') as f:
        draft_to_target_mapping = json.load(f)
    
    # Load data
    print(f"Loading dataset: {data_path}")
    data = load_dataset(data_path, split="test")
    texts = [data["text"][i] for i in range(min(num_samples, len(data["text"])))]
    
    results = {}
    
    for p in p_values:
        print(f"\nAnalyzing p={p}")
        layer_ratios = {int(k): [] for k in draft_to_target_mapping.keys()}
        
        for i, text in enumerate(tqdm(texts, desc=f"Processing texts (p={p})")):
            # Tokenize
            tokens = tokenizer(text, return_tensors='pt', truncation=True, max_length=1024)
            input_ids = tokens['input_ids'].cuda()
            
            if input_ids.shape[1] < 20:
                continue
            
            # Take first part for prefill, rest for decoding
            prefill_len = max(10, input_ids.shape[1] // 4)
            decode_steps = min(max_decode_steps, input_ids.shape[1] - prefill_len - 1)
            
            if decode_steps <= 0:
                continue
            
            # Reset model state
            draft_model.eval()
            past_key_values = None
            
            # Prefill
            with torch.no_grad():
                prefill_ids = input_ids[:, :prefill_len]
                outputs = draft_model(prefill_ids, use_cache=True, output_attentions=True)
                past_key_values = outputs.past_key_values
            
            # Decoding loop
            layer_selected = {int(k): 0 for k in draft_to_target_mapping.keys()}
            layer_total = {int(k): 0 for k in draft_to_target_mapping.keys()}
            
            for step in range(decode_steps):
                current_token = input_ids[:, prefill_len + step:prefill_len + step + 1]
                
                with torch.no_grad():
                    outputs = draft_model(
                        current_token, 
                        past_key_values=past_key_values, 
                        use_cache=True, 
                        output_attentions=True
                    )
                    past_key_values = outputs.past_key_values
                    attentions = outputs.attentions
                
                # Analyze each draft layer
                for draft_layer_idx in draft_to_target_mapping.keys():
                    draft_layer_idx = int(draft_layer_idx)
                    if draft_layer_idx < len(attentions):
                        attention = attentions[draft_layer_idx]
                        sparse_mask = create_sparse_mask(attention, p)
                        
                        selected = sparse_mask.sum().item()
                        total = sparse_mask.numel()
                        
                        layer_selected[draft_layer_idx] += selected
                        layer_total[draft_layer_idx] += total
            
            # Calculate ratios for this text
            for layer_idx in layer_selected.keys():
                if layer_total[layer_idx] > 0:
                    ratio = layer_selected[layer_idx] / layer_total[layer_idx]
                    layer_ratios[layer_idx].append(ratio)
        
        # Average ratios across texts
        avg_ratios = {}
        for layer_idx, ratios in layer_ratios.items():
            if ratios:
                avg_ratios[layer_idx] = np.mean(ratios)
        
        results[p] = avg_ratios
        print(f"p={p} average ratios: {avg_ratios}")
    
    return results

def plot_sparsity_analysis(results, output_dir):
    """Plot sparsity vs ratio analysis."""
    import os
    os.makedirs(output_dir, exist_ok=True)
    
    # Extract data for plotting
    p_values = sorted(results.keys())
    all_layers = set()
    for p_result in results.values():
        all_layers.update(p_result.keys())
    all_layers = sorted(all_layers)
    
    # Plot 1: Sparsity vs Selection Ratio by Layer
    plt.figure(figsize=(12, 8))
    
    for layer_idx in all_layers:
        ratios = []
        p_vals = []
        for p in p_values:
            if layer_idx in results[p]:
                ratios.append(results[p][layer_idx])
                p_vals.append(p)
        
        if ratios:
            plt.plot(p_vals, ratios, marker='o', label=f'Layer {layer_idx}', linewidth=2)
    
    plt.xlabel('P-value (Nucleus Sampling Threshold)')
    plt.ylabel('Selection Ratio (Selected / Total)')
    plt.title('Draft Model: Sparsity vs Token Selection Ratio by Layer')
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'{output_dir}/sparsity_vs_ratio_by_layer.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # Plot 2: Average across all layers
    plt.figure(figsize=(10, 6))
    
    avg_ratios = []
    for p in p_values:
        if results[p]:
            avg_ratio = np.mean(list(results[p].values()))
            avg_ratios.append(avg_ratio)
    
    plt.plot(p_values, avg_ratios, 'bo-', linewidth=2, markersize=8)
    plt.xlabel('P-value (Nucleus Sampling Threshold)')
    plt.ylabel('Average Selection Ratio')
    plt.title('Draft Model: Average Token Selection Ratio vs Sparsity')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'{output_dir}/average_sparsity_vs_ratio.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Plots saved to {output_dir}")

def main():
    parser = argparse.ArgumentParser(description='Draft model sparsity analysis')
    parser.add_argument('--draft_model', default='JackFram/llama-160m', help='Draft model name')
    parser.add_argument('--mapping_file', default="../specattn/monotonic_mappings/monotonic_best_mapping.json", 
                       help='Path to layer mapping JSON file')
    parser.add_argument('--data_path', default="emozilla/pg19-test", help='Dataset path')
    parser.add_argument('--output_dir', default='./draft_sparsity_results', help='Output directory')
    parser.add_argument('--num_samples', type=int, default=10, help='Number of text samples')
    parser.add_argument('--max_decode_steps', type=int, default=100, help='Max decode steps per sample')
    parser.add_argument('--p_values', nargs='+', type=float, 
                       default=[0.1,0.2,0.3,0.4,0.5,0.6,0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.99], 
                       help='P-values to test')
    
    args = parser.parse_args()
    
    print("Starting draft model sparsity analysis...")
    results = analyze_draft_sparsity(
        args.draft_model,
        args.mapping_file, 
        args.data_path,
        args.p_values,
        args.num_samples,
        args.max_decode_steps
    )
    
    # Save results
    import os
    os.makedirs(args.output_dir, exist_ok=True)
    with open(f'{args.output_dir}/sparsity_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    # Create plots
    plot_sparsity_analysis(results, args.output_dir)
    
    print(f"Analysis complete! Results saved to {args.output_dir}")

if __name__ == "__main__":
    main()