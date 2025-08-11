import torch
import argparse
import json
import os
import numpy as np
import matplotlib.pyplot as plt
from datasets import load_dataset
from tqdm import tqdm
from typing import Dict, List
from torch.nn import CrossEntropyLoss
from transformers import AutoModelForCausalLM, AutoTokenizer

device = "cuda"


class QuestPerplexityAnalyzer:
    """Analyzer for perplexity evaluation with Quest attention."""
    
    def __init__(self, model_name_or_path: str, token_budget: int = 1024, chunk_size: int = 16):
        self.model_name_or_path = model_name_or_path
        self.token_budget = token_budget
        self.chunk_size = chunk_size
        self.device = device
        
        # Load model and tokenizer
        print(f"Loading model: {model_name_or_path}")
        self.model, self.tokenizer = self.load_model(model_name_or_path)
        self.quest_applied = False
        # Loss function for perplexity calculation
        self.loss_fn = CrossEntropyLoss(reduction="none")
        
    def load_model(self, model_name_or_path):
        """Load model and tokenizer."""
        print(f"Loading model from {model_name_or_path} ...")
        tokenizer = AutoTokenizer.from_pretrained(
            model_name_or_path,
            trust_remote_code=True,
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_name_or_path,
            device_map="auto",
            torch_dtype=torch.float16,
            trust_remote_code=True,
        )
        if tokenizer.pad_token_id is None:
            if tokenizer.eos_token_id is not None:
                tokenizer.pad_token_id = tokenizer.eos_token_id
            else:
                tokenizer.pad_token_id = 0

        model.eval()
        return model, tokenizer
    
    def evaluate_perplexity(self, text: str, max_decode_steps: int = 1024, 
                          use_quest: bool = True, print_tokens: bool = True, prefill_ratio: float = 0.1) -> Dict:
        """
        Evaluate perplexity with optional Quest attention and prefill stage.
        
        Args:
            text: Input text to evaluate
            max_decode_steps: Maximum number of decoding steps
            use_quest: Whether to use Quest attention
            print_tokens: Whether to print tokens for debugging
            prefill_ratio: Ratio of sequence to use for prefill (rest for decoding)
        
        Returns:
            Dictionary with perplexity results
        """
        print(f"Evaluating perplexity with Quest={use_quest}, prefill_ratio={prefill_ratio}")
        
        # Open file for token output if requested
        token_file = None
        if print_tokens:
            token_file = open('quest_outputs.tmp', 'w')
        
        # Enable Quest attention if requested
        if use_quest and not self.quest_applied:
            self.quest_applied = True
            print("Enabling Quest attention...")
            try:
                from evaluation.quest_attention import enable_quest_attention_eval
                class QuestArgs:
                    def __init__(self, token_budget, chunk_size):
                        self.token_budget = token_budget
                        self.chunk_size = chunk_size
                quest_args = QuestArgs(self.token_budget, self.chunk_size)
                enable_quest_attention_eval(self.model, quest_args)
                print(f"Quest attention enabled with token_budget={self.token_budget}, chunk_size={self.chunk_size}")
            except ImportError:
                print("Warning: Quest attention module not found. Running without Quest.")
                use_quest = False
        
        # Tokenize input
        encodings = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=2048)
        input_ids = encodings.input_ids.to(self.device)
        seq_len = input_ids.size(1)
        print(f"Sequence length: {seq_len}")
        
        # Determine prefill length and decode steps
        prefill_len = max(1, int(seq_len * prefill_ratio))
        actual_decode_steps = min(max_decode_steps, seq_len - prefill_len - 1)
        if actual_decode_steps <= 0:
            raise ValueError("Not enough tokens for decoding after prefill")
        print(f"Prefill length: {prefill_len}, Decode steps: {actual_decode_steps}")
        
        # Split into prefill and decode sequences
        prefill_tokens = input_ids[:, :prefill_len]
        decode_tokens = input_ids[:, prefill_len:prefill_len + actual_decode_steps]
        target_tokens = input_ids[:, prefill_len + 1:prefill_len + actual_decode_steps + 1]
        
        # Print prefill tokens if requested
        if print_tokens:
            token_file.write("\n" + "="*60 + "\n")
            token_file.write("PREFILL TOKENS:\n")
            token_file.write("="*60 + "\n")
            prefill_text = self.tokenizer.decode(prefill_tokens[0], skip_special_tokens=True)
            token_file.write(f"Prefill text: {prefill_text}\n")
            token_file.write(f"Prefill token IDs: {prefill_tokens[0].tolist()}\n")
            token_file.write("="*60 + "\n")
        
        # Prefill phase: run model on prefill tokens to get past_key_values
        print("Prefill phase...")
        with torch.no_grad():
            prefill_outputs = self.model(
                prefill_tokens,
                use_cache=True,
            )
            past_key_values = prefill_outputs.past_key_values
        
        # Store results
        results = {
            'use_quest': use_quest,
            'token_budget': self.token_budget if use_quest else None,
            'chunk_size': self.chunk_size if use_quest else None,
            'prefill_len': prefill_len,
            'decode_steps': actual_decode_steps,
            'step_perplexities': [],
            'step_nlls': [],
            'cumulative_perplexities': [],
            'tokens': [],
            'target_tokens': []
        }
        nlls = []
        
        # Print header for tokens if requested
        if print_tokens:
            token_file.write("\n" + "="*60 + "\n")
            token_file.write(f"QUEST EVALUATION (use_quest={use_quest})\n")
            token_file.write("="*60 + "\n")
            if use_quest:
                token_file.write(f"Token budget: {self.token_budget}, Chunk size: {self.chunk_size}\n")
            token_file.write(f"{'Step':<6} {'Input Token':<20} {'Target Token':<20} {'Step PPL':<10}\n")
            token_file.write("-" * 60 + "\n")
        
        # Decoding phase
        print("Decoding phase...")
        pbar = tqdm(range(actual_decode_steps), desc="Computing perplexity")
        for idx in pbar:
            try:
                input_token_ids = decode_tokens[:, idx:idx + 1].to(self.device)
                with torch.no_grad():
                    outputs = self.model(
                        input_token_ids,
                        past_key_values=past_key_values,
                        use_cache=True,
                    )
                    logits = outputs.logits.view(-1, self.model.config.vocab_size)
                    past_key_values = outputs.past_key_values
                    target_token_ids = target_tokens[:, idx:idx + 1].to(logits.device).view(-1)
                    nll = self.loss_fn(logits, target_token_ids)
                step_nll = nll.item()
                nlls.append(step_nll)
                step_ppl = nll.item()
                
                cumulative_ppl = torch.tensor(nlls).mean().item()
                input_token_text = self.tokenizer.decode(input_token_ids[0].item())
                target_token_text = self.tokenizer.decode(target_token_ids[0].item())
                if print_tokens:
                    token_file.write(f"{idx:<6} {input_token_text:<20} {target_token_text:<20} {step_ppl:<10.3f}\n")
                results['step_nlls'].append(step_nll)
                results['step_perplexities'].append(step_ppl)
                results['cumulative_perplexities'].append(cumulative_ppl)
                results['tokens'].append(input_token_text)
                results['target_tokens'].append(target_token_text)
                pbar.set_description(
                    f"nll: {step_nll:.2f}, step_ppl: {step_ppl:.2f}, cum_ppl: {cumulative_ppl:.2f}"
                )
                if idx % 100 == 0:
                    print(f"Step {idx}: step_ppl={step_ppl:.3f}, cum_ppl={cumulative_ppl:.3f}")
            except Exception as e:
                print(f"Error at step {idx}: {e}")
                break
        if token_file:
            token_file.close()
        if nlls:
            final_ppl = torch.tensor(nlls).mean().item()
            results['final_perplexity'] = final_ppl
            print(f"Final perplexity ({'Quest' if use_quest else 'Baseline'}): {final_ppl:.3f}")
        return results


def plot_quest_perplexity_results(quest_results: Dict, baseline_results: Dict, output_dir: str):
    """Create visualization plots for Quest perplexity analysis."""
    os.makedirs(output_dir, exist_ok=True)
    
    # Extract data
    steps_quest = list(range(1, len(quest_results['cumulative_perplexities']) + 1))
    steps_baseline = list(range(1, len(baseline_results['cumulative_perplexities']) + 1))
    
    # Plot 1: Cumulative Perplexity Comparison
    plt.figure(figsize=(12, 8))
    
    quest_label = f"Quest (budget={quest_results.get('token_budget', 'N/A')})"
    plt.plot(steps_quest, quest_results['cumulative_perplexities'], 
             'r-', label=quest_label, linewidth=2)
    plt.plot(steps_baseline, baseline_results['cumulative_perplexities'], 
             'b-', label='Baseline (Full Attention)', linewidth=2)
    
    plt.xlabel('Decoding Step')
    plt.ylabel('Cumulative Perplexity')
    plt.title('Quest Perplexity Comparison: Quest vs Baseline')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'quest_cumulative_perplexity.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # Plot 2: Step-wise Perplexity
    plt.figure(figsize=(12, 8))
    
    plt.plot(steps_quest, quest_results['step_perplexities'], 
             'r-', alpha=0.7, label=quest_label)
    plt.plot(steps_baseline, baseline_results['step_perplexities'], 
             'b-', alpha=0.7, label='Baseline')
    
    plt.xlabel('Decoding Step')
    plt.ylabel('Step Perplexity')
    plt.title('Quest Step-wise Perplexity Comparison')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.yscale('log')  # Log scale for better visualization
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'quest_step_perplexity.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # Plot 3: Perplexity Difference
    min_steps = min(len(steps_quest), len(steps_baseline))
    if min_steps > 0:
        plt.figure(figsize=(12, 8))
        
        quest_ppl = quest_results['cumulative_perplexities'][:min_steps]
        baseline_ppl = baseline_results['cumulative_perplexities'][:min_steps]
        ppl_diff = [q - b for q, b in zip(quest_ppl, baseline_ppl)]
        
        plt.plot(range(1, min_steps + 1), ppl_diff, 'g-', linewidth=2)
        plt.axhline(y=0, color='k', linestyle='--', alpha=0.5)
        
        plt.xlabel('Decoding Step')
        plt.ylabel('Perplexity Difference (Quest - Baseline)')
        plt.title('Quest Perplexity Degradation')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'quest_perplexity_difference.png'), dpi=300, bbox_inches='tight')
        plt.close()
    
    # Plot 4: Rolling Average Perplexity (smoothed)
    window_size = max(1, min(50, min_steps // 10))
    if min_steps > window_size:
        plt.figure(figsize=(12, 8))
        
        def rolling_average(data, window):
            # Filter out inf values for rolling average
            filtered_data = [x for x in data if not np.isinf(x)]
            if len(filtered_data) < window:
                return filtered_data
            return [sum(filtered_data[i:i+window])/window for i in range(len(filtered_data)-window+1)]
        
        quest_smooth = rolling_average(quest_results['step_perplexities'][:min_steps], window_size)
        baseline_smooth = rolling_average(baseline_results['step_perplexities'][:min_steps], window_size)
        
        if quest_smooth and baseline_smooth:
            plt.plot(range(window_size, window_size + len(quest_smooth)), quest_smooth, 
                    'r-', label=f'{quest_label} - Rolling Avg', linewidth=2)
            plt.plot(range(window_size, window_size + len(baseline_smooth)), baseline_smooth, 
                    'b-', label='Baseline - Rolling Avg', linewidth=2)
            
            plt.xlabel('Decoding Step')
            plt.ylabel(f'Rolling Average Perplexity (window={window_size})')
            plt.title('Quest Smoothed Step-wise Perplexity Comparison')
            plt.legend()
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.savefig(os.path.join(output_dir, 'quest_rolling_perplexity.png'), dpi=300, bbox_inches='tight')
        
        plt.close()
    
    print(f"Quest perplexity plots saved to {output_dir}")


def main():
    parser = argparse.ArgumentParser(description='Quest perplexity analysis')
    parser.add_argument('--model_name_or_path', type=str, default='meta-llama/Llama-2-7b-hf',
                       help='Model name or path')
    parser.add_argument('--data_path', default="emozilla/pg19-test", help='Dataset path or name')
    parser.add_argument('--output_dir', default='./quest_ppl_results', help='Output directory for results')
    parser.add_argument('--max_decode_steps', type=int, default=512, help='Maximum number of decoding steps')
    parser.add_argument('--token_budget', type=int, default=256, help='Quest token budget')
    parser.add_argument('--chunk_size', type=int, default=16, help='Quest chunk size')
    parser.add_argument('--num_samples', type=int, default=100, help='Number of text samples to evaluate')
    parser.add_argument('--max_input_length', type=int, default=2048, help='Maximum input sequence length')
    parser.add_argument('--prefill_ratio', type=float, default=0.1, help='Ratio of sequence to use for prefill (rest for decoding)')

    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    # Load dataset
    print(f"Loading dataset: {args.data_path}")
    if args.data_path == "emozilla/pg19-test":
        data = load_dataset("emozilla/pg19-test", split="test")
        texts = [data["text"][i] for i in range(min(args.num_samples, len(data["text"]))) ]
    else:
        raise ValueError(f"Unsupported dataset: {args.data_path}")
    print(f"Loaded {len(texts)} text samples")

    # Preprocess and store truncated texts
    print("Preprocessing and tokenizing texts...")
    analyzer = QuestPerplexityAnalyzer(
        args.model_name_or_path,
        args.token_budget,
        args.chunk_size
    )
    truncated_texts = []
    valid_indices = []
    for i, text in enumerate(texts):
        tokens = analyzer.tokenizer(text, return_tensors='pt', truncation=True, max_length=args.max_input_length)
        if tokens['input_ids'].shape[1] < 20:
            print(f"Sample {i+1} too short, skipping...")
            continue
        truncated_text = analyzer.tokenizer.decode(tokens['input_ids'][0], skip_special_tokens=True)
        truncated_texts.append(truncated_text)
        valid_indices.append(i)
    print(f"{len(truncated_texts)} samples are valid for evaluation.")

    # Store all results
    all_quest_results = []
    all_baseline_results = []

    # --- Quest evaluations ---
    print("\n===== Running Quest evaluations for all samples =====\n")
    for i, truncated_text in enumerate(truncated_texts):
        print(f"\n{'='*60}")
        print(f"Processing sample {valid_indices[i]+1}/{len(texts)} (Quest)")
        print(f"Text length: {len(truncated_text)} characters")
        print(f"Preview: {truncated_text[:200]}...")
        try:
            quest_results = analyzer.evaluate_perplexity(
                truncated_text,
                args.max_decode_steps,
                use_quest=True,
                prefill_ratio=args.prefill_ratio
            )
            all_quest_results.append(quest_results)
            torch.cuda.empty_cache()
        except Exception as e:
            print(f"Error processing sample {valid_indices[i]+1} (Quest): {e}")
            import traceback
            traceback.print_exc()
            torch.cuda.empty_cache()
            all_quest_results.append(None)
            continue
    # Delete analyzer and clear CUDA cache
    del analyzer
    torch.cuda.empty_cache()

    # --- Baseline evaluations ---
    print("\n===== Running Baseline evaluations for all samples =====\n")
    analyzer = QuestPerplexityAnalyzer(
        args.model_name_or_path,
        args.token_budget,
        args.chunk_size
    )
    for i, truncated_text in enumerate(truncated_texts):
        print(f"\n{'='*60}")
        print(f"Processing sample {valid_indices[i]+1}/{len(texts)} (Baseline)")
        print(f"Text length: {len(truncated_text)} characters")
        print(f"Preview: {truncated_text[:200]}...")
        try:
            baseline_results = analyzer.evaluate_perplexity(
                truncated_text,
                args.max_decode_steps,
                use_quest=False
            )
            all_baseline_results.append(baseline_results)
            torch.cuda.empty_cache()
        except Exception as e:
            print(f"Error processing sample {valid_indices[i]+1} (Baseline): {e}")
            import traceback
            traceback.print_exc()
            torch.cuda.empty_cache()
            all_baseline_results.append(None)
            continue
    del analyzer
    torch.cuda.empty_cache()

    # --- Save results, plot, and aggregate as before ---
    for idx, (quest_results, baseline_results) in enumerate(zip(all_quest_results, all_baseline_results)):
        if quest_results is None or baseline_results is None:
            continue
        sample_output_dir = os.path.join(args.output_dir, f'sample_{valid_indices[idx]+1}')
        plot_quest_perplexity_results(quest_results, baseline_results, sample_output_dir)
        results_data = {
            'sample_id': valid_indices[idx]+1,
            'text_preview': truncated_texts[idx][:500],
            'quest_results': quest_results,
            'baseline_results': baseline_results,
            'parameters': {
                'model_name_or_path': args.model_name_or_path,
                'token_budget': args.token_budget,
                'chunk_size': args.chunk_size,
                'max_decode_steps': args.max_decode_steps,
                'prefill_ratio': args.prefill_ratio
            }
        }
        with open(os.path.join(sample_output_dir, 'quest_results.json'), 'w') as f:
            json.dump(results_data, f, indent=2, default=str)
        print(f"\nSample {valid_indices[idx]+1} Results:")
        print(f"  Quest perplexity: {quest_results.get('final_perplexity', 'N/A'):.3f}")
        print(f"  Baseline perplexity: {baseline_results.get('final_perplexity', 'N/A'):.3f}")
        if 'final_perplexity' in quest_results and 'final_perplexity' in baseline_results:
            diff = quest_results['final_perplexity'] - baseline_results['final_perplexity']
            print(f"  Difference: {diff:.3f}")
            print(f"  Relative increase: {(diff/baseline_results['final_perplexity']*100):.2f}%")

    # Aggregated analysis (unchanged)
    if all_quest_results and all_baseline_results:
        print(f"\n{'='*60}")
        print("Creating aggregated analysis...")
        try:
            aggregated_quest = aggregate_quest_results([r for r in all_quest_results if r is not None])
            aggregated_baseline = aggregate_quest_results([r for r in all_baseline_results if r is not None])
            aggregated_dir = os.path.join(args.output_dir, 'aggregated')
            plot_quest_perplexity_results(aggregated_quest, aggregated_baseline, aggregated_dir)
            # Compute and print aggregate differences
            avg_diff = None
            avg_rel_increase = None
            if 'final_perplexity' in aggregated_quest and 'final_perplexity' in aggregated_baseline:
                avg_diff = aggregated_quest['final_perplexity'] - aggregated_baseline['final_perplexity']
                avg_rel_increase = (avg_diff / aggregated_baseline['final_perplexity']) * 100
                print(f"\nFinal Aggregated Results:")
                print(f"  Average Quest perplexity: {aggregated_quest.get('final_perplexity', 'N/A'):.3f}")
                print(f"  Average baseline perplexity: {aggregated_baseline.get('final_perplexity', 'N/A'):.3f}")
                print(f"  Average difference: {avg_diff:.3f}")
                print(f"  Average relative increase: {avg_rel_increase:.2f}%")
            else:
                print(f"\nFinal Aggregated Results:")
                print(f"  Average Quest perplexity: {aggregated_quest.get('final_perplexity', 'N/A')}")
                print(f"  Average baseline perplexity: {aggregated_baseline.get('final_perplexity', 'N/A')}")
            aggregated_data = {
                'num_samples': len([r for r in all_quest_results if r is not None]),
                'aggregated_quest': aggregated_quest,
                'aggregated_baseline': aggregated_baseline,
                'average_difference': avg_diff,
                'average_relative_increase_percent': avg_rel_increase,
                'individual_results': {
                    'quest': all_quest_results,
                    'baseline': all_baseline_results
                },
                'parameters': {
                    'model_name_or_path': args.model_name_or_path,
                    'token_budget': args.token_budget,
                    'chunk_size': args.chunk_size,
                    'max_decode_steps': args.max_decode_steps,
                    'prefill_ratio': args.prefill_ratio
                }
            }
            with open(os.path.join(args.output_dir, 'quest_aggregated_results.json'), 'w') as f:
                json.dump(aggregated_data, f, indent=2, default=str)
        except Exception as e:
            print(f"Error creating aggregated analysis: {e}")
            import traceback
            traceback.print_exc()

    # Create summary log (unchanged)
    with open(os.path.join(args.output_dir, 'quest_log.txt'), 'w') as f:
        f.write("Quest Perplexity Analysis Summary\n")
        f.write("="*50 + "\n\n")
        f.write(f"Model: {args.model_name_or_path}\n")
        f.write(f"Token budget: {args.token_budget}\n")
        f.write(f"Chunk size: {args.chunk_size}\n")
        f.write(f"Max decode steps: {args.max_decode_steps}\n")
        f.write(f"Samples processed: {len([r for r in all_quest_results if r is not None])}\n\n")
        for idx, (quest, baseline) in enumerate(zip(all_quest_results, all_baseline_results)):
            if quest is None or baseline is None:
                continue
            f.write(f"Sample {valid_indices[idx]+1}:\n")
            f.write(f"  Quest PPL: {quest.get('final_perplexity', 'N/A')}\n")
            f.write(f"  Baseline PPL: {baseline.get('final_perplexity', 'N/A')}\n")
            if 'final_perplexity' in quest and 'final_perplexity' in baseline:
                diff = quest['final_perplexity'] - baseline['final_perplexity']
                f.write(f"  Difference: {diff:.3f}\n")
            f.write("\n")
    print(f"\nQuest perplexity analysis complete! Results saved to {args.output_dir}")
    print(f"Processed {len([r for r in all_quest_results if r is not None])} samples successfully")


def aggregate_quest_results(results_list: List[Dict]) -> Dict:
    """Aggregate Quest perplexity results across multiple samples."""
    if not results_list:
        return {}
    
    # Find the minimum number of steps across all samples
    min_steps = min(len(result['cumulative_perplexities']) for result in results_list)
    
    if min_steps == 0:
        return {}
    
    # Initialize aggregated results
    aggregated = {
        'use_quest': results_list[0]['use_quest'],
        'token_budget': results_list[0].get('token_budget'),
        'chunk_size': results_list[0].get('chunk_size'),
        'decode_steps': min_steps,
        'step_perplexities': [],
        'step_nlls': [],
        'cumulative_perplexities': [],
        'num_samples': len(results_list)
    }
    
    # Aggregate step by step
    for step in range(min_steps):
        # Collect values for this step across all samples
        step_ppls = [result['step_perplexities'][step] for result in results_list 
                    if step < len(result['step_perplexities']) and not np.isinf(result['step_perplexities'][step])]
        step_nlls_vals = [result['step_nlls'][step] for result in results_list 
                         if step < len(result['step_nlls']) and not np.isinf(result['step_nlls'][step])]
        cum_ppls = [result['cumulative_perplexities'][step] for result in results_list 
                   if step < len(result['cumulative_perplexities']) and not np.isinf(result['cumulative_perplexities'][step])]
        
        # Average across samples
        if step_ppls:
            aggregated['step_perplexities'].append(np.mean(step_ppls))
        if step_nlls_vals:
            aggregated['step_nlls'].append(np.mean(step_nlls_vals))
        if cum_ppls:
            aggregated['cumulative_perplexities'].append(np.mean(cum_ppls))
    
    # Compute final perplexity
    if aggregated['step_nlls']:
        aggregated['final_perplexity'] = np.exp(np.mean(aggregated['step_nlls']))
    
    return aggregated


if __name__ == "__main__":
    main()