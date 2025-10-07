from llama_spec_attn import LlamaSpecAttn
from transformers import AutoTokenizer, AutoConfig
import torch
import os
import json
import argparse
import time
import numpy as np
from collections import defaultdict
import pandas as pd
import cProfile
from prettytable import PrettyTable

dataset2prompt = {
    "gov_report": (
        "<s>system\nYou are a helpful assistant</s>\n"
        "<s>user\nYou are given a report by a government agency. Write a one-page summary of the report.\n\n"
        "Report:\n{context}\n\nNow, write a one-page summary of the report.</s>\n"
        "<s>assistant\nSummary:"
    ),
    "qmsum": (
        "<s>system\nYou are a helpful assistant</s>\n"
        "<s>user\nYou are given a meeting transcript and a query containing a question or instruction. "
        "Answer the query in one or more sentences.\n\nTranscript:\n{context}\n\n"
        "Now, answer the query based on the above meeting transcript in one or more sentences.\n\n"
        "Query: {input}</s>\n"
        "<s>assistant\nAnswer:"
    ),
    "multi_news": (
        "<s>system\nYou are a helpful assistant</s>\n"
        "<s>user\nYou are given several news passages. Write a one-page summary of all news. \n\n"
        "News:\n{context}\n\nNow, write a one-page summary of all the news.</s>\n"
        "<s>assistant\nSummary:"
    ),
    "lcc": (
        "<s>system\nYou are a helpful assistant</s>\n"
        "<s>user\nPlease complete the code given below. \n{context}Now, complete the code given.</s>\n"
        "<s>assistant\n"
    ),
    "repobench-p": (
        "<s>system\nYou are a helpful assistant</s>\n"
        "<s>user\nPlease complete the code given below. \n{context}Now, complete the code given.</s>\n"
        "<s>assistant\n"
    ),
}

model_names = {
    "llamaspec": {
        # "draft": "JackFram/llama-160m",
        "draft": "TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T",
        "target": "meta-llama/Llama-2-7b-hf"
    },
}

def calculate_accuracy(spec_output_ids, vanilla_output_ids):
    """Calculate accuracy between spec_attn and vanilla outputs, ignoring padding zeros."""
    # Compare only non-zero tokens up to the length of vanilla output
    correct = (spec_output_ids[:vanilla_output_ids.numel()] == vanilla_output_ids).sum().item()
    total = vanilla_output_ids.numel()
    
    return correct / total if total > 0 else 0.0


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", default="llamaspec", type=str)
    parser.add_argument("--task", default="lcc", type=str, choices=[
        "gov_report", "qmsum", "multi_news", "lcc", "repobench-p"
    ])
    parser.add_argument("--data_path_prefix", type=str)
    parser.add_argument("--test_length", default=10, type=int)
    parser.add_argument("--prompt_len", default=256, type=int)
    parser.add_argument("--max_gen_len", default=10, type=int)
    parser.add_argument("--temperature", default=0.0, type=float)
    parser.add_argument("--top_p", default=0.9, type=float)
    parser.add_argument("--gamma", default=4, type=int, help='sequence length')
    parser.add_argument("--mapping_file", default="mapping.json", type=str, help='sequence length')
    parser.add_argument("--test_no_spec", action="store_true", help='test no spec')
    parser.add_argument("--output_dir", default="results", type=str, help='output directory')
    parser.add_argument("--full_attention", action="store_true", help='full attention')
    parser.add_argument("--profile_tb", action="store_true", help='profile first prompt and write Chrome trace')
    args = parser.parse_args()
    return args


if __name__ == "__main__":
    args = get_args()

    # Disable gradients globally for evaluation to improve memory efficiency
    torch.set_grad_enabled(False)
    print("Gradients disabled for evaluation")

    # Create directory structure based on models and parameters
    draft_model_short = model_names[args.model_name]["draft"].split('/')[-1]
    target_model_short = model_names[args.model_name]["target"].split('/')[-1]
    
    # Base results directory
    results_base = os.path.join(args.output_dir, f"results_{target_model_short}_{draft_model_short}")
    
    # Parameter-specific subdirectory
    param_subdir = f"top_p_{args.top_p}_prompt_len_{args.prompt_len}" + ("no_spec" if args.test_no_spec else "")
    # Full path for this run
    results_dir = os.path.join(results_base, param_subdir)
    os.makedirs(results_dir, exist_ok=True)

    prompt_format = dataset2prompt[args.task]

    context_length = {
        "llamaspec": 38000
    }
    context_length = context_length[args.model_name] - 2000
    draft_model_name = model_names[args.model_name]["draft"]
    target_model_name = model_names[args.model_name]["target"]

    config = AutoConfig.from_pretrained(target_model_name)
    tokenizer = AutoTokenizer.from_pretrained(target_model_name)

    # Set pad_token_id
    tokenizer.pad_token_id = tokenizer.eos_token_id
    config.pad_token_id = tokenizer.pad_token_id
    config.eos_token_id = tokenizer.eos_token_id

    llama_spec = LlamaSpecAttn(config, target_model_name, draft_model_name, args.mapping_file)
    
    meta_prompts = []
    data_path = os.path.join(args.data_path_prefix, f"{args.task}.jsonl")
    data_task = [json.loads(line) for line in open(data_path).readlines()]
    for raw_data in data_task:
        prompt = prompt_format.format(**raw_data)
        # Add the prompt to the list
        a = tokenizer(prompt, return_tensors="pt", padding=True, padding_side="right", max_length=args.prompt_len, truncation=True)
        a_cuda = a['input_ids'].cuda()
        len_cuda = a['attention_mask'].sum(dim=-1).cuda()
        meta_prompts.append({
            "prompt": prompt,
            "length": a['attention_mask'].sum(dim=-1).cuda(),
            "input_ids": a_cuda,
            "task": args.task,
        })
    if args.test_length == 0:
        args.test_length = len(meta_prompts)
    
    # Create results storage
    results = []
    
    # Create output files
    detailed_file = os.path.join(results_dir, f"{args.task}_detailed.txt")
    summary_file = os.path.join(results_dir, f"{args.task}_summary.txt")
    
    with open(detailed_file, 'w') as f_detail, open(summary_file, 'w') as f_summary, torch.inference_mode():
        # Header information
        header = f"Comparison of models: {args.model_name}\n"
        header += f"Draft model: {draft_model_name}\n"
        header += f"Target model: {target_model_name}\n"
        header += f"Task: {args.task}\n"
        header += f"Temperature: {args.temperature}\n"
        header += f"Top_p: {args.top_p}\n"
        header += f"Prompt length: {args.prompt_len}\n"
        header += f"Gamma (for specattn): {args.gamma}\n\n"
        
        print(header)
        f_detail.write(header)
        f_summary.write(header)
        
        # Create tables for metrics and per-prompt results
        metrics_table = PrettyTable()
        metrics_table.field_names = ["Method", "Total Tokens", "Total Time (s)", "Tokens/sec", "Accuracy vs Vanilla", "KV Reduction", "Number of accpeted ids"]
        
        prompt_table = PrettyTable()
        prompt_table.field_names = ["Prompt ID", "Method", "Tokens", "Time (s)", "Tokens/sec", "Accuracy vs Vanilla", "Number of accepted tokens" ,"KV Reduction"]
        
        # Process each prompt
        for i in range(args.test_length):
            meta_prompt = meta_prompts[i]
            prompt_results = {"prompt_id": i}
            
            # Run vanilla first to get reference output
            with torch.no_grad():
                vanilla_output_ids, vanilla_num, vanilla_time = llama_spec.vanilla_torch_generate(
                    meta_prompt["input_ids"], 
                    prompt_length=meta_prompt["length"], 
                    max_gen_len=args.max_gen_len
                )
            # Clear CUDA cache to free memory
            torch.cuda.empty_cache()
            
            # Compute actual non-zero tokens in output
            vanilla_non_zero = (vanilla_output_ids[0] != 0).sum().item()
            vanilla_tokens_per_sec = vanilla_non_zero / vanilla_time
            
            prompt_results["vanilla"] = {
                "output_ids": vanilla_output_ids[0].cpu(),  # Store for accuracy comparison
                "tokens": vanilla_non_zero,
                "time": vanilla_time,
                "tokens_per_sec": vanilla_tokens_per_sec,
                "accuracy": 1.0,  # Reference accuracy
                "number_of_accepted_ids" : 0,
                "kv_reduction": 0.0  # No reduction for vanilla
            }
            
            # Add to prompt table
            prompt_table.add_row([
                i, "vanilla", vanilla_non_zero, f"{vanilla_time:.4f}", 
                f"{vanilla_tokens_per_sec:.2f}", "1.0000", "0","0.0000"
            ])
            
            # Run vanilla_torch (may be redundant but keeping for completeness)
            with torch.no_grad():
                vanilla_torch_output_ids, vanilla_torch_num, vanilla_torch_time = llama_spec.vanilla_torch_generate(
                    meta_prompt["input_ids"], 
                    prompt_length=meta_prompt["length"], 
                    max_gen_len=args.max_gen_len
                )
            # Clear CUDA cache to free memory
            torch.cuda.empty_cache()
            
            # Compute actual non-zero tokens in output
            vanilla_torch_non_zero = (vanilla_torch_output_ids[0] != 0).sum().item()
            vanilla_torch_tokens_per_sec = vanilla_torch_non_zero / vanilla_torch_time
            
            # Calculate accuracy compared to vanilla (should be 1.0 or very close)
            vanilla_torch_accuracy = calculate_accuracy(
                vanilla_torch_output_ids[0].cpu(), vanilla_output_ids[0].cpu()
            )
            
            prompt_results["vanilla_torch"] = {
                "output_ids": vanilla_torch_output_ids[0].cpu(),
                "tokens": vanilla_torch_non_zero,
                "time": vanilla_torch_time,
                "tokens_per_sec": vanilla_torch_tokens_per_sec,
                "accuracy": vanilla_torch_accuracy,
                "number_of_accepted_ids" : 0,
                "kv_reduction": 0.0  # No reduction for vanilla_torch
            }
            
            # Add to prompt table
            prompt_table.add_row([
                i, "vanilla_torch", vanilla_torch_non_zero, f"{vanilla_torch_time:.4f}", 
                f"{vanilla_torch_tokens_per_sec:.2f}", f"{vanilla_torch_accuracy:.4f}", "0", "1.0000"
            ])
            
            # def profile_spec_decoding():
            #     llama_spec.spec_generate(
            #         meta_prompt["input_ids"], 
            #         prompt_length=meta_prompt["length"], 
            #         max_gen_len=args.max_gen_len,
            #         gamma=args.gamma,
            #         temperature=args.temperature,
            #     )
            #     return 
            # cProfile.run('profile_spec_decoding()', sort='time')
            if args.full_attention:
                with torch.no_grad():
                    spec_decode_output_ids, spec_decode_count, spec_decode_num, spec_decode_time, spec_decode_mask, _ = llama_spec.spec_attn_generate(
                            meta_prompt["input_ids"], 
                            prompt_length=meta_prompt["length"], 
                            max_gen_len=args.max_gen_len, 
                            gamma=args.gamma,
                            temperature=args.temperature,
                            top_p=args.top_p,
                            full_attention=True
                        )
            else:
                with torch.no_grad():
                    spec_decode_output_ids, spec_decode_count, spec_decode_num, spec_decode_time, spec_decode_mask= llama_spec.spec_generate(
                        meta_prompt["input_ids"], 
                        prompt_length=meta_prompt["length"], 
                        max_gen_len=args.max_gen_len,
                        gamma=args.gamma,
                        temperature=args.temperature,
                    )
            # Clear CUDA cache to free memory
            torch.cuda.empty_cache()
            
            # Compute actual non-zero tokens in output
            spec_decode_non_zero = (spec_decode_output_ids[0] != 0).sum().item()
            spec_decode_tokens_per_sec = spec_decode_non_zero / spec_decode_time

            # Calculate accuracy compared to vanilla
            spec_decode_accuracy = calculate_accuracy(
                spec_decode_output_ids[0].cpu(), vanilla_output_ids[0].cpu()
            )

            # Store in prompt_results
            prompt_results["specdecode"] = {
                "output_ids": spec_decode_output_ids[0].cpu(),
                "tokens": spec_decode_non_zero,
                "time": spec_decode_time,
                "tokens_per_sec": spec_decode_tokens_per_sec,
                "accuracy": spec_decode_accuracy,
                "number_of_accepted_ids": spec_decode_count.item(),
                "kv_reduction": 0.0  # Speculative decoding doesn't track KV cache reduction by default
            }

            # Add to prompt table
            prompt_table.add_row([
                i, "specdecode", spec_decode_non_zero, f"{spec_decode_time:.4f}", 
                f"{spec_decode_tokens_per_sec:.2f}", f"{spec_decode_accuracy:.4f}", 
                spec_decode_count, "N/A"  # KV reduction not tracked for specdecode
            ])

            # Log per-stage timings for SpecDecode, if available
            t_sd = getattr(llama_spec, 'last_timings', None)
            if t_sd is not None:
                timing_sd_str = (
                    f"=== SpecDecode Stage Timings (prompt {i}) ===\n"
                    f"SpecDecode Timings (s): target_prefill={t_sd.get('target_prefill', 0.0):.4f}, "
                    f"draft_prefill={t_sd.get('draft_prefill', 0.0):.4f}, "
                    f"draft_decode={t_sd.get('draft_decode', 0.0):.4f}, "
                    f"mask={t_sd.get('mask', 0.0):.4f}, "
                    f"target_verify={t_sd.get('target_verify', 0.0):.4f}, "
                    f"lm_head={t_sd.get('lm_head', 0.0):.4f}\n"
                )
                print(timing_sd_str)
                f_detail.write(timing_sd_str)
                # store for aggregate stage averages
                prompt_results["specdecode_stage_times"] = {
                    'target_prefill': float(t_sd.get('target_prefill', 0.0)),
                    'draft_prefill': float(t_sd.get('draft_prefill', 0.0)),
                    'draft_decode': float(t_sd.get('draft_decode', 0.0)),
                    'mask': float(t_sd.get('mask', 0.0)),
                    'target_verify': float(t_sd.get('target_verify', 0.0)),
                    'lm_head': float(t_sd.get('lm_head', 0.0)),
                }
            
            # Run specattn

            # def profile_spec_generate():
            #     return llama_spec.spec_attn_generate(
            #         meta_prompt["input_ids"], 
            #         prompt_length=meta_prompt["length"], 
            #         max_gen_len=args.max_gen_len, 
            #         gamma=args.gamma,
            #         temperature=args.temperature,
            #         top_p=args.top_p,
            #     )
            # cProfile.run('profile_spec_generate()', sort='time')
            with torch.no_grad():
                if args.profile_tb and i == 0:
                    try:
                        from torch.profiler import profile, ProfilerActivity
                        trace_path = os.path.join(results_dir, "tb_trace.json")
                        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                                     record_shapes=True, profile_memory=True) as prof:
                            spec_output_ids, spec_count, spec_num, spec_time, spec_mask, kv_reduction = llama_spec.spec_attn_generate(
                                    meta_prompt["input_ids"], 
                                    prompt_length=meta_prompt["length"], 
                                    max_gen_len=args.max_gen_len, 
                                    gamma=args.gamma,
                                    temperature=args.temperature,
                                    top_p=args.top_p,
                                )
                        # Export a Chrome trace for offline inspection
                        prof.export_chrome_trace(trace_path)
                        print(f"Chrome trace saved to {trace_path}")
                        try:
                            print(prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=30))
                        except Exception:
                            pass
                    except Exception as e:
                        print(f"Profiler failed: {e}. Proceeding without profiler.")
                        spec_output_ids, spec_count, spec_num, spec_time, spec_mask, kv_reduction = llama_spec.spec_attn_generate(
                                meta_prompt["input_ids"], 
                                prompt_length=meta_prompt["length"], 
                                max_gen_len=args.max_gen_len, 
                                gamma=args.gamma,
                                temperature=args.temperature,
                                top_p=args.top_p,
                            )
                else:
                    spec_output_ids, spec_count, spec_num, spec_time, spec_mask, kv_reduction = llama_spec.spec_attn_generate(
                            meta_prompt["input_ids"], 
                            prompt_length=meta_prompt["length"], 
                            max_gen_len=args.max_gen_len, 
                            gamma=args.gamma,
                            temperature=args.temperature,
                            top_p=args.top_p,
                        )
            # Clear CUDA cache to free memory
            torch.cuda.empty_cache()

            # Compute actual non-zero tokens in output
            spec_non_zero = (spec_output_ids[0] != 0).sum().item()
            spec_tokens_per_sec = spec_non_zero / spec_time
            
            # Calculate accuracy compared to vanilla
            spec_accuracy = calculate_accuracy(
                spec_output_ids[0].cpu(), vanilla_output_ids[0].cpu()
            )
            
            prompt_results["specattn"] = {
                "output_ids": spec_output_ids[0].cpu(),
                "tokens": spec_non_zero,
                "count": spec_count,
                "time": spec_time,
                "tokens_per_sec": spec_tokens_per_sec,
                "accuracy": spec_accuracy,
                "number_of_accepted_ids" : spec_count.item(),
                "kv_reduction": kv_reduction if kv_reduction else 0.0
            }
            
            # Add to prompt table
            prompt_table.add_row([
                i, "specattn", spec_non_zero, f"{spec_time:.4f}", 
                f"{spec_tokens_per_sec:.2f}", f"{spec_accuracy:.4f}", 
                spec_count, f"{kv_reduction:.4f}" if kv_reduction else "N/A"
            ])
            
            # Log the decoded outputs
            prompt_info = f"\n\nPrompt {i}:\n{meta_prompt['prompt']}\n"
            print(prompt_info)
            f_detail.write(prompt_info)
            
            vanilla_output = f"Vanilla output:\n{tokenizer.decode(vanilla_output_ids[0])}\n"
            print(vanilla_output)
            f_detail.write(vanilla_output)
            
            vanilla_torch_output = f"Vanilla torch output:\n{tokenizer.decode(vanilla_torch_output_ids[0])}\n"
            print(vanilla_torch_output)
            f_detail.write(vanilla_torch_output)
            
            spec_decode_output = f"SpecDecode output:\n{tokenizer.decode(spec_decode_output_ids[0])}\n"
            print(spec_decode_output)
            f_detail.write(spec_decode_output)
            
            spec_output = f"SpecAttn output:\n{tokenizer.decode(spec_output_ids[0])}\n"
            print(spec_output)
            f_detail.write(spec_output)
            
            print(f"Accuracy vs Vanilla: {spec_accuracy:.4f}")
            f_detail.write(f"Accuracy vs Vanilla: {spec_accuracy:.4f}\n")

            # Log per-stage timings, if available
            t = getattr(llama_spec, 'last_timings', None)
            if t is not None:
                timing_str = (
                    f"=== SpecAttn Stage Timings (prompt {i}) ===\n"
                    f"SpecAttn Timings (s): target_prefill={t.get('target_prefill', 0.0):.4f}, "
                    f"draft_prefill={t.get('draft_prefill', 0.0):.4f}, "
                    f"draft_decode={t.get('draft_decode', 0.0):.4f}, "
                    f"mask={t.get('mask', 0.0):.4f}, "
                    f"target_verify={t.get('target_verify', 0.0):.4f}, "
                    f"lm_head={t.get('lm_head', 0.0):.4f}\n"
                )
                print(timing_str)
                f_detail.write(timing_str)
                # store for aggregate stage averages
                prompt_results["specattn_stage_times"] = {
                    'target_prefill': float(t.get('target_prefill', 0.0)),
                    'draft_prefill': float(t.get('draft_prefill', 0.0)),
                    'draft_decode': float(t.get('draft_decode', 0.0)),
                    'mask': float(t.get('mask', 0.0)),
                    'target_verify': float(t.get('target_verify', 0.0)),
                    'lm_head': float(t.get('lm_head', 0.0)),
                }

            
            if kv_reduction:
                print(f"KV Reduction: {kv_reduction:.4f}")
                f_detail.write(f"KV Reduction: {kv_reduction:.4f}\n")
            
            # Store the prompt results
            results.append(prompt_results)
            
        # Calculate aggregate metrics
        methods = ["vanilla", "vanilla_torch", "specdecode", "specattn"]
        aggregates = defaultdict(lambda: {
            "tokens": 0, 
            "time": 0, 
            "accuracy": [], 
            "kv_reduction": [],
            "number_of_accepted_ids" : []
        })
        
        for prompt_result in results:
            for method in methods:
                method_result = prompt_result[method]
                aggregates[method]["tokens"] += method_result["tokens"]
                aggregates[method]["time"] += method_result["time"]
                aggregates[method]["accuracy"].append(method_result["accuracy"])
                aggregates[method]["kv_reduction"].append(method_result["kv_reduction"])
                aggregates[method]["number_of_accepted_ids"].append(method_result["number_of_accepted_ids"])
        
        # Add aggregates to metrics table
        for method in methods:
            agg = aggregates[method]
            total_tokens = agg["tokens"]
            total_time = agg["time"]
            tokens_per_sec = total_tokens / total_time if total_time > 0 else 0
            avg_accuracy = np.mean(agg["accuracy"])
            avg_kv_reduction = np.mean(agg["kv_reduction"])
            avg_number_of_accepted_ids = np.mean(agg["number_of_accepted_ids"])
            
            metrics_table.add_row([
                method, total_tokens, f"{total_time:.4f}", 
                f"{tokens_per_sec:.2f}", f"{avg_accuracy:.4f}",
                f"{avg_kv_reduction:.4f}", f"{avg_number_of_accepted_ids:.4f}"
            ])
        
        # Compute average stage timings (per prompt) for SpecDecode and SpecAttn
        stage_keys = ["target_prefill", "draft_prefill", "draft_decode", "mask", "target_verify", "lm_head"]
        stage_totals = {"specdecode": {k: 0.0 for k in stage_keys},
                        "specattn": {k: 0.0 for k in stage_keys}}
        stage_counts = {"specdecode": 0, "specattn": 0}
        for pr in results:
            if "specdecode_stage_times" in pr:
                for k in stage_keys:
                    stage_totals["specdecode"][k] += float(pr["specdecode_stage_times"].get(k, 0.0))
                stage_counts["specdecode"] += 1
            if "specattn_stage_times" in pr:
                for k in stage_keys:
                    stage_totals["specattn"][k] += float(pr["specattn_stage_times"].get(k, 0.0))
                stage_counts["specattn"] += 1
        # Build a PrettyTable for stage timings (averages)
        stage_table = PrettyTable()
        stage_table.field_names = ["Method"] + [k for k in stage_keys] + ["total"]
        for method in ["specdecode", "specattn"]:
            if stage_counts[method] > 0:
                avgs = {k: (stage_totals[method][k] / stage_counts[method]) for k in stage_keys}
                total_avg = sum(avgs.values())
                stage_table.add_row([method] + [f"{avgs[k]:.4f}" for k in stage_keys] + [f"{total_avg:.4f}"])

        # Print and save summary tables
        summary = "\n\nAggregate Metrics:\n"
        summary += metrics_table.get_string()
        summary += "\n\nPer-Prompt Results:\n"
        summary += prompt_table.get_string()
        summary += "\n\nStage Timings (avg seconds per prompt):\n"
        summary += stage_table.get_string()
        
        print(summary)
        f_detail.write(summary)
        f_summary.write(summary)
        
        # Final summary
        conclusion = "\n\nConclusion:\n"
        spec_speedup = aggregates["specattn"]["tokens"] / aggregates["specattn"]["time"] / (aggregates["vanilla"]["tokens"] / aggregates["vanilla"]["time"]) if aggregates["vanilla"]["time"] > 0 and aggregates["specattn"]["time"] > 0 else 0
        spec_accuracy = np.mean(aggregates["specattn"]["accuracy"])
        spec_kv_red = np.mean(aggregates["specattn"]["kv_reduction"])
        
        conclusion += f"SpecAttn provides a {spec_speedup:.2f}x speedup over vanilla with {spec_accuracy:.4f} accuracy.\n"
        conclusion += f"Average KV reduction: {spec_kv_red:.4f}\n"
        conclusion += f"Gamma value: {args.gamma}, Temperature: {args.temperature}, Top_p: {args.top_p}\n"
        
        print(conclusion)
        f_detail.write(conclusion)
        f_summary.write(conclusion)
    
    # Save CSV files with detailed metrics
    csv_detailed = os.path.join(results_dir, f"{args.task}_detailed_metrics.csv")
    csv_summary = os.path.join(results_dir, f"{args.task}_summary_metrics.csv")
    
    # Detailed CSV with per-prompt metrics
    detailed_data = []
    for idx, result in enumerate(results):
        for method in methods:
            detailed_data.append({
                'prompt_id': idx,
                'method': method,
                'tokens': result[method]['tokens'],
                'time': result[method]['time'],
                'tokens_per_sec': result[method]['tokens_per_sec'],
                'accuracy': result[method]['accuracy'],
                'kv_reduction': result[method]['kv_reduction'],
                'number_of_accepted_ids': result[method]['number_of_accepted_ids']
            })
    
    df_detailed = pd.DataFrame(detailed_data)
    df_detailed.to_csv(csv_detailed, index=False)
    
    # Summary CSV with aggregate metrics
    summary_data = []
    for method in methods:
        summary_data.append({
            'method': method,
            'total_tokens': aggregates[method]['tokens'],
            'total_time': aggregates[method]['time'],
            'tokens_per_sec': aggregates[method]['tokens'] / aggregates[method]['time'] if aggregates[method]['time'] > 0 else 0,
            'avg_accuracy': np.mean(aggregates[method]['accuracy']),
            'avg_kv_reduction': np.mean(aggregates[method]['kv_reduction']),
            'avg_number_of_accepted_ids': np.mean(aggregates[method]['number_of_accepted_ids'])
        })
    
    df_summary = pd.DataFrame(summary_data)
    df_summary.to_csv(csv_summary, index=False)
    
    print(f"\nResults saved to:")
    print(f"  - Detailed file: {detailed_file}")
    print(f"  - Summary file: {summary_file}")
    print(f"  - Detailed CSV: {csv_detailed}")
    print(f"  - Summary CSV: {csv_summary}")
