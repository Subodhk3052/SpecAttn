from llama_glide import LlamaGlide
from llama_spec_attn import LlamaSpecAttn
from transformers import AutoTokenizer, AutoConfig
import torch
import os
import json
import argparse


import time
import numpy as np
from transformers import AutoConfig, AutoTokenizer
from collections import defaultdict
import pandas as pd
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
    "vicuna7b": {
        "target": "lmsys/vicuna-7b-v1.5-16k",
        "draft": "sail/longspec-vicuna-7b-v1.5-16k"
    },
    "vicuna13b": {
        "target": "lmsys/vicuna-13b-v1.5-16k",
        "draft": "sail/longspec-vicuna-13b-v1.5-16k"
    },
    "longchat7b": {
        "target": "lmsys/longchat-7b-v1.5-32k",
        "draft": "sail/longspec-longchat-7b-v1.5-32k"
    },
    "longchat13b": {
        "target": "lmsys/longchat-13b-16k",
        "draft": "sail/longspec-longchat-13b-16k"
    },
    "llama8b": {
        "target": "gradientai/Llama-3-8B-Instruct-262k",
        "draft": "sail/longspec-Llama-3-8B-Instruct-262k"
    },
    "opt": {
        "draft": "facebook/opt-350m",
        "target": "facebook/opt-6.7b"
    },
    "llamaspec": {
        "draft": "JackFram/llama-68m",
        "target": "meta-llama/Llama-2-7b-hf"
    },
}

def calculate_accuracy(spec_output_ids, vanilla_output_ids):
    """Calculate accuracy between spec_attn and vanilla outputs, ignoring padding zeros."""
    # Find the maximum index of non-zero values in both arrays
    # spec_non_zero = (spec_output_ids != 0).nonzero()
    # vanilla_non_zero = (vanilla_output_ids != 0).nonzero()
    
    # if len(spec_non_zero[0]) == 0 or len(vanilla_non_zero[0]) == 0:
    #     return 0.0
    
    # spec_max_idx = spec_non_zero[0].max().item()
    # vanilla_max_idx = vanilla_non_zero[0].max().item()
    
    # # Use the minimum of the two max indices to compare only valid tokens
    # max_idx = min(spec_max_idx, vanilla_max_idx)
    
    # Compare only non-zero tokens up to max_idx
    correct = (spec_output_ids[:vanilla_output_ids.numel()] == vanilla_output_ids).sum().item()
    total = vanilla_output_ids.numel()
    
    return correct / total if total > 0 else 0.0


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", default="vicuna7b", type=str)
    parser.add_argument("--method", type=str, default="compare_all")
    parser.add_argument("--task", default="lcc", type=str, choices=[
        "gov_report", "qmsum", "multi_news", "lcc", "repobench-p"
    ])
    parser.add_argument("--data_path_prefix", type=str)
    parser.add_argument("--test_length", default=30, type=int)
    parser.add_argument("--max_gen_len", default=10, type=int)
    parser.add_argument("--temperature", default=0.0, type=float)
    parser.add_argument("--top_p", default=0.9, type=float)
    parser.add_argument("--gamma", default=4, type=int, help='sequence length')
    parser.add_argument("--mapping_file", default="mapping.json", type=str, help='sequence length')
    
    args = parser.parse_args()
    return args


if __name__ == "__main__":
    args = get_args()

    log_path = "./long-bench_results"
    if not os.path.exists(log_path):
        os.makedirs(log_path)
    
    # Update log file name to include model details
    log_file_base = f"output_{args.task}_{args.model_name}"
    log_file = os.path.join(log_path, f"{log_file_base}.txt")

    record_path = f"{log_path}/{args.task}"
    if not os.path.exists(record_path):
        os.makedirs(record_path)

    prompt_format = dataset2prompt[args.task]

    context_length = {
        "longchat7b": 32768,
        "longchat13b": 16384,
        "vicuna7b": 16384,
        "vicuna13b": 16384,
        "llama8b": 262000,
        "opt": 38000,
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
    
    # Create all model variants at once
    if args.method == "compare_all":
        llama_spec = LlamaSpecAttn(config, target_model_name, draft_model_name, args.mapping_file, args.top_p)
        llama_glide = LlamaGlide(config, target_model_name, draft_model_name)
    elif args.method == "specattn":
        llama_spec = LlamaSpecAttn(config, target_model_name, draft_model_name, args.mapping_file)
        llama_glide = None
    else:
        llama_spec = None
        llama_glide = LlamaGlide(config, target_model_name, draft_model_name)
    
    meta_prompts = []
    data_path = os.path.join(args.data_path_prefix, f"{args.task}.jsonl")
    data_task = [json.loads(line) for line in open(data_path).readlines()]
    for raw_data in data_task:
        prompt = prompt_format.format(**raw_data)
        words = prompt.split()

        # Take only the first 500 words (if there are that many)
        trimmed_prompt = ' '.join(words[:500])
        a = tokenizer(trimmed_prompt, return_tensors="pt", padding=True, padding_side="right")
        a_cuda = a['input_ids'].cuda()
        len_cuda = a['attention_mask'].sum(dim=-1).cuda()
        meta_prompts.append({
            "prompt": trimmed_prompt,
            # "prompt": ,
            "length": a['attention_mask'].sum(dim=-1).cuda(),
            "input_ids": a_cuda,
            "task": args.task,
        })
    if args.test_length == 0:
        args.test_length = len(meta_prompts)
    
    # Create results storage
    results = []
    
    # Create output file
    output_file = f"{log_path}/{args.task}_{draft_model_name.split('/')[-1]}_{target_model_name.split('/')[-1]}_comparison.txt"
    
    with open(output_file, 'w') as f_out, torch.inference_mode():
        # Header information
        header = f"Comparison of models: {args.model_name}\n"
        header += f"Draft model: {draft_model_name}\n"
        header += f"Target model: {target_model_name}\n"
        header += f"Task: {args.task}\n"
        header += f"Temperature: {args.temperature}\n"
        header += f"Gamma (for specattn): {args.gamma}\n\n"
        
        print(header)
        f_out.write(header)
        
        # Create tables for metrics and per-prompt results
        metrics_table = PrettyTable()
        metrics_table.field_names = ["Method", "Total Tokens", "Total Time (s)", "Tokens/sec", "Accuracy vs Vanilla"]
        
        prompt_table = PrettyTable()
        prompt_table.field_names = ["Prompt ID", "Method", "Tokens", "Time (s)", "Tokens/sec", "Accuracy vs Vanilla"]
        
        # Process each prompt
        for i in range(args.test_length):
            meta_prompt = meta_prompts[i]
            prompt_results = {"prompt_id": i}
            
            # Run vanilla first to get reference output
            vanilla_output_ids, vanilla_num, vanilla_time = llama_spec.vanilla_torch_generate(
                meta_prompt["input_ids"], 
                prompt_length=meta_prompt["length"], 
                max_gen_len=args.max_gen_len
            )
            vanilla_tokens_per_sec = vanilla_num / vanilla_time
            
            prompt_results["vanilla"] = {
                "output_ids": vanilla_output_ids[0].cpu(),  # Store for accuracy comparison
                "tokens": vanilla_num,
                "time": vanilla_time,
                "tokens_per_sec": vanilla_tokens_per_sec,
                "accuracy": 1.0  # Reference accuracy
            }
            
            # Add to prompt table
            prompt_table.add_row([
                i, "vanilla", vanilla_num, f"{vanilla_time:.4f}", 
                f"{vanilla_tokens_per_sec:.2f}", "1.0000"
            ])
            
            # Run vanilla_torch (may be redundant but keeping for completeness)
            vanilla_torch_output_ids, vanilla_torch_num, vanilla_torch_time = llama_spec.vanilla_torch_generate(
                meta_prompt["input_ids"], 
                prompt_length=meta_prompt["length"], 
                max_gen_len=args.max_gen_len
            )
            vanilla_torch_tokens_per_sec = vanilla_torch_num / vanilla_torch_time
            
            
            prompt_results["vanilla_torch"] = {
                "output_ids": vanilla_torch_output_ids[0].cpu(),
                "tokens": vanilla_torch_num,
                "time": vanilla_torch_time,
                "tokens_per_sec": vanilla_torch_tokens_per_sec,
            }
            
            # Add to prompt table
            prompt_table.add_row([
                i, "vanilla_torch", vanilla_torch_num, f"{vanilla_torch_time:.4f}", 
                f"{vanilla_torch_tokens_per_sec:.2f}", "N/A"
            ])
            
            # Run specattn
            spec_output_ids, spec_count, spec_num, spec_time, spec_mask = llama_spec.spec_generate(
                meta_prompt["input_ids"], 
                prompt_length=meta_prompt["length"], 
                max_gen_len=args.max_gen_len, 
                gamma=args.gamma,
                temperature=args.temperature,
            )
            spec_tokens_per_sec = spec_num / spec_time
            
            # Calculate accuracy compared to vanilla
            spec_accuracy = calculate_accuracy(
                spec_output_ids[0].cpu(), vanilla_output_ids[0].cpu()
            )
            
            prompt_results["specattn"] = {
                "output_ids": spec_output_ids[0].cpu(),
                "tokens": spec_num,
                "count": spec_count,
                "time": spec_time,
                "tokens_per_sec": spec_tokens_per_sec,
                "accuracy": spec_accuracy
            }
            
            # Add to prompt table
            prompt_table.add_row([
                i, "specattn", spec_num, f"{spec_time:.4f}", 
                f"{spec_tokens_per_sec:.2f}", f"{spec_accuracy:.4f}"
            ])
            
            # Log the decoded outputs
            prompt_info = f"\n\nPrompt {i}:\n{meta_prompt['prompt']}\n"
            print(prompt_info)
            f_out.write(prompt_info)
            
            vanilla_output = f"Vanilla output:\n{tokenizer.decode(vanilla_output_ids[0])}\n"
            print(vanilla_output)
            f_out.write(vanilla_output)
            
            vanilla_torch_output = f"Vanilla torch output:\n{tokenizer.decode(vanilla_torch_output_ids[0])}\n"
            print(vanilla_torch_output)
            f_out.write(vanilla_torch_output)
            
            spec_output = f"SpecAttn output:\n{tokenizer.decode(spec_output_ids[0])}\n"
            print(spec_output)
            f_out.write(spec_output)
            print("Accuracy vs Vanilla:", spec_accuracy)
            # Store the prompt results
            results.append(prompt_results)
            
        # Calculate aggregate metrics
        methods = ["vanilla", "vanilla_torch", "specattn"]
        aggregates = defaultdict(lambda: {"tokens": 0, "time": 0, "accuracy": []})
        
        for prompt_result in results:
            for method in methods:
                method_result = prompt_result[method]
                aggregates[method]["tokens"] += method_result["tokens"]
                aggregates[method]["time"] += method_result["time"]
                aggregates[method]["accuracy"].append(method_result["accuracy"])
        
        # Add aggregates to metrics table
        for method in methods:
            agg = aggregates[method]
            total_tokens = agg["tokens"]
            total_time = agg["time"]
            tokens_per_sec = total_tokens / total_time
            avg_accuracy = np.mean(agg["accuracy"])
            
            metrics_table.add_row([
                method, total_tokens, f"{total_time:.4f}", 
                f"{tokens_per_sec:.2f}", f"{avg_accuracy:.4f}"
            ])
        
        # Print and save summary tables
        summary = "\n\nAggregate Metrics:\n"
        summary += metrics_table.get_string()
        summary += "\n\nPer-Prompt Results:\n"
        summary += prompt_table.get_string()
        
        print(summary)
        f_out.write(summary)
        
        # Final summary
        conclusion = "\n\nConclusion:\n"
        spec_speedup = aggregates["specattn"]["tokens"] / aggregates["specattn"]["time"] / (aggregates["vanilla"]["tokens"] / aggregates["vanilla"]["time"])
        spec_accuracy = np.mean(aggregates["specattn"]["accuracy"])
        
        conclusion += f"SpecAttn provides a {spec_speedup:.2f}x speedup over vanilla with {spec_accuracy:.4f} accuracy.\n"
        conclusion += f"Gamma value: {args.gamma}, Temperature: {args.temperature}\n"
        
        print(conclusion)
        f_out.write(conclusion)
    
    print(f"\nResults saved to {output_file}")
    
    # You can add this if you want to debug the results
    # breakpoint()

