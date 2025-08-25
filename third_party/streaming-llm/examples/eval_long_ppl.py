"""
StreamingLLM Perplexity Evaluation Script

This script evaluates language model perplexity using the StreamingLLM approach
with StartRecentKVCache for efficient long-context processing.

Features:
- Supports pg-19 dataset (Project Gutenberg books) and WikiText
- Configurable KV cache management with start_size and recent_size
- Position shift support for extended context
- Text truncation to max_length for memory efficiency
- StreamingLLM approach for long-context evaluation

Usage examples:

# With pg-19 dataset (Project Gutenberg books)
python eval_long_ppl.py --dataset_name pg19 --num_samples 10 --enable_start_recent_kv_cache --start_size 4 --recent_size 256

# With WikiText dataset (default)
python eval_long_ppl.py --enable_start_recent_kv_cache --start_size 4 --recent_size 256

# With custom model
python eval_long_ppl.py --model_name_or_path meta-llama/Llama-2-7b-hf --dataset_name pg19 --num_samples 5

# With position shift for extended context
python eval_long_ppl.py --dataset_name pg19 --enable_start_recent_kv_cache --enable_pos_shift --start_size 4 --recent_size 512

# With custom max length (truncates longer texts)
python eval_long_ppl.py --dataset_name pg19 --max_length 4096 --num_samples 3 --enable_start_recent_kv_cache --start_size 4 --recent_size 256
"""

import torch
from tqdm import tqdm
import os
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset
from torch.nn import CrossEntropyLoss
from streaming_llm.kv_cache import StartRecentKVCache
from streaming_llm.utils import parse_args, load

device = "cuda"

args = parse_args()

# Enhanced dataset loading with pg-19 support
if args.dataset_name == "pg19" or args.dataset_name == "emozilla/pg19-test":
    # Load pg-19 dataset
    if args.task is not None and args.task != "wikitext-2-raw-v1":
        print(f"Info: pg-19 dataset doesn't use task parameter, ignoring '{args.task}'")
    
    if args.split is not None and args.split != "test":
        print(f"Info: pg-19 dataset only supports 'test' split, using 'test' instead of '{args.split}'")
    
    print("Loading pg-19 dataset (Project Gutenberg books)...")
    data = load_dataset("emozilla/pg19-test", split="test")
    print(f"✓ Loaded pg-19 test dataset with {len(data)} book samples")
    print(f"✓ Each sample contains a full book from Project Gutenberg")
    print(f"✓ Dataset is designed for long-context language modeling evaluation")
    print(f"✓ Long books will be truncated to {args.max_length} tokens for evaluation")
else:
    # Original dataset loading logic
    print(f"Loading dataset: {args.dataset_name}")
    if args.task:
        print(f"Task: {args.task}")
    print(f"Split: {args.split}")
    data = load_dataset(args.dataset_name, args.task, split=args.split)
    print(f"✓ Loaded dataset with {len(data)} samples")
    print(f"✓ Sequences will be truncated to {args.max_length} tokens if longer")

model, tokenizer = load(args.model_name_or_path)

nlls = []
loss_fn = CrossEntropyLoss(reduction="none")
past_key_values = None

if args.enable_start_recent_kv_cache:
    if "llama" in model.config.model_type:
        k_seq_dim = v_seq_dim = 2
    elif "mpt" in model.config.model_type:
        v_seq_dim = 2
        k_seq_dim = 3
    elif "pythia" in model.config.model_type:
        k_seq_dim = v_seq_dim = 2
    elif "falcon" in model.config.model_type:
        v_seq_dim = 1
        k_seq_dim = 1
    else:
        raise ValueError(f"got {model.config.model_type}")
    kv_cache = StartRecentKVCache(
        start_size=args.start_size,
        recent_size=args.recent_size,
        k_seq_dim=k_seq_dim,
        v_seq_dim=v_seq_dim,
    )
else:
    kv_cache = None

if args.enable_pos_shift:
    if "llama" in model.config.model_type:
        from streaming_llm.pos_shift.modify_llama import enable_llama_pos_shift_attention

        enable_llama_pos_shift_attention(model)
    elif "falcon" in model.config.model_type:
        from streaming_llm.pos_shift.modify_falcon import (
            enable_falcon_pos_shift_attention,
        )

        enable_falcon_pos_shift_attention(model)
    elif "gpt_neox" in model.config.model_type:
        from streaming_llm.pos_shift.modify_gpt_neox import (
            enable_gpt_neox_pos_shift_attention,
        )

        enable_gpt_neox_pos_shift_attention(model)
    elif "mpt" in model.config.model_type:
        pass
    else:
        raise ValueError(f"got {model.config.model_type}")


os.makedirs(args.output_dir, exist_ok=True)
f = open(f"{args.output_dir}/log.txt", "w")

num_eval_tokens = 0
for i, text in enumerate(data["text"][: args.num_samples]):
    print(f"\n{'='*60}")
    print(f"Processing sample {i+1}/{min(args.num_samples, len(data['text']))}")
    
    if args.dataset_name in ["pg19", "emozilla/pg19-test"]:
        print(f"Book length: {len(text)} characters")
        print(f"Preview: {text[:200]}...")
    
    encodings = tokenizer(text, return_tensors="pt", truncation=True, max_length=args.max_length)

    print(f"Tokenized length: {encodings.input_ids.size(1)} tokens (max: {args.max_length})")
    print(f"First 10 tokens: {encodings.input_ids[:, :10]}")

    seq_len = encodings.input_ids.size(1)
    if seq_len < 1:
        print("Sample too short, skipping...")
        continue
        
    pbar = tqdm(range(0, seq_len - 1), desc=f"Evaluating sample {i+1}")

    for idx in pbar:

        input_ids = encodings.input_ids[:, idx : idx + 1].to(device)
        with torch.no_grad():
            outputs = model(
                input_ids,
                past_key_values=past_key_values,
                use_cache=True,
            )
            logits = outputs.logits.view(-1, model.config.vocab_size)
            past_key_values = outputs.past_key_values
            label = encodings.input_ids[:, idx + 1 : idx + 2].to(logits.device).view(-1)
            neg_log_likelihood = loss_fn(logits, label)

            if kv_cache is not None:
                past_key_values = kv_cache(past_key_values)
        pbar.set_description(
            f"nll: {neg_log_likelihood.item():.2f}, ppl: {torch.exp(neg_log_likelihood).item():.2f}"
        )
        if idx > 204:
            nlls.append(neg_log_likelihood)
        print(neg_log_likelihood.item(), file=f, flush=True)
        num_eval_tokens += 1
        if args.num_eval_tokens is not None and num_eval_tokens >= args.num_eval_tokens:
            break
    if args.num_eval_tokens is not None and num_eval_tokens >= args.num_eval_tokens:
        break

f.close()

# Calculate and display results
ppl = torch.exp(torch.stack(nlls).mean())
print(f"\n{'='*60}")
print("EVALUATION RESULTS")
print(f"{'='*60}")
print(f"Dataset: {args.dataset_name}")
if args.dataset_name in ["pg19", "emozilla/pg19-test"]:
    print(f"Dataset type: Project Gutenberg books (long-context)")
else:
    print(f"Task: {args.task}")
print(f"Split: {args.split}")
print(f"Max sequence length: {args.max_length} tokens")
print(f"Samples processed: {min(args.num_samples, len(data['text']))}")
print(f"Total tokens evaluated: {num_eval_tokens}")
print(f"Final perplexity: {ppl.item():.4f}")

if args.enable_start_recent_kv_cache:
    print(f"\nStreamingLLM KV Cache Settings:")
    print(f"  Start size: {args.start_size} tokens")
    print(f"  Recent size: {args.recent_size} tokens")
    print(f"  Total cache size: {args.start_size + args.recent_size} tokens")
else:
    print(f"\nKV Cache: Disabled (full attention)")

if args.enable_pos_shift:
    print(f"Position shift: Enabled (extended context support)")

print(f"\nResults saved to: {args.output_dir}/")
print(f"  - log.txt: Individual token NLL values")
print(f"  - ppl.txt: Final perplexity value")

with open(f"{args.output_dir}/ppl.txt", "w") as f:
    f.write(f"{ppl.item()}\n")
