from typing import Optional
import time
import queue
import threading

import torch
from torch import nn
import torch.nn.functional as F
import json
from torch.autograd.profiler import record_function

from llama import LlamaForCausalLM, LlamaRotaryEmbedding, LlamaRMSNorm, LlamaMLP, apply_rotary_pos_emb
from llama_draft import LlamaDraftForCausalLM
from triton_kernels.triton_tree_attn import attention as tree_attention
from transformers import AutoModelForCausalLM, AutoTokenizer, OPTForCausalLM
from torch.nn.utils.rnn import pad_sequence

from dataclasses import dataclass
import random
from transformers import LlamaConfig
from transformers.utils import ModelOutput
from transformers.modeling_utils import PreTrainedModel
from uuid import uuid4
from triton_kernels.sorting_free_nucleus import top_p_triton_optimized


@dataclass
class CausalLMOutputWithPast(ModelOutput):
    llm_loss: Optional[torch.FloatTensor] = None
    loss: Optional[torch.FloatTensor] = None

def create_attention_mask(attention_weights: torch.Tensor, top_p=0.9):
    attn_shape = attention_weights.shape
    output_mask = attention_weights.new_zeros((attn_shape[0]+1, attn_shape[1] + 1))
    
    output_mask = (top_p_triton_optimized(attention_weights, top_p, output_mask=output_mask)).to(attention_weights.device, torch.bool)
    output_mask[-1] = output_mask[-2]
    output_mask[-1, -1] = 1
    # output_mask[range(-1, -attn_shape[0]-1, -1), range(-1, -attn_shape[0]-1, -1)] = 1
    return output_mask

def create_attention_mask_torch(attention_weights: torch.Tensor, top_p=0.9):
    if not attention_weights.is_cuda:
        attention_weights = attention_weights.cuda()
    num_q, total_seq_len = attention_weights.shape
    if top_p == 1:
        mask = torch.tril(torch.ones((num_q + 1, total_seq_len + 1), dtype=torch.bool, device=attention_weights.device), diagonal=total_seq_len-num_q)       
        return mask
    
    
    # Initialize mask with all False (all masked out initially)
    mask = attention_weights.new_zeros((num_q + 1, total_seq_len + 1), dtype=torch.bool, device=attention_weights.device)
    
    # Sort the probabilities in descending order for all queries at once
    sorted_probs, indices = torch.sort(attention_weights, dim=1, descending=True)
    
    # Compute cumulative probabilities
    cumulative_probs = torch.cumsum(sorted_probs, dim=1)
    
    # Create a mask where cumulative probability is less than or equal to top_p
    nucleus_mask = cumulative_probs <= top_p
    
    # Handle edge case: ensure at least one token is selected per query
    # empty_rows = ~torch.any(nucleus_mask, dim=1)
    # if torch.any(empty_rows):
    #     nucleus_mask[empty_rows, 0] = True
    # Use advanced indexing to set True values in the mask
    for i in range(num_q):
        row_indices = indices[i][nucleus_mask[i]]
        mask[i, row_indices] = True
    mask[-1] = mask[-2]
    mask[-1, -1] = 1
    # Include last few tokens in the mask
    # apply causal mask
    # last_k = 5  # Number of last tokens to include
    # filter1 = torch.tril(torch.ones_like(mask), diagonal=total_seq_len-num_q).bool()
    # filter2 = ~torch.tril(torch.ones_like(mask), diagonal=total_seq_len-num_q - last_k).bool()
    # mask = mask | (filter1 & filter2)
    
    return mask

class LlamaSpecAttn(LlamaForCausalLM):
    def __init__(self, config, target_model_path, draft_model_path, mapping_path, top_p=0.8):
        super().__init__(config)
        model = LlamaForCausalLM.from_pretrained(target_model_path, torch_dtype=torch.float16, device_map="auto")
        self.draft_model = LlamaDraftForCausalLM.from_pretrained(
            draft_model_path,
            torch_dtype=torch.float16,
            device_map="auto",
        )
        # self.draft_model = AutoModelForCausalLM.from_pretrained(
        #     draft_model_path,
        #     torch_dtype=self.dtype,
        #     device_map="auto",
        # )
        self.model = model.model
        self.lm_head = model.lm_head
        self.top_p = top_p
        self.mapping_path = mapping_path
        for param in self.model.parameters():
            param.requires_grad = False

        for param in self.lm_head.parameters():
            param.requires_grad = False

        for param in self.draft_model.model.parameters():
            param.requires_grad = False
        self.load_best_mapping(mapping_path)
        self.planners = {}
        self.draft_model.eval()
        self.post_init()
        
        
    def load_best_mapping(self, mapping_file):
        """
        Load the best mapping from a file.
        Format expected: "Small Layer X: Mapped to Large Layers [Y, Z, ...]"
        """
        self.best_mapping = {}
        with open(mapping_file, "r") as f:
            mapping_data = json.load(f)

        # Convert the loaded JSON data into the expected format
        for small_layer, large_layers in mapping_data.items():
            self.best_mapping[int(small_layer)] = [int(layer) for layer in large_layers]
        # Invert the mapping so that each large layer maps to a single small layer
        self.inverted_mapping = {}
        for small_layer, large_layers in self.best_mapping.items():
            for large_layer in large_layers:
                self.inverted_mapping[large_layer] = small_layer
        # Update attention modules with the new mapping
        self.model.layer_mapping = self.inverted_mapping
        print(f"Loaded best mapping: {self.best_mapping}")
        return True

    def compute_fused_loss(self, hidden_states, labels):
        shift_hidden_states = hidden_states[..., :-1, :].float().contiguous()
        shift_labels = labels[..., 1:].contiguous()
        lm_head_weight = self.lm_head.weight.float().contiguous()

        shift_hidden_states = shift_hidden_states.view(-1, self.config.hidden_size)
        shift_labels = shift_labels.view(-1)

        lce = LigerFusedLinearCrossEntropyLoss(reduction="mean")
        loss = lce(lm_head_weight, shift_hidden_states, shift_labels)
        return loss
    
    def compute_loss(self, hidden_states, labels):
        logits = self.lm_head(hidden_states).float()
        loss_fn = torch.nn.CrossEntropyLoss()
        loss = loss_fn(logits[:, :-1].reshape(-1, logits.size(-1)), labels[:, 1:].reshape(-1))
        return loss

    def forward(
        self,
        input_ids,
        labels,
        position_ids=None,
        cache_lens=None,
        **kwargs,
    ):
        raise NotImplementedError("Forward method is not implemented. Use forward_with_cache instead.")
    
    def vanilla_generate(self, input_ids, prompt_length, max_gen_len=64, eos_id=151645):
        assert input_ids != None, "please give the input"
        # print(input_ids)
        bsz = input_ids.size(0)
        output_ids = input_ids.new_zeros((bsz, max_gen_len))
        
        self.set_max_gen_len(max_gen_len)
        
        cache_lens = input_ids.new_zeros((bsz)).int()
        hidden_states = self.model.forward(input_ids, exec_type="prefill").last_hidden_state
        input_len = prompt_length
        output_ids[:, 0] = self.lm_head(hidden_states[range(bsz), input_len-1, :]).argmax(dim=-1)
        cache_lens += input_len
        num = 0

        torch.cuda.synchronize()
        start_time = time.time()

        # autoregressive decoding
        for _ in range(1, max_gen_len):
            input_ids = output_ids[range(bsz), cache_lens - input_len].view(bsz, -1)
            hidden_states = self.model.forward(input_ids, cache_lens=cache_lens.clone(), exec_type="decoding").last_hidden_state
            llm_output = self.lm_head(hidden_states[:, -1, :]).argmax(dim=-1)
            cache_lens += 1
            num += bsz
            output_ids[range(bsz), cache_lens - input_len] = llm_output.view(-1)
            if (output_ids.eq(self.config.eos_token_id)).any():
                break

        torch.cuda.synchronize()
        end_time = time.time()
        elapsed_time = end_time - start_time

        return output_ids, num, elapsed_time

    def vanilla_torch_generate(self, input_ids, prompt_length, max_gen_len=64, eos_id=151645):
        assert input_ids != None, "please give the input"
        bsz = input_ids.size(0)
        output_ids = input_ids.new_zeros((bsz, max_gen_len))
        
        self.set_max_gen_len(max_gen_len)
        
        cache_lens = input_ids.new_zeros((bsz)).int()
        hidden_states = self.model.forward(input_ids, exec_type="prefill_torch").last_hidden_state
        input_len = prompt_length
        output_ids[:, 0] = self.lm_head(hidden_states[range(bsz), input_len-1, :]).argmax(dim=-1)
        cache_lens += input_len
        num = 0

        torch.cuda.synchronize()
        start_time = time.time()

        # autoregressive decoding
        for _ in range(1, max_gen_len):
            input_ids = output_ids[range(bsz), cache_lens - input_len].view(bsz, -1)
            hidden_states = self.model.forward(input_ids, cache_lens=cache_lens.clone(), exec_type="decoding_torch").last_hidden_state
            llm_output = self.lm_head(hidden_states[:, -1, :]).argmax(dim=-1)
            cache_lens += 1
            num += bsz
            output_ids[range(bsz), cache_lens - input_len] = llm_output.view(-1)
            if (output_ids.eq(self.config.eos_token_id)).any():
                break

        torch.cuda.synchronize()
        end_time = time.time()
        elapsed_time = end_time - start_time

        return output_ids, num, elapsed_time

    def spec_attn_generate(self, input_ids, prompt_length, gamma=4, max_gen_len=64, eos_id=151645, temperature=0.0, top_p=0.9, full_attention=False):  
        assert input_ids != None, "please give the input"
        bsz = input_ids.size(0)
        output_ids = input_ids.new_zeros((bsz, max_gen_len + gamma))
        spec_mask = input_ids.new_zeros((bsz, max_gen_len + gamma))
        masking_time = 0
        # Per-stage timing accumulators (in seconds)
        timings = {
            'target_prefill': 0.0,
            'draft_prefill': 0.0,
            'draft_decode': 0.0,
            'mask': 0.0,
            'target_verify': 0.0,
            'lm_head': 0.0,
        }
        self.set_max_gen_len(max_gen_len + 128)
        
        cache_lens = input_ids.new_zeros((bsz)).int()
        with record_function("target_prefill"):
            start_ev = torch.cuda.Event(enable_timing=True)
            end_ev = torch.cuda.Event(enable_timing=True)
            torch.cuda.synchronize(); start_ev.record()
            hidden_states = self.model.forward(input_ids, exec_type="prefill")["last_hidden_state"]
            end_ev.record(); torch.cuda.synchronize()
            timings['target_prefill'] += start_ev.elapsed_time(end_ev) / 1000.0
        input_len = prompt_length
        with record_function("lm_head_first_token"):
            start_ev = torch.cuda.Event(enable_timing=True)
            end_ev = torch.cuda.Event(enable_timing=True)
            torch.cuda.synchronize(); start_ev.record()
            logits = self.lm_head(hidden_states[range(bsz), input_len-1, :])
            output_ids[:, 0] = logits.argmax(dim=-1)
            end_ev.record(); torch.cuda.synchronize()
            timings['lm_head'] += start_ev.elapsed_time(end_ev) / 1000.0
        cache_lens += input_len
        draft_cache_lens = cache_lens.clone()
        spec_buffer = output_ids.new_zeros((bsz, gamma + 1))
        spec_buffer[:, 0] = output_ids[:, 0]
        spec_logits = output_ids.new_zeros((bsz, gamma + 1, self.vocab_size), dtype=torch.float32)
        spec_logits[:, 0] = logits
        
        with record_function("draft_prefill"):
            start_ev = torch.cuda.Event(enable_timing=True)
            end_ev = torch.cuda.Event(enable_timing=True)
            torch.cuda.synchronize(); start_ev.record()
            self.draft_model(input_ids=input_ids, exec_type="prefill_torch")
            end_ev.record(); torch.cuda.synchronize()
            timings['draft_prefill'] += start_ev.elapsed_time(end_ev) / 1000.0

        # spec tokens
        double_flag = False
        next_spec_start_token = output_ids.new_zeros((bsz, 2))
        count = 0
        num = 0
        next_spec_start_token[:, 0] = output_ids[:, 0]

        torch.cuda.synchronize()
        start_time = time.time()
        num_kv_done = 0
        max_num_kv = 0
        # record_time = time.time()
        # autoregressive decoding
        for out_index in range(1, max_gen_len):
            draft_attention_arr = []
            
            # speculative decoding  
            for spec_steps in range(0, gamma):
                # we should use draft_cache_lens for indexing hidden_states and output_ids, even position_ids.
                # spec_steps is only used for checking different conditions.
                # to avoid any confusion.
                # cache lens is exactly the length of kv cache, so, it will also be the first one of position_ids.
                
                if double_flag and (spec_steps == 0):
                    # double batch id, if double accept, then gather the -1 token, else, gather the -2 token.
                    with record_function("draft_decode"):
                        start_ev = torch.cuda.Event(enable_timing=True)
                        end_ev = torch.cuda.Event(enable_timing=True)
                        torch.cuda.synchronize(); start_ev.record()
                        draft_outputs = self.draft_model(input_ids=next_spec_start_token[:, 0:2], exec_type="decoding_torch", cache_lens=draft_cache_lens, output_attentions=True)
                        end_ev.record(); torch.cuda.synchronize()
                        timings['draft_decode'] += start_ev.elapsed_time(end_ev) / 1000.0
                    draft_attentions = draft_outputs.attentions
                    draft_attention_arr.append(draft_attentions)
                    draft_logits = draft_outputs.logits
                    draft_cache_lens += 1 + double_input
                    current_logp = F.log_softmax(draft_logits[:, -2:, :], dim=-1)
                    spec_buffer[:, spec_steps + 1] = current_logp.argmax(dim=-1)[range(bsz), double_input]
                    spec_logits[:, spec_steps + 1, :] = current_logp[range(bsz), double_input, :]
                else:
                    with record_function("draft_decode"):
                        start_ev = torch.cuda.Event(enable_timing=True)
                        end_ev = torch.cuda.Event(enable_timing=True)
                        torch.cuda.synchronize(); start_ev.record()
                        draft_outputs = self.draft_model(input_ids=spec_buffer[:, spec_steps, None], exec_type="decoding_torch", cache_lens=draft_cache_lens, output_attentions=True)
                        end_ev.record(); torch.cuda.synchronize()
                        timings['draft_decode'] += start_ev.elapsed_time(end_ev) / 1000.0
                    draft_attentions = draft_outputs.attentions
                    draft_logits = draft_outputs.logits
                    draft_attention_arr.append(draft_attentions)
                    draft_cache_lens += 1
                    current_logp = F.log_softmax(draft_logits[:, -1, :], dim=-1)
                    spec_buffer[:, spec_steps + 1] = current_logp.argmax(dim=-1).view(-1,)
                    spec_logits[:, spec_steps + 1, :] = current_logp
            bsz, num_heads, q_len, k_len = draft_attention_arr[-1][-1].shape # last layer of last step
            draft_attention_masks = [] # would have len = num_layers
            # breakpoint()
            ## merge the attention of all steps into one
            for layer_idx in range(len(draft_attention_arr[-1])):
                # -1:0 because we want to have only the second attention even when there is double flag since the token before it is already verified
                if full_attention:
                    num_q = gamma
                    total_seq_len = draft_attention_arr[gamma-1][layer_idx].shape[-1]
                    mask = torch.tril(torch.ones((num_q + 1, total_seq_len + 1), dtype=torch.bool, device=draft_attention_arr[0][layer_idx].device), diagonal=total_seq_len-num_q)
                else:
                    num_q = gamma
                    total_seq_len = draft_attention_arr[gamma-1][layer_idx].shape[-1]
                    mask_start_time = time.time()
                    with record_function("mask_build"):
                        mask = create_attention_mask(pad_sequence([draft_attention_arr[idx][layer_idx][:,:,-1:,:].mean(dim=1).squeeze() for idx in range(gamma)], batch_first=True, padding_value=0), top_p=top_p)
                    # dummy_weights = torch.tril(torch.ones((num_q, total_seq_len), dtype=torch.bool, device=draft_attention_arr[0][layer_idx].device), diagonal=total_seq_len-num_q)/10000
                    # mask = torch.tril(torch.ones((num_q + 1, total_seq_len + 1), dtype=torch.bool, device=draft_attention_arr[0][layer_idx].device), diagonal=total_seq_len-num_q)
                    # mask = create_attention_mask(dummy_weights, top_p=top_p)
                    mask_end_time = time.time()
                    masking_time += mask_end_time - mask_start_time
                    timings['mask'] += (mask_end_time - mask_start_time)
                   
                draft_attention_masks.append(mask)
                num_kv_done += mask.sum()
                num_q, num_kv = mask.shape[-2:]
                max_num_kv += num_q * num_kv - num_q * (num_q-1) / 2
            with record_function("target_verify"):
                start_ev = torch.cuda.Event(enable_timing=True)
                end_ev = torch.cuda.Event(enable_timing=True)
                torch.cuda.synchronize(); start_ev.record()
                temp_hidden_states = self.model.forward(spec_buffer, cache_lens=cache_lens.clone(), exec_type="specattn_decoding", draft_attention_masks=draft_attention_masks)
                end_ev.record(); torch.cuda.synchronize()
                timings['target_verify'] += start_ev.elapsed_time(end_ev) / 1000.0
            hidden_states = temp_hidden_states.last_hidden_state
            
            llm_verify_logits = self.lm_head(hidden_states[:, -gamma - 1:, :])
            llm_verify_output = llm_verify_logits.argmax(dim=-1)

            if temperature > 0:
                q_probs = F.softmax(spec_logits[:, 1:, :], dim=-1)
                p_probs = F.softmax(llm_verify_logits[:, :-1, :], dim=-1)
                gather_index = spec_buffer[:, 1:].unsqueeze(-1)
                q_token_prob = torch.gather(q_probs, dim=-1, index=gather_index).squeeze(-1)
                p_token_prob = torch.gather(p_probs, dim=-1, index=gather_index).squeeze(-1)
                eps = 1e-9
                ratio = (p_token_prob + eps) / (q_token_prob + eps)
                alpha = torch.clip(ratio, 0.0, 1.0) # equal to min(ratio, 1)
                random_vals = torch.rand_like(alpha)
                accept_mask = random_vals.lt(alpha)
                p_distribution = torch.distributions.Categorical(p_probs.reshape(-1, p_probs.size(-1)), validate_args=False)
                p_resample_tokens = p_distribution.sample().reshape(bsz, gamma)
                llm_verify_output[:, :-1] = torch.where(
                    accept_mask,
                    spec_buffer[:, 1:],
                    p_resample_tokens
                )
                verification = accept_mask.cumprod(dim=-1)
                correct_len = verification.sum(dim=-1) + 1
                llm_verify_output[:, 1:] = llm_verify_output[:, 1:] * verification

            else:
                verification = llm_verify_output[:, :-1].eq(spec_buffer[:, 1:]).cumprod(dim=-1)
                correct_len = verification.sum(dim=-1) + 1
                llm_verify_output[:, 1:] = llm_verify_output[:, 1:] * verification

            row_indices = torch.arange(bsz, device=cache_lens.device).unsqueeze(1)
            col_indices = (cache_lens - input_len).unsqueeze(1) + torch.arange(1, gamma + 1, device=cache_lens.device)
            output_ids[row_indices, col_indices] = llm_verify_output[:, :gamma]

            bonus_token = llm_verify_output[range(bsz), correct_len - 1]
            output_ids[range(bsz), cache_lens - input_len + correct_len] = bonus_token
            cache_lens += correct_len
            double_input = correct_len.eq(gamma + 1).to(torch.int)
            double_flag = double_input.eq(1).any()

            if double_flag:
                next_spec_start_token[:, 0] = llm_verify_output[range(bsz), correct_len - 2]
                next_spec_start_token[:, 1] = llm_verify_output[range(bsz), correct_len - 1]
                next_spec_start_token[:, 0] = (1 - double_input.int()) * next_spec_start_token[:, 1] + double_input.int() * next_spec_start_token[:, 0]  
            else:
                next_spec_start_token[:, 0] = bonus_token
            spec_buffer[:, 0] = bonus_token

            count += (correct_len - 1).sum()
            num += bsz
            correct_len = correct_len.clamp(max=gamma)
            draft_cache_lens = cache_lens - double_input

            if (cache_lens - input_len).max() + gamma + 2 > output_ids.size(1):
                break
            # if (output_ids.eq(self.config.eos_token_id)).any():
            #     # print("double buffer spec end")
            #     break

        torch.cuda.synchronize()
        end_time = time.time()
        elapsed_time = end_time - start_time
        if not full_attention:
            elapsed_time -= masking_time
        print(f"Masking time: {masking_time} seconds")
        # Expose per-stage timings to caller
        try:
            self.last_timings = {k: float(v) for k, v in timings.items()}
            self.last_timings['mask'] = float(masking_time)
        except Exception:
            self.last_timings = timings
            
        return output_ids, count, num, elapsed_time, spec_mask, (1-num_kv_done/max_num_kv).item()

    def spec_generate(self, input_ids, prompt_length, gamma=4, max_gen_len=64, eos_id=151645, temperature=0.0):  
        assert input_ids != None, "please give the input"
        bsz = input_ids.size(0)
        output_ids = input_ids.new_zeros((bsz, max_gen_len + gamma))
        spec_mask = input_ids.new_zeros((bsz, max_gen_len + gamma))
        # Per-stage timing accumulators (in seconds) for specdecode baseline
        timings = {
            'target_prefill': 0.0,
            'draft_prefill': 0.0,
            'draft_decode': 0.0,
            'mask': 0.0,
            'target_verify': 0.0,
            'lm_head': 0.0,
        }
        
        self.set_max_gen_len(max_gen_len + 128)
        
        cache_lens = input_ids.new_zeros((bsz)).int()
        with record_function("target_prefill"):
            start_ev = torch.cuda.Event(enable_timing=True)
            end_ev = torch.cuda.Event(enable_timing=True)
            torch.cuda.synchronize(); start_ev.record()
            hidden_states = self.model.forward(input_ids, exec_type="prefill")["last_hidden_state"]
            end_ev.record(); torch.cuda.synchronize()
            timings['target_prefill'] += start_ev.elapsed_time(end_ev) / 1000.0
        input_len = prompt_length
        with record_function("lm_head_first_token"):
            start_ev = torch.cuda.Event(enable_timing=True)
            end_ev = torch.cuda.Event(enable_timing=True)
            torch.cuda.synchronize(); start_ev.record()
            logits = self.lm_head(hidden_states[range(bsz), input_len-1, :])
            output_ids[:, 0] = logits.argmax(dim=-1)
            end_ev.record(); torch.cuda.synchronize()
            timings['lm_head'] += start_ev.elapsed_time(end_ev) / 1000.0
        cache_lens += input_len
        draft_cache_lens = cache_lens.clone()
        spec_buffer = output_ids.new_zeros((bsz, gamma + 1))
        spec_buffer[:, 0] = output_ids[:, 0]
        spec_logits = output_ids.new_zeros((bsz, gamma + 1, self.vocab_size), dtype=torch.float32)
        spec_logits[:, 0] = logits

        # prefill draft model
        with record_function("draft_prefill"):
            start_ev = torch.cuda.Event(enable_timing=True)
            end_ev = torch.cuda.Event(enable_timing=True)
            torch.cuda.synchronize(); start_ev.record()
            self.draft_model(input_ids=input_ids, exec_type="prefill")
            end_ev.record(); torch.cuda.synchronize()
            timings['draft_prefill'] += start_ev.elapsed_time(end_ev) / 1000.0
        # spec tokens
        double_flag = False
        next_spec_start_token = output_ids.new_zeros((bsz, 2))
        count = 0
        num = 0
        next_spec_start_token[:, 0] = output_ids[:, 0]

        torch.cuda.synchronize()
        start_time = time.time()
        # autoregressive decoding
        for out_index in range(1, max_gen_len):
            # speculative decoding
            for spec_steps in range(0, gamma):
                # we should use draft_cache_lens for indexing hidden_states and output_ids, even position_ids.
                # spec_steps is only used for checking different conditions.
                # to avoid any confusion.

                # cache lens is exactly the length of kv cache, so, it will also be the first one of position_ids.

                if double_flag and (spec_steps == 0):
                    with record_function("draft_decode"):
                        start_ev = torch.cuda.Event(enable_timing=True)
                        end_ev = torch.cuda.Event(enable_timing=True)
                        torch.cuda.synchronize(); start_ev.record()
                        draft_outputs = self.draft_model(input_ids=next_spec_start_token[:, 0:2], exec_type="decoding", cache_lens=draft_cache_lens)
                        end_ev.record(); torch.cuda.synchronize()
                        timings['draft_decode'] += start_ev.elapsed_time(end_ev) / 1000.0
                    draft_logits = draft_outputs.logits
                    # double batch id, if double accept, then gather the -1 token, else, gather the -2 token.
                    draft_cache_lens += 1 + double_input
                    current_logp = F.log_softmax(draft_logits[:, -2:, :], dim=-1)
                    spec_buffer[:, spec_steps + 1] = current_logp.argmax(dim=-1)[range(bsz), double_input]
                    spec_logits[:, spec_steps + 1, :] = current_logp[range(bsz), double_input, :]
                else:
                    with record_function("draft_decode"):
                        start_ev = torch.cuda.Event(enable_timing=True)
                        end_ev = torch.cuda.Event(enable_timing=True)
                        torch.cuda.synchronize(); start_ev.record()
                        draft_outputs = self.draft_model(input_ids=spec_buffer[:, spec_steps, None], exec_type="decoding", cache_lens=draft_cache_lens)
                        end_ev.record(); torch.cuda.synchronize()
                        timings['draft_decode'] += start_ev.elapsed_time(end_ev) / 1000.0
                    draft_logits = draft_outputs.logits
                    draft_cache_lens += 1
                    current_logp = F.log_softmax(draft_logits[:, -1, :], dim=-1)
                    spec_buffer[:, spec_steps + 1] = current_logp.argmax(dim=-1).view(-1,)
                    spec_logits[:, spec_steps + 1, :] = current_logp
            print("Spec generate spec buffer :", spec_buffer)
            with record_function("target_verify"):
                start_ev = torch.cuda.Event(enable_timing=True)
                end_ev = torch.cuda.Event(enable_timing=True)
                torch.cuda.synchronize(); start_ev.record()
                temp_hidden_states = self.model.forward(spec_buffer, cache_lens=cache_lens.clone(), exec_type="decoding")
                end_ev.record(); torch.cuda.synchronize()
                timings['target_verify'] += start_ev.elapsed_time(end_ev) / 1000.0
            hidden_states = temp_hidden_states.last_hidden_state
            
            llm_verify_logits = self.lm_head(hidden_states[:, -gamma - 1:, :])
            llm_verify_output = llm_verify_logits.argmax(dim=-1)

            if temperature > 0:
                q_probs = F.softmax(spec_logits[:, 1:, :], dim=-1)
                p_probs = F.softmax(llm_verify_logits[:, :-1, :], dim=-1)
                gather_index = spec_buffer[:, 1:].unsqueeze(-1)
                q_token_prob = torch.gather(q_probs, dim=-1, index=gather_index).squeeze(-1)
                p_token_prob = torch.gather(p_probs, dim=-1, index=gather_index).squeeze(-1)
                eps = 1e-9
                ratio = (p_token_prob + eps) / (q_token_prob + eps)
                alpha = torch.clip(ratio, 0.0, 1.0) # equal to min(ratio, 1)
                random_vals = torch.rand_like(alpha)
                accept_mask = random_vals.lt(alpha)
                p_distribution = torch.distributions.Categorical(p_probs.reshape(-1, p_probs.size(-1)))
                p_resample_tokens = p_distribution.sample().reshape(bsz, gamma)
                llm_verify_output[:, :-1] = torch.where(
                    accept_mask,
                    spec_buffer[:, 1:],
                    p_resample_tokens
                )
                verification = accept_mask.cumprod(dim=-1)
                correct_len = verification.sum(dim=-1) + 1
                llm_verify_output[:, 1:] = llm_verify_output[:, 1:] * verification

            else:
                verification = llm_verify_output[:, :-1].eq(spec_buffer[:, 1:]).cumprod(dim=-1)
                correct_len = verification.sum(dim=-1) + 1
                llm_verify_output[:, 1:] = llm_verify_output[:, 1:] * verification

            row_indices = torch.arange(bsz, device=cache_lens.device).unsqueeze(1)
            col_indices = (cache_lens - input_len).unsqueeze(1) + torch.arange(1, gamma + 1, device=cache_lens.device)
            output_ids[row_indices, col_indices] = llm_verify_output[:, :gamma]

            bonus_token = llm_verify_output[range(bsz), correct_len - 1]
            output_ids[range(bsz), cache_lens - input_len + correct_len] = bonus_token
            cache_lens += correct_len
            double_input = correct_len.eq(gamma + 1).to(torch.int)
            double_flag = double_input.eq(1).any()

            if double_flag:
                next_spec_start_token[:, 0] = llm_verify_output[range(bsz), correct_len - 2]
                next_spec_start_token[:, 1] = llm_verify_output[range(bsz), correct_len - 1]
                next_spec_start_token[:, 0] = (1 - double_input.int()) * next_spec_start_token[:, 1] + double_input.int() * next_spec_start_token[:, 0]  
            else:
                next_spec_start_token[:, 0] = bonus_token
            spec_buffer[:, 0] = bonus_token
            
            count += (correct_len - 1).sum()
            num += bsz
            correct_len = correct_len.clamp(max=gamma)
            draft_cache_lens = cache_lens - double_input

            if (cache_lens - input_len).max() + gamma + 2 > output_ids.size(1):
                break
            if (output_ids.eq(self.config.eos_token_id)).any():
                # print("double buffer spec end")
                break

        torch.cuda.synchronize()
        end_time = time.time()
        elapsed_time = end_time - start_time
        try:
            self.last_timings = {k: float(v) for k, v in timings.items()}
        except Exception:
            self.last_timings = timings
        return output_ids, count, num, elapsed_time, spec_mask
