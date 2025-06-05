from typing import Optional
import time

import torch
from torch import nn
import torch.nn.functional as F
import json

from llama import LlamaForCausalLM, LlamaRotaryEmbedding, LlamaRMSNorm, LlamaMLP, apply_rotary_pos_emb
from specattn.triton_kernels.triton_tree_attn import attention as tree_attention
from transformers import AutoModelForCausalLM, AutoTokenizer, OPTForCausalLM

from dataclasses import dataclass
import random
from flash_attn import flash_attn_func, flash_attn_with_kvcache
from transformers import LlamaConfig
from transformers.utils import ModelOutput
from transformers.modeling_utils import PreTrainedModel


@dataclass
class CausalLMOutputWithPast(ModelOutput):
    llm_loss: Optional[torch.FloatTensor] = None
    loss: Optional[torch.FloatTensor] = None

class LlamaSpecAttn(LlamaForCausalLM):
    def __init__(self, config, target_model_path, draft_model_path, mapping_path, top_p=0.9):
        super().__init__(config)
        model = LlamaForCausalLM.from_pretrained(target_model_path, torch_dtype=torch.float16, device_map="auto")
        # self.draft_model = LlamaForCausalLM.from_pretrained(
        #     draft_model_path,
        #     torch_dtype=self.dtype,
        #     device_map="auto",
        # )
        self.draft_model = AutoModelForCausalLM.from_pretrained(
            draft_model_path,
            torch_dtype=self.dtype,
            device_map="auto",
        )
        self.model = model.model
        self.lm_head = model.lm_head
        self.top_p = top_p
        self.mapping_path = mapping_path
        for param in self.model.parameters():
            param.requires_grad = False

        for param in self.lm_head.parameters():
            param.requires_grad = False

        for param in self.draft_model.model.parameters():
            param.requires_grad = True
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

    def spec_attn_generate(self, input_ids, prompt_length, gamma=4, max_gen_len=64, eos_id=151645, temperature=0.0, top_p=0.9):  
        assert input_ids != None, "please give the input"
        bsz = input_ids.size(0)
        output_ids = input_ids.new_zeros((bsz, max_gen_len + gamma))
        spec_mask = input_ids.new_zeros((bsz, max_gen_len + gamma))
        
        self.set_max_gen_len(max_gen_len + 128)
        ## setting max_gen_len in draft model
        # for layer in self.draft_model.model.layers:
        #     layer.self_attn.max_len = max_gen_len + 128
        
        cache_lens = input_ids.new_zeros((bsz)).int()
        hidden_states = self.model.forward(input_ids, exec_type="prefill")["last_hidden_state"]
        input_len = prompt_length
        logits = self.lm_head(hidden_states[range(bsz), input_len-1, :])
        output_ids[:, 0] = logits.argmax(dim=-1)
        cache_lens += input_len
        draft_cache_lens = cache_lens.clone()
        spec_buffer = output_ids.new_zeros((bsz, gamma + 1))
        spec_buffer[:, 0] = output_ids[:, 0]
        spec_logits = output_ids.new_zeros((bsz, gamma + 1, self.vocab_size), dtype=torch.float32)
        spec_logits[:, 0] = logits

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
            # speculative decoding
            first_zero_idx = (output_ids == 0).nonzero(as_tuple=False)[0, 1]  
            temp_input_ids = torch.cat([input_ids, output_ids[:, :first_zero_idx]], dim=1)   
            
            for spec_steps in range(0, gamma):
                # we should use draft_cache_lens for indexing hidden_states and output_ids, even position_ids.
                # spec_steps is only used for checking different conditions.
                # to avoid any confusion.

                # cache lens is exactly the length of kv cache, so, it will also be the first one of position_ids.
                if double_flag:
                    curr_inputs = torch.cat([temp_input_ids, spec_buffer[:, 1:spec_steps+1]], dim=1)
                else:
                    curr_inputs = torch.cat([temp_input_ids, spec_buffer[:, 1:spec_steps+1]], dim=1)

                draft_outputs = self.draft_model(input_ids=curr_inputs, output_attentions=True)
                draft_attentions = draft_outputs.attentions
                draft_logits = draft_outputs.logits
                if double_flag and (spec_steps == 0):
                    # double batch id, if double accept, then gather the -1 token, else, gather the -2 token.
                    draft_cache_lens += 1 + double_input
                    current_logp = F.log_softmax(draft_logits[:, -2:, :], dim=-1)
                    spec_buffer[:, spec_steps + 1] = current_logp.argmax(dim=-1)[range(bsz), double_input]
                    spec_logits[:, spec_steps + 1, :] = current_logp[range(bsz), double_input, :]
                else:
                    draft_cache_lens += 1
                    current_logp = F.log_softmax(draft_logits[:, -1, :], dim=-1)
                    spec_buffer[:, spec_steps + 1] = current_logp.argmax(dim=-1).view(-1,)
                    spec_logits[:, spec_steps + 1, :] = current_logp
            
            draft_attentions = [draft_attentions[i][:, :, -gamma:, :] for i in range(len(draft_attentions))]
            temp_hidden_states, temp_num_kv_done, temp_max_num_kv = self.model.forward(spec_buffer, cache_lens=cache_lens.clone(), exec_type="specattn_decoding", draft_attn=draft_attentions, top_p=top_p, return_kv_reduction=True)
            hidden_states = temp_hidden_states.last_hidden_state
            num_kv_done += temp_num_kv_done
            max_num_kv += temp_max_num_kv
            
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
        return output_ids, count, num, elapsed_time, spec_mask, (1-num_kv_done/max_num_kv).item()

    def spec_generate(self, input_ids, prompt_length, gamma=4, max_gen_len=64, eos_id=151645, temperature=0.0):  
        assert input_ids != None, "please give the input"
        bsz = input_ids.size(0)
        output_ids = input_ids.new_zeros((bsz, max_gen_len + gamma))
        spec_mask = input_ids.new_zeros((bsz, max_gen_len + gamma))
        
        self.set_max_gen_len(max_gen_len + 128)
        
        cache_lens = input_ids.new_zeros((bsz)).int()
        hidden_states = self.model.forward(input_ids, exec_type="prefill")["last_hidden_state"]
        input_len = prompt_length
        logits = self.lm_head(hidden_states[range(bsz), input_len-1, :])
        output_ids[:, 0] = logits.argmax(dim=-1)
        cache_lens += input_len
        draft_cache_lens = cache_lens.clone()
        spec_buffer = output_ids.new_zeros((bsz, gamma + 1))
        spec_buffer[:, 0] = output_ids[:, 0]
        spec_logits = output_ids.new_zeros((bsz, gamma + 1, self.vocab_size), dtype=torch.float32)
        spec_logits[:, 0] = logits

        # spec tokens
        double_flag = False
        next_spec_start_token = output_ids.new_zeros((bsz, 2))
        count = 0
        num = 0
        next_spec_start_token[:, 0] = output_ids[:, 0]

        torch.cuda.synchronize()
        start_time = time.time()
        # record_time = time.time()
        # autoregressive decoding
        for out_index in range(1, max_gen_len):
            # speculative decoding
            first_zero_idx = (output_ids == 0).nonzero(as_tuple=False)[0, 1]  
            temp_input_ids = torch.cat([input_ids, output_ids[:, :first_zero_idx]], dim=1)   
            
            for spec_steps in range(0, gamma):
                # we should use draft_cache_lens for indexing hidden_states and output_ids, even position_ids.
                # spec_steps is only used for checking different conditions.
                # to avoid any confusion.

                # cache lens is exactly the length of kv cache, so, it will also be the first one of position_ids.
                if double_flag:
                    curr_inputs = torch.cat([temp_input_ids, spec_buffer[:, 1:spec_steps+1]], dim=1)
                else:
                    curr_inputs = torch.cat([temp_input_ids, spec_buffer[:, 1:spec_steps+1]], dim=1)

                draft_outputs = self.draft_model(input_ids=curr_inputs)
                draft_logits = draft_outputs.logits
                if double_flag and (spec_steps == 0):
                    # double batch id, if double accept, then gather the -1 token, else, gather the -2 token.
                    draft_cache_lens += 1 + double_input
                    current_logp = F.log_softmax(draft_logits[:, -2:, :], dim=-1)
                    spec_buffer[:, spec_steps + 1] = current_logp.argmax(dim=-1)[range(bsz), double_input]
                    spec_logits[:, spec_steps + 1, :] = current_logp[range(bsz), double_input, :]
                else:
                    draft_cache_lens += 1
                    current_logp = F.log_softmax(draft_logits[:, -1, :], dim=-1)
                    spec_buffer[:, spec_steps + 1] = current_logp.argmax(dim=-1).view(-1,)
                    spec_logits[:, spec_steps + 1, :] = current_logp
            
            temp_hidden_states = self.model.forward(spec_buffer, cache_lens=cache_lens.clone(), exec_type="decoding")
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
        return output_ids, count, num, elapsed_time, spec_mask