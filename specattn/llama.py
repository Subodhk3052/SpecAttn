import math
from typing import List, Optional, Tuple, Union
from flashinfer import BlockSparseAttentionWrapper
import time

import torch
import torch.nn.functional as F
import torch.utils.checkpoint
from torch import nn

from transformers.activations import ACT2FN
from transformers.cache_utils import Cache, DynamicCache, StaticCache
from transformers.generation import GenerationMixin
from transformers.modeling_attn_mask_utils import AttentionMaskConverter
from transformers.modeling_flash_attention_utils import _flash_attention_forward
from transformers.modeling_outputs import (
    BaseModelOutputWithPast,
    CausalLMOutputWithPast,
    QuestionAnsweringModelOutput,
    SequenceClassifierOutputWithPast,
    TokenClassifierOutput,
)
from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS
from transformers.modeling_utils import PreTrainedModel
from transformers.pytorch_utils import ALL_LAYERNORM_LAYERS
from transformers.utils import (
    add_code_sample_docstrings,
    add_start_docstrings,
    add_start_docstrings_to_model_forward,
    is_flash_attn_2_available,
    is_flash_attn_greater_or_equal_2_10,
    is_torchdynamo_compiling,
    logging,
    replace_return_docstrings,
)
from transformers import LlamaConfig
from transformers.models.llama.modeling_llama import (
    LlamaRMSNorm,
    LlamaRotaryEmbedding,
    LlamaMLP,
    rotate_half,
    apply_rotary_pos_emb,
    repeat_kv,
)

from flash_attn import flash_attn_func, flash_attn_with_kvcache
from triton_kernels.sorting_free_nucleus import top_p_triton_optimized

if is_flash_attn_2_available():
    from transformers.modeling_flash_attention_utils import _flash_attention_forward


logger = logging.get_logger(__name__)

_CHECKPOINT_FOR_DOC = "meta-llama/Llama-2-7b-hf"
_CONFIG_FOR_DOC = "LlamaConfig"

class LlamaAttention(nn.Module):
    """Multi-headed attention from 'Attention Is All You Need' paper"""

    def __init__(self, config: LlamaConfig, layer_idx: Optional[int] = None):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        if layer_idx is None:
            logger.warning_once(
                f"Instantiating {self.__class__.__name__} without passing a `layer_idx` is not recommended and will "
                "lead to errors during the forward call if caching is used. Please make sure to provide a `layer_idx` "
                "when creating this class."
            )

        self.attention_dropout = config.attention_dropout
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = getattr(config, "head_dim", self.hidden_size // self.num_heads)
        self.num_key_value_heads = config.num_key_value_heads
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads
        self.max_position_embeddings = config.max_position_embeddings
        self.rope_theta = config.rope_theta
        self.is_causal = True

        self.q_proj = nn.Linear(self.hidden_size, self.num_heads * self.head_dim, bias=config.attention_bias)
        self.k_proj = nn.Linear(self.hidden_size, self.num_key_value_heads * self.head_dim, bias=config.attention_bias)
        self.v_proj = nn.Linear(self.hidden_size, self.num_key_value_heads * self.head_dim, bias=config.attention_bias)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.hidden_size, bias=config.attention_bias)

        # Modification here to support tree decoding
        self.rotary_emb = LlamaRotaryEmbedding(config=self.config)
        self.K_Cache = None
        self.V_Cache = None
        self.answer_K_Cache = None
        self.answer_V_Cache = None
        self.max_len = 512
        self.log_ratio = math.log(0.7)
        self.prefix_lens = None
        self.layer_idx = layer_idx
        self.last_layer = (config.num_hidden_layers == self.layer_idx + 1)
        self.softmax_scale = 1 / (128 ** 0.5)
        self.range_indices = None
        self.bsr_planner: Optional[BlockSparseAttentionWrapper] = None
        self.workspace_size = 128 * 1024 * 1024

    def forward(
        self,
        hidden_states,
        position_embeddings,
        cache_lens=None,
        flex_attn=None,
        tree_mask=None,
        exec_type="training",
        induction_head=False,
        kv_mask=None,
        bsr_planner=None,
    ):
        
        kv_cache = None
        # if exec_type == "specattn_decoding":
        #     import ipdb; ipdb.set_trace()
        if exec_type == "prefill":
            y = self.prefill(hidden_states, position_embeddings)
        elif exec_type == "decoding":
            y = self.decoding(hidden_states, position_embeddings, cache_lens)
        elif exec_type == "training":
            y = self.training(hidden_states, position_embeddings)
        elif exec_type == "glide_training":
            y, kv_cache = self.glide_training(hidden_states, position_embeddings, induction_head)
        elif exec_type == "tree_decoding":
            y = self.tree_decoding(hidden_states, position_embeddings, cache_lens, tree_mask)
        elif exec_type == "prefill_torch":
            y = self.prefill_torch(hidden_states, position_embeddings)
        elif exec_type == "decoding_torch":
            y = self.decoding_torch(hidden_states, position_embeddings, cache_lens)
        elif exec_type == "magicdec_prefill":
            y = self.magicdec_prefill(hidden_states, position_embeddings)
        elif exec_type == "magicdec_decoding":
            y = self.fix_stream_spec(hidden_states, position_embeddings, cache_lens)
        elif exec_type == "specattn_decoding":
            y = self.specattn_decoding(hidden_states, position_embeddings, cache_lens, kv_mask=kv_mask, bsr_planner=bsr_planner)
        else:
            raise ValueError(f"Unknown inference_type: {exec_type}")
        return y, kv_cache
     
    def prefill_torch(
            self,
            hidden_states,
            position_embeddings,
            ):
    
        bsz, q_len, _ = hidden_states.size()

        query_states = self.q_proj(hidden_states)
        key_states = self.k_proj(hidden_states)
        value_states = self.v_proj(hidden_states)

        query_states = query_states.view(bsz, q_len, self.num_heads, self.head_dim)
        key_states = key_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim)
        value_states = value_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim)

        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin, unsqueeze_dim=2)

        attn_output = flash_attn_func(query_states, key_states, value_states, causal=True)
        self.K_Cache = query_states.new_zeros((bsz, self.num_key_value_heads, q_len + self.max_len, self.head_dim))
        self.V_Cache = query_states.new_zeros((bsz, self.num_key_value_heads, q_len + self.max_len, self.head_dim))
        self.K_Cache[:, :, :q_len, :] = key_states.transpose(1, 2)
        self.V_Cache[:, :, :q_len, :] = value_states.transpose(1, 2)
        self.range_indices = torch.arange(1024, device=self.K_Cache.device)
        attn_output = self.o_proj(attn_output.view(bsz, q_len, -1))

        return attn_output

    def decoding_torch(
            self,
            hidden_states,
            position_embeddings,
            cache_lens,
            ):

        bsz, q_len, _ = hidden_states.size()

        query_states = self.q_proj(hidden_states)
        key_states = self.k_proj(hidden_states)
        value_states = self.v_proj(hidden_states)

        query_states = query_states.view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
        key_states = key_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        value_states = value_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)

        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin, unsqueeze_dim=1)

        self.K_Cache[:, :, cache_lens : cache_lens + q_len, :] = key_states
        self.V_Cache[:, :, cache_lens : cache_lens + q_len, :] = value_states
        K_total = torch.cat((self.K_Cache[:, :, :cache_lens, :], key_states), dim=2)
        V_total = torch.cat((self.V_Cache[:, :, :cache_lens, :], value_states), dim=2)
        K_total = K_total.repeat_interleave(self.num_key_value_groups, dim=1).transpose(3, 2)
        V_total = V_total.repeat_interleave(self.num_key_value_groups, dim=1)
        mask = torch.triu(torch.ones(q_len, q_len, device=query_states.device), diagonal=1).bool()
        total_mask = torch.cat((torch.zeros((q_len, cache_lens), device=query_states.device, dtype=bool), mask), dim=1)
        scores = torch.matmul(query_states, K_total) * self.softmax_scale
        scores = scores.masked_fill(total_mask, float('-inf'))
        attn_weights = F.softmax(scores.float(), dim=-1)
        attn_output = torch.matmul(attn_weights.to(V_total.dtype), V_total)
        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.view(bsz, q_len, self.hidden_size)
        attn_output = self.o_proj(attn_output)

        return attn_output

    def prefill(
            self,
            hidden_states,
            position_embeddings,
            ):
    
        bsz, q_len, _ = hidden_states.size()

        query_states = self.q_proj(hidden_states)
        key_states = self.k_proj(hidden_states)
        value_states = self.v_proj(hidden_states)

        query_states = query_states.view(bsz, q_len, self.num_heads, self.head_dim)
        key_states = key_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim)
        value_states = value_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim)

        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin, unsqueeze_dim=2)

        attn_output = flash_attn_func(query_states, key_states, value_states, causal=True)
        self.K_Cache = query_states.new_zeros((bsz, q_len + self.max_len, self.num_key_value_heads, self.head_dim))
        self.V_Cache = query_states.new_zeros((bsz, q_len + self.max_len, self.num_key_value_heads, self.head_dim))
        self.K_Cache[:, :q_len] = key_states
        self.V_Cache[:, :q_len] = value_states
        self.range_indices = torch.arange(1024, device=self.K_Cache.device)
        attn_output = self.o_proj(attn_output.view(bsz, q_len, -1))

        return attn_output

    def magicdec_prefill(
            self,
            hidden_states,
            position_embeddings,
            ):
    
        bsz, q_len, _ = hidden_states.size()

        query_states = self.q_proj(hidden_states)
        key_states = self.k_proj(hidden_states)
        value_states = self.v_proj(hidden_states)

        query_states = query_states.view(bsz, q_len, self.num_heads, self.head_dim)
        key_states = key_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim)
        value_states = value_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim)

        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin, unsqueeze_dim=2)

        attn_output = flash_attn_func(query_states, key_states, value_states, causal=True)
        self.K_Cache = query_states.new_zeros((bsz, q_len + self.max_len, self.num_key_value_heads, self.head_dim))
        self.V_Cache = query_states.new_zeros((bsz, q_len + self.max_len, self.num_key_value_heads, self.head_dim))
        self.K_Cache[:, :q_len] = key_states
        self.V_Cache[:, :q_len] = value_states
        self.range_indices = torch.arange(1024, device=self.K_Cache.device)
        attn_output = self.o_proj(attn_output.view(bsz, q_len, -1))

        self.buffer_size = 1024
        buffer_size = self.buffer_size
        self.stream_k_cache = query_states.new_zeros(bsz, buffer_size + 32 + self.max_len, self.num_key_value_heads, self.head_dim)
        self.stream_v_cache = query_states.new_zeros(bsz, buffer_size + 32 + self.max_len, self.num_key_value_heads, self.head_dim)
        self.stream_k_cache[:, 0: 32] = self.K_Cache[:, 0: 32]
        self.stream_v_cache[:, 0: 32] = self.V_Cache[:, 0: 32]
        self.stream_k_cache[:, 32: buffer_size + 32] = self.K_Cache[:, max(q_len-buffer_size, 0): q_len]
        self.stream_v_cache[:, 32: buffer_size + 32] = self.V_Cache[:, max(q_len-buffer_size, 0): q_len]

        return attn_output

    def glide_training(
            self,
            hidden_states,
            position_embeddings,
            induction_head=False
            ):
    
        bsz, q_len, _ = hidden_states.size()

        query_states = self.q_proj(hidden_states)
        key_states = self.k_proj(hidden_states)
        value_states = self.v_proj(hidden_states)

        query_states = query_states.view(bsz, q_len, self.num_heads, self.head_dim)
        key_states = key_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim)
        value_states = value_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim)

        if induction_head:
            k = key_states.clone()
            v = value_states.clone()
        
        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin, unsqueeze_dim=2)

        attn_output = flash_attn_func(query_states, key_states, value_states, causal=True)
        attn_output = attn_output.view(bsz, q_len, self.hidden_size)

        attn_output = self.o_proj(attn_output)

        if self.last_layer:
            if induction_head:
                kv_cache = (k, v)
            else:
                kv_cache = (key_states, value_states)
        else:
            kv_cache = None
        return attn_output, kv_cache

    def decoding(
            self,
            hidden_states,
            position_embeddings,
            cache_lens,
            ):

        bsz, q_len, _ = hidden_states.size()

        query_states = self.q_proj(hidden_states)
        key_states = self.k_proj(hidden_states)
        value_states = self.v_proj(hidden_states)

        query_states = query_states.view(bsz, q_len, self.num_heads, self.head_dim)
        key_states = key_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim)
        value_states = value_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim)

        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin, unsqueeze_dim=2)
        
        # #################################
        # torch.manual_seed(42)
        # B, L_q, L_k, H, D = 1, 5, 712, 32, 128  # batch, query len, kv len, heads, head dim
        # device = "cuda" if torch.cuda.is_available() else "cpu"
        # query_states = torch.randn(B, L_q, H, D, dtype=torch.float16, device=device)
        # key_states = torch.randn(B, L_q, H, D, dtype=torch.float16, device=device)
        # value_states = torch.randn(B, L_q, H, D, dtype=torch.float16, device=device)
        # K_Cache = torch.randn(B, L_k, H, D, dtype=torch.float16, device=device)
        # V_Cache = torch.randn(B, L_k, H, D, dtype=torch.float16, device=device)
        # cache_seqlens = torch.tensor([L_k - L_q], device=device, dtype=torch.int32)  # simulate cache already filled up to L_k - L_q
        # attn_output = flash_attn_with_kvcache(query_states, K_Cache, V_Cache, key_states, value_states,
        #                                      causal=True, cache_seqlens=cache_seqlens)

        # #################################

        # Save K_Cache and V_Cache to pickle file
        # import pickle
        # k_cache_cpu = self.K_Cache.cpu().numpy()
        # v_cache_cpu = self.V_Cache.cpu().numpy()
        # key_states_cpu = key_states.cpu().numpy()
        # value_states_cpu = value_states.cpu().numpy()
        # with open('kv_cache_flashattn.pkl', 'wb') as f:
        #     pickle.dump({'K_Cache': k_cache_cpu, 'V_Cache': v_cache_cpu, 'key_states': key_states_cpu, 'value_states': value_states_cpu}, f)
        attn_output = flash_attn_with_kvcache(query_states, self.K_Cache, self.V_Cache, key_states, value_states,
                                             causal=True, cache_seqlens=cache_lens)
        # Log input shapes and values to file
        # with open('flash_attn_inputs.txt', 'w') as f:
        #     f.write('\n--- Flash Attention Input Shapes and Values ---\n')
        #     f.write(f'query_states: shape={query_states.shape} dtype={query_states.dtype}\n')
        #     f.write(f'query_states values:\n{query_states}\n\n')
            
        #     f.write(f'K_Cache: shape={self.K_Cache.shape} dtype={self.K_Cache.dtype}\n')
        #     f.write(f'K_Cache values:\n{self.K_Cache}\n\n')
            
        #     f.write(f'V_Cache: shape={self.V_Cache.shape} dtype={self.V_Cache.dtype}\n') 
        #     f.write(f'V_Cache values:\n{self.V_Cache}\n\n')
            
        #     f.write(f'key_states: shape={key_states.shape} dtype={key_states.dtype}\n')
        #     f.write(f'key_states values:\n{key_states}\n\n')
            
        #     f.write(f'value_states: shape={value_states.shape} dtype={value_states.dtype}\n')
        #     f.write(f'value_states values:\n{value_states}\n\n')
            
        #     f.write(f'cache_lens: shape={cache_lens.shape} dtype={cache_lens.dtype}\n')
        #     f.write(f'cache_lens values:\n{cache_lens}\n\n')
            
        #     f.write('causal: True\n')
        #     f.write('---\n')

        #     f.write('\n--- Additional Variable Values ---\n')
        #     f.write(f'hidden_states: shape={hidden_states.shape} dtype={hidden_states.dtype}\n')
        #     f.write(f'hidden_states values:\n{hidden_states}\n\n')
            
        #     q_proj_out = self.q_proj(hidden_states)
        #     f.write(f'q_proj output: shape={q_proj_out.shape} dtype={q_proj_out.dtype}\n')
        #     f.write(f'q_proj output values:\n{q_proj_out}\n\n')
            
        #     k_proj_out = self.k_proj(hidden_states)
        #     f.write(f'k_proj output: shape={k_proj_out.shape} dtype={k_proj_out.dtype}\n')
        #     f.write(f'k_proj output values:\n{k_proj_out}\n\n')
            
        #     v_proj_out = self.v_proj(hidden_states)
        #     f.write(f'v_proj output: shape={v_proj_out.shape} dtype={v_proj_out.dtype}\n')
        #     f.write(f'v_proj output values:\n{v_proj_out}\n\n')
            
        #     f.write(f'cos: shape={cos.shape} dtype={cos.dtype}\n')
        #     f.write(f'cos values:\n{cos}\n\n')
            
        #     f.write(f'sin: shape={sin.shape} dtype={sin.dtype}\n')
        #     f.write(f'sin values:\n{sin}\n\n')
            
        #     f.write(f'Attn output : {attn_output}')
        #     f.write('---\n')
            

        attn_output = attn_output.view(bsz, q_len, self.hidden_size)
        attn_output = self.o_proj(attn_output)

        return attn_output


    def specattn_decoding(
            self,
            hidden_states,
            position_embeddings,
            cache_lens,
            kv_mask,
            bsr_planner
            ):

        if kv_mask is not None and bsr_planner is not None:
            print("Warning : kv_mask and bsr_planner are both not None, using bsr_planner")
        bsz, q_len, _ = hidden_states.size()

        query_states = self.q_proj(hidden_states)
        key_states = self.k_proj(hidden_states)
        value_states = self.v_proj(hidden_states)

        query_states = query_states.view(bsz, q_len, self.num_heads, self.head_dim)
        key_states = key_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim)
        value_states = value_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim)

        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin, unsqueeze_dim=2)
        if bsr_planner is not None:
            start_time = time.time()
            attn_output = self.flashinfer_attention_from_planner_impl(query_states, self.K_Cache, self.V_Cache, key_states, value_states, cache_seqlens=cache_lens,bsr=bsr_planner)
            end_time = time.time()
            print(f"Time taken by bsr planner: {end_time - start_time} seconds")
        else:
            # Save K_Cache and V_Cache to pickle file
            # import pickle
            # k_cache_cpu = self.K_Cache.cpu().numpy()
            # v_cache_cpu = self.V_Cache.cpu().numpy()
            # key_states_cpu = key_states.cpu().numpy()
            # value_states_cpu = value_states.cpu().numpy()
            # with open('kv_cache_flashinfer.pkl', 'wb') as f:
            #     pickle.dump({'K_Cache': k_cache_cpu, 'V_Cache': v_cache_cpu, 'key_states': key_states_cpu, 'value_states': value_states_cpu}, f)

            attn_output = self.flashinfer_attention_impl(query_states, self.K_Cache, self.V_Cache, key_states, value_states, 
                                             causal=True, cache_seqlens=cache_lens, attention_mask=kv_mask)
            # #################################
        # torch.manual_seed(42)
        # B, L_q, L_k, H, D = 1, 5, 712, 32, 128  # batch, query len, kv len, heads, head dim
        # device = "cuda" if torch.cuda.is_available() else "cpu"
        # query_states = torch.randn(B, L_q, H, D, dtype=torch.float16, device=device)
        # key_states = torch.randn(B, L_q, H, D, dtype=torch.float16, device=device)
        # value_states = torch.randn(B, L_q, H, D, dtype=torch.float16, device=device)
        # K_Cache = torch.randn(B, L_k, H, D, dtype=torch.float16, device=device)
        # V_Cache = torch.randn(B, L_k, H, D, dtype=torch.float16, device=device)
        # cache_seqlens = torch.tensor([L_k - L_q], device=device, dtype=torch.int32)  # simulate cache already filled up to L_k - L_q
        # attn_output = self.flashinfer_attention_impl(query_states, K_Cache, V_Cache, key_states, value_states, 
        #                                     causal=True, cache_seqlens=cache_seqlens, attention_mask=kv_mask) 
        # #################################
        
        # with open('flashinfer_inputs.txt', 'w') as f:
        #     f.write(f'hidden_states: shape={hidden_states.shape} dtype={hidden_states.dtype}\n')
        #     f.write(f'hidden_states values:\n{hidden_states}\n\n')
            
        #     q_proj_out = self.q_proj(hidden_states)
        #     f.write(f'q_proj output: shape={q_proj_out.shape} dtype={q_proj_out.dtype}\n')
        #     f.write(f'q_proj output values:\n{q_proj_out}\n\n')
            
        #     k_proj_out = self.k_proj(hidden_states)
        #     f.write(f'k_proj output: shape={k_proj_out.shape} dtype={k_proj_out.dtype}\n')
        #     f.write(f'k_proj output values:\n{k_proj_out}\n\n')
            
        #     v_proj_out = self.v_proj(hidden_states)
        #     f.write(f'v_proj output: shape={v_proj_out.shape} dtype={v_proj_out.dtype}\n')
        #     f.write(f'v_proj output values:\n{v_proj_out}\n\n')

        #     f.write(f'query_states: shape={query_states.shape} dtype={query_states.dtype}\n')
        #     f.write(f'query_states values:\n{query_states}\n\n')
            
        #     f.write(f'K_Cache: shape={self.K_Cache.shape} dtype={self.K_Cache.dtype}\n')
        #     f.write(f'K_Cache values:\n{self.K_Cache}\n\n')
            
        #     f.write(f'V_Cache: shape={self.V_Cache.shape} dtype={self.V_Cache.dtype}\n')
        #     f.write(f'V_Cache values:\n{self.V_Cache}\n\n')
            
        #     f.write(f'key_states: shape={key_states.shape} dtype={key_states.dtype}\n')
        #     f.write(f'key_states values:\n{key_states}\n\n')
            
        #     f.write(f'value_states: shape={value_states.shape} dtype={value_states.dtype}\n')
        #     f.write(f'value_states values:\n{value_states}\n\n')
            
        #     f.write(f'cos: shape={cos.shape} dtype={cos.dtype}\n')
        #     f.write(f'cos values:\n{cos}\n\n')
            
        #     f.write(f'sin: shape={sin.shape} dtype={sin.dtype}\n')
        #     f.write(f'sin values:\n{sin}\n\n')
            
        #     f.write(f'cache_lens: shape={cache_lens.shape} dtype={cache_lens.dtype}\n')
        #     f.write(f'cache_lens values:\n{cache_lens}\n\n')
            
        #     f.write(f'kv_mask: shape={kv_mask.shape if kv_mask is not None else None} dtype={kv_mask.dtype if kv_mask is not None else None}\n')
        #     f.write(f'kv_mask values:\n{kv_mask}\n\n')
            
        #     f.write(f'bsr_planner: {type(bsr_planner)}\n')
            
        #     f.write(f'attn_output : {attn_output}')
        #     f.write('---\n')

        attn_output = attn_output.view(bsz, q_len, self.hidden_size)
        attn_output = self.o_proj(attn_output)

        return attn_output

    def fix_stream_spec(
            self,
            hidden_states,
            position_embeddings,
            cache_lens,
            ):

        bsz, q_len, _ = hidden_states.size()

        query_states = self.q_proj(hidden_states)
        key_states = self.k_proj(hidden_states)
        value_states = self.v_proj(hidden_states)

        query_states = query_states.view(bsz, q_len, self.num_heads, self.head_dim)
        key_states = key_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim)
        value_states = value_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim)

        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin, unsqueeze_dim=2)
        attn_output = flash_attn_with_kvcache(query_states, self.stream_k_cache, self.stream_v_cache, key_states, value_states, 
                                             causal=True, cache_seqlens=cache_lens)
        attn_output = attn_output.view(bsz, q_len, self.hidden_size)
        attn_output = self.o_proj(attn_output)

        return attn_output

    def tree_decoding(
            self,
            hidden_states,
            position_embeddings,
            cache_lens,
            tree_mask=None,
            ):
        '''
        tree_mask: bsz fseq fseq (flatten_seqlen)
        '''
        bsz, q_len, _ = hidden_states.size()

        query_states = self.q_proj(hidden_states)
        key_states = self.k_proj(hidden_states)
        value_states = self.v_proj(hidden_states)

        query_states = query_states.view(bsz, q_len, self.num_heads, self.head_dim)
        key_states = key_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim)
        value_states = value_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim)
        
        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin, unsqueeze_dim=2)

        if tree_mask is None:
            assert q_len == 1, "You are in the first step of tree decoding, thus you should not input qlen > 2 without tree mask"
            attn_output = flash_attn_with_kvcache(query_states, self.K_Cache, self.V_Cache, key_states, value_states, cache_seqlens=cache_lens, causal=True)

        else:
            prefix_o, prefix_lse = flash_attn_with_kvcache(query_states, self.K_Cache, self.V_Cache, cache_seqlens=cache_lens, return_softmax_lse=True)
            current_out, weight = self.tree_part_fwd(query_states, key_states, value_states, tree_mask, cache_lens, prefix_lse, bsz, q_len)
            attn_output = prefix_o * weight + current_out * (1 - weight)

        attn_output = attn_output.view(bsz, q_len, self.hidden_size).to(hidden_states.dtype)
        attn_output = self.o_proj(attn_output)

        return attn_output

    # @torch.compile
    def tree_part_fwd(self, query_states, key_states, value_states, tree_mask, cache_lens, prefix_lse, bsz, q_len):
        range_indices = cache_lens.unsqueeze(-1) + self.range_indices[:tree_mask.size(-1)].unsqueeze(0)  # 计算范围
        bsz_indices = self.range_indices[:bsz].unsqueeze(-1)
        self.K_Cache[bsz_indices, range_indices] = key_states
        self.V_Cache[bsz_indices, range_indices] = value_states
        
        key_states = key_states.repeat_interleave(self.num_heads // self.num_key_value_heads, dim=2)
        value_states = value_states.repeat_interleave(self.num_heads // self.num_key_value_heads, dim=2)
        query_states = query_states.transpose(1, 2)
        key_states = key_states.permute(0, 2, 3, 1)
        value_states = value_states.transpose(1, 2)
        if self.last_layer:
            attn_score = torch.matmul(query_states * self.softmax_scale, key_states)
        else:
            attn_score = torch.matmul(query_states, key_states) * self.softmax_scale
        attn_score = attn_score.to(torch.float32)
        attn_score_tree_mask = tree_mask.unsqueeze(1).expand(-1, self.num_heads, -1, -1)
        attn_score = attn_score.masked_fill(attn_score_tree_mask == 0, -float('inf'))
        attn_weight = torch.softmax(attn_score, dim=-1).to(query_states.dtype)
        current_out = torch.matmul(attn_weight, value_states).permute(0, 2, 1, 3)
        current_lse = attn_score.logsumexp(dim=-1, keepdim=True).transpose(1, 2)
        if torch._dynamo.is_compiling():
            prefix_lse = prefix_lse.reshape(bsz, self.num_heads, q_len, -1).transpose(1, 2)
        else:
            prefix_lse = prefix_lse.view(bsz, self.num_heads, q_len, -1).transpose(1, 2)
        weight = torch.nn.functional.sigmoid(prefix_lse - current_lse).to(query_states.dtype)
        return current_out, weight

    def training(
            self,
            hidden_states,
            position_embeddings,
            ):
        bsz, q_len, _ = hidden_states.size()

        query_states = self.q_proj(hidden_states)
        key_states = self.k_proj(hidden_states)
        value_states = self.v_proj(hidden_states)

        query_states = query_states.view(bsz, q_len, self.num_heads, self.head_dim)
        key_states = key_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim)
        value_states = value_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim)

        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin, unsqueeze_dim=2)

        attn_output = flash_attn_func(query_states, key_states, value_states, causal=True).view(bsz, q_len, -1)
        
        attn_output = self.o_proj(attn_output)

        return attn_output


    def torch_attention_impl(self, query_states, K_Cache, V_Cache, key_states, value_states, 
                            causal=True, cache_seqlens=None, attention_mask=None):
        """
        A naive implementation of flash attention with KV cache, with custom mask support.
        
        Args:
            query_states: Tensor of shape [batch_size, seq_len, num_heads, head_dim]
            K_Cache: Cached keys from previous tokens [batch_size, cache_max_len, num_heads, head_dim]
            V_Cache: Cached values from previous tokens [batch_size, cache_max_len, num_heads, head_dim]
            key_states: New key states for current tokens [batch_size, seq_len, num_heads, head_dim]
            value_states: New value states for current tokens [batch_size, seq_len, num_heads, head_dim]
            causal: Whether to apply causal masking (default: True)
            cache_seqlens: Length of valid cache entries for each batch [batch_size]
            attention_mask: Optional custom attention mask [batch_size, seq_len, total_seq_len] or broadcastable shape
            
        Returns:
            attn_output: Tensor of shape [batch_size, seq_len, num_heads, head_dim]
        """
        batch_size, seq_len, num_heads, head_dim = query_states.shape
        
        # Update KV cache with new key and value states
        if cache_seqlens is not None:
            # For each batch, append new key/values to the cache at the appropriate position
            for b in range(batch_size):
                cache_len = cache_seqlens[b]
                K_Cache[b, cache_len:cache_len+seq_len] = key_states[b]
                V_Cache[b, cache_len:cache_len+seq_len] = value_states[b]
            
            # Use the combined keys and values for attention
            keys_for_attn = K_Cache[:, :cache_len+seq_len]
            values_for_attn = V_Cache[:, :cache_len+seq_len]
            total_seq_len = keys_for_attn.size(1)  # Total sequence length including cache
        else:
            # If no cache lengths provided, just concatenate the new states
            keys_for_attn = torch.cat([K_Cache, key_states], dim=1)
            values_for_attn = torch.cat([V_Cache, value_states], dim=1)
            total_seq_len = keys_for_attn.size(1)
        
        # Reshape for batch matrix multiplication
        q = query_states.view(batch_size, seq_len, num_heads, head_dim)
        k = keys_for_attn.view(batch_size, total_seq_len, num_heads, head_dim)
        v = values_for_attn.view(batch_size, total_seq_len, num_heads, head_dim)
        
        # Transpose for attention computation
        q = q.transpose(1, 2)  # [batch_size, num_heads, seq_len, head_dim]
        k = k.transpose(1, 2)  # [batch_size, num_heads, total_seq_len, head_dim]
        v = v.transpose(1, 2)  # [batch_size, num_heads, total_seq_len, head_dim]
        
        # Compute attention scores
        # Scale query by sqrt(head_dim)
        q = q / (head_dim ** 0.5)
        
        # Compute attention scores with batch matrix multiplication
        # [batch_size, num_heads, seq_len, total_seq_len]
        attention_scores = torch.matmul(q, k.transpose(-1, -2))
        
        # Apply custom attention mask if provided
        if attention_mask is not None:
            # Make sure attention_mask has the right shape for broadcasting
            # If mask is [batch_size, seq_len, total_seq_len], reshape to [batch_size, 1, seq_len, total_seq_len]
            if attention_mask.dim() == 2:
                # need this for creating attention of the last token 
                attn_shape = attention_mask.shape
                new_attention_mask = attention_mask.new_zeros((attn_shape[0]+1, attn_shape[1] + 1))
                new_attention_mask[:-1, :-1] = attention_mask
                new_attention_mask[-1] = 1
                attention_mask = new_attention_mask
                attention_mask = attention_mask.unsqueeze(0).unsqueeze(0)
            else:
                raise ValueError("attention_mask must be of shape [seq_len, total_seq_len]")
            # Apply the mask - typically 0s are masked positions (converted to -inf)
            # and 1s are positions to attend to
            try:
                attention_scores = attention_scores.masked_fill(~attention_mask, float('-inf'))
            except Exception as e:
                raise ValueError("Error applying attention mask: " + str(e))
        
        # Apply causal mask if needed (after custom mask)
        if causal:
            # In causal attention, each token can only attend to itself and previous tokens
            causal_mask = torch.tril(attention_scores.new_ones(attention_scores.shape[-2], attention_scores.shape[-1]), 
                                     diagonal=attention_scores.shape[-1]-attention_scores.shape[-2]).bool().unsqueeze(0).unsqueeze(0)
            
            attention_scores = attention_scores.masked_fill(~causal_mask, float('-inf'))
        
        # Apply softmax to get attention weights
        attention_weights = F.softmax(attention_scores, dim=-1)
        
        # Apply attention weights to values
        # [batch_size, num_heads, seq_len, head_dim]
        attn_output = torch.matmul(attention_weights, v)
        
        # Transpose back to original shape
        # [batch_size, seq_len, num_heads, head_dim]
        attn_output = attn_output.transpose(1, 2).contiguous()
        
        return attn_output

    def flashinfer_attention_impl(self, query_states, K_Cache, V_Cache, key_states, value_states, 
                            causal=True, cache_seqlens=None, attention_mask=None,
                            workspace_size=128 * 1024 * 1024):
        """
        An implementation of flash attention with KV cache using FlashInfer's sparse attention.
        
        Args:
            query_states: Tensor of shape [batch_size, seq_len, num_heads, head_dim]
            K_Cache: Cached keys from previous tokens [batch_size, cache_max_len, num_heads, head_dim]
            V_Cache: Cached values from previous tokens [batch_size, cache_max_len, num_heads, head_dim]
            key_states: New key states for current tokens [batch_size, seq_len, num_heads, head_dim]
            value_states: New value states for current tokens [batch_size, seq_len, num_heads, head_dim]
            causal: Whether to apply causal masking (default: True)
            cache_seqlens: Length of valid cache entries for each batch [batch_size]
            attention_mask: Optional custom attention mask [seq_len, total_seq_len] or broadcastable shape
            workspace_size: Size of workspace buffer for FlashInfer (default: 128MB)
            
        Returns:
            attn_output: Tensor of shape [batch_size, seq_len, num_heads, head_dim]
        """
        # Enforce float16 inputs for FlashInfer
        assert query_states.dtype == torch.float16, f"query_states must be float16, got {query_states.dtype}"
        assert K_Cache.dtype == torch.float16 and V_Cache.dtype == torch.float16, "KV caches must be float16"
        
        B, L_q, H, D = query_states.shape
        device = query_states.device
        
        # Initialize cache_seqlens if not provided
        if cache_seqlens is None:
            cache_seqlens = [K_Cache.size(1)] * B
        
        outputs = []
        
        for b in range(B):
            off = cache_seqlens[b]
            
            # Update KV cache in place
            K_Cache[b, off:off+L_q] = key_states[b]
            V_Cache[b, off:off+L_q] = value_states[b]
            # Build full KV sequence including both cache and new tokens
            # This matches the original implementation's logic for keys_for_attn and values_for_attn
            k_full = K_Cache[b, :off+L_q]  # [L_k, H, D]
            v_full = V_Cache[b, :off+L_q]  # [L_k, H, D]


            L_k = k_full.size(0)
            
            # Token-level mask (causal + optional attention)
            # idx_j = torch.arange(L_k, device=device).unsqueeze(0)  # [1, L_k]
            # pos_i = torch.arange(L_q, device=device).unsqueeze(1)  # [L_q, 1]
            
            # Apply causal masking
            # if causal:
            #     allow_causal = idx_j <= (off + pos_i)  # [L_q, L_k]
            # else:
            #     allow_causal = torch.ones((L_q, L_k), dtype=torch.bool, device=device)
            
            # # Apply custom attention mask if provided
            # if attention_mask is not None:
            #     # Handle different mask formats as in original implementation
            #     if attention_mask.dim() == 2:
            #         # Create attention for the last token
            #         custom_mask = attention_mask.to(torch.bool)
            #     else:
            #         # Reshape mask for proper broadcasting if needed
            #         custom_mask = attention_mask.squeeze(0).squeeze(0).to(torch.bool)
            #     breakpoint()
            #     allow = allow_causal & custom_mask
            # else:
            #     allow = allow_causal
            
            # CSR-style indices for block size 1×1
            # indptr = [0]
            # indices = []
            # for i in range(L_q):
            #     cols = torch.nonzero(allow[i], as_tuple=True)[0].tolist()
            #     indices.extend(cols)
            #     indptr.append(len(indices))
            
            # indptr_tensor = torch.tensor(indptr, dtype=torch.int32, device=device)
            # indices_tensor = torch.tensor(indices, dtype=torch.int32, device=device)
            torch_csr = attention_mask.to_sparse_csr()
            indptr_tensor = torch_csr.crow_indices().to(torch.int32)
            indices_tensor = torch_csr.col_indices().to(torch.int32)
            # Create workspace and BlockSparseAttentionWrapper
            workspace = torch.empty(workspace_size, dtype=torch.uint8, device=device)
            bsr = BlockSparseAttentionWrapper(workspace)
            
            # Plan and run sparse attention
            bsr.plan(
                indptr_tensor,
                indices_tensor,
                M=L_q,
                N=L_k,
                R=1,
                C=1,
                num_qo_heads=H,
                num_kv_heads=H,
                head_dim=D
            )
            # Run attention operation
            out_run = bsr.run(query_states[b], k_full.clone(), v_full.clone())  # [L_q, H, D]

            outputs.append(out_run)
        
        # Stack outputs along batch dimension
        return torch.stack(outputs, dim=0)

    def flashinfer_attention_from_planner_impl(self, query_states, K_Cache, V_Cache, key_states, value_states, cache_seqlens,
                            bsr : BlockSparseAttentionWrapper):
        """
        An implementation of flash attention with KV cache using FlashInfer's sparse attention.
        
        Args:
            query_states: Tensor of shape [batch_size, seq_len, num_heads, head_dim]
            K_Cache: Cached keys from previous tokens [batch_size, cache_max_len, num_heads, head_dim]
            V_Cache: Cached values from previous tokens [batch_size, cache_max_len, num_heads, head_dim]
            key_states: New key states for current tokens [batch_size, seq_len, num_heads, head_dim]
            value_states: New value states for current tokens [batch_size, seq_len, num_heads, head_dim]
            cache_seqlens: Length of valid cache entries for each batch [batch_size]
            bsr : block sparse planner
            
        Returns:
            attn_output: Tensor of shape [batch_size, seq_len, num_heads, head_dim]
        """
        # Enforce float16 inputs for FlashInfer
        assert query_states.dtype == torch.float16, f"query_states must be float16, got {query_states.dtype}"
        assert K_Cache.dtype == torch.float16 and V_Cache.dtype == torch.float16, "KV caches must be float16"
        
        B, L_q, H, D = query_states.shape
        device = query_states.device
        
        # Initialize cache_seqlens if not provided
        if cache_seqlens is None:
            cache_seqlens = [K_Cache.size(1)] * B
        
        outputs = []
        for b in range(B):
            off = cache_seqlens[b]
            
            # Update KV cache in place
            K_Cache[b, off:off+L_q] = key_states[b]
            V_Cache[b, off:off+L_q] = value_states[b]
            
            k_full = torch.cat([K_Cache[b, :off], key_states[b]], dim=0)  # [L_k, H, D]
            v_full = torch.cat([V_Cache[b, :off], value_states[b]], dim=0)  # [L_k, H, D]
            # Run attention operation
            out_run = bsr.run(query_states[b].clone(), k_full.clone(), v_full.clone())  # [L_q, H, D]

            outputs.append(out_run)
        
        # Stack outputs along batch dimension
        return torch.stack(outputs, dim=0)



LLAMA_ATTENTION_CLASSES = {
    "eager": LlamaAttention,
    "flash_attention_2": LlamaAttention,
    "sdpa": LlamaAttention,
}


class LlamaDecoderLayer(nn.Module):
    def __init__(self, config: LlamaConfig, layer_idx: int):
        super().__init__()
        self.hidden_size = config.hidden_size

        self.self_attn = LLAMA_ATTENTION_CLASSES[config._attn_implementation](config=config, layer_idx=layer_idx)

        self.mlp = LlamaMLP(config)
        self.input_layernorm = LlamaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = LlamaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.ws = torch.empty(1024*1024*128, dtype=torch.uint8, device=self.self_attn.q_proj.weight.device)
        
    def forward(
        self,
        hidden_states,
        position_embeddings,
        cache_lens=None,
        flex_attn=None,
        exec_type=None,
        tree_mask=None,
        induction_head=False,
        kv_mask=None,
        bsr_planner=None,
    ) -> Tuple[torch.FloatTensor, Optional[Tuple[torch.FloatTensor, torch.FloatTensor]]]:


        residual = hidden_states

        hidden_states = self.input_layernorm(hidden_states)

        # Self Attention
        hidden_states, kv_cache = self.self_attn(
            hidden_states=hidden_states,
            position_embeddings=position_embeddings,
            cache_lens=cache_lens,
            flex_attn=flex_attn,
            exec_type=exec_type,
            tree_mask=tree_mask,
            induction_head=induction_head,
            kv_mask=kv_mask,
            bsr_planner=bsr_planner,
        )
        hidden_states = residual + hidden_states

        # Fully Connected
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states

        outputs = (hidden_states, kv_cache)

        return outputs


class LlamaPreTrainedModel(PreTrainedModel):
    config_class = LlamaConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _no_split_modules = ["LlamaDecoderLayer"]
    _skip_keys_device_placement = ["past_key_values"]
    _supports_flash_attn_2 = True
    _supports_sdpa = True
    _supports_cache_class = True
    _supports_quantized_cache = True
    _supports_static_cache = True

    def _init_weights(self, module):
        std = self.config.initializer_range
        if isinstance(module, nn.Linear):
            module.weight.data.normal_(mean=0.0, std=std)
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.Embedding):
            module.weight.data.normal_(mean=0.0, std=std)
            if module.padding_idx is not None:
                module.weight.data[module.padding_idx].zero_()


class LlamaModel(LlamaPreTrainedModel):
    """
    Transformer decoder consisting of *config.num_hidden_layers* layers. Each layer is a [`LlamaDecoderLayer`]

    Args:
        config: LlamaConfig
    """

    def __init__(self, config: LlamaConfig, layer_mapping=None):
        super().__init__(config)
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size
        self.hidden_size = config.hidden_size
        self.layer_mapping = layer_mapping
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, self.padding_idx)
        self.layers = nn.ModuleList(
            [LlamaDecoderLayer(config, layer_idx) for layer_idx in range(config.num_hidden_layers)]
        )
        self.norm = LlamaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = LlamaRotaryEmbedding(config=config)
        self.gradient_checkpointing = False
        self.custom_masks = {}
        self.bsr_planner = {}
        # Initialize weights and apply final processing
        self.post_init()


    def get_input_embeddings(self):
        return self.embed_tokens

    def set_input_embeddings(self, value):
        self.embed_tokens = value

    def plan_from_mask(self, attention_mask: torch.BoolTensor):
        """
        Build and plan a BlockSparseAttentionWrapper once from a boolean mask of shape
          [num_q, total_seq_len], using the first cache_len for causal.
        """
        num_q, total_seq_len = attention_mask.shape
        H, D = self.config.num_attention_heads, self.config.head_dim
        # off = int(cache_lens[0])
        # # causal mask
        # idx_j = torch.arange(total_seq_len, device=attention_mask.device).unsqueeze(0)
        # pos_i = torch.arange(num_q, device=attention_mask.device).unsqueeze(1)
        # causal = idx_j <= (off + pos_i)
        # if attention_mask is not None:
        #     # Handle different mask formats as in original implementation
        #     if attention_mask.dim() == 2:
        #         # Create attention for the last token
        #         custom_mask = attention_mask
        #     else:
        #         # Reshape mask for proper broadcasting if needed
        #         custom_mask = attention_mask.squeeze(0).squeeze(0).to(torch.bool)
        #     allow = causal & custom_mask
        # else:
        #     allow = causal
        assert attention_mask.dim() == 2, "attention_mask must be a 2D tensor"
        # build CSR index arrays
        torch_csr = attention_mask.to_sparse_csr()
        indptr_t = torch_csr.crow_indices().to(torch.int32)
        indices_t = torch_csr.col_indices().to(torch.int32)
        if not hasattr(self, "ws"):
            self.ws = torch.empty(1024*1024*128, dtype=torch.uint8, device=attention_mask.device)
        bsr_planner = BlockSparseAttentionWrapper(self.ws)
        
        bsr_planner.plan(
            indptr_t, indices_t,
            M=num_q, N=total_seq_len,
            R=1, C=1,
            num_qo_heads=H, num_kv_heads=H,
            head_dim=D
        )
        return bsr_planner

    def get_custom_mask_triton(self, draft_attn, top_p=0.95):
        """
        Create a custom attention mask using nucleus sampling (top-p).
        
        Args:
            draft_attn: Attention probabilities (after softmax) in the shape [num_q, num_q + num_kv]
                        where num_q is the query sequence length and
                        num_q + num_kv is the total sequence length (including KV cache)
        
        Returns:
            attention_mask: Boolean mask of the same shape as draft_attn, where True indicates
                        positions to keep and False indicates positions to mask out
        """
        if len(draft_attn.shape) > 2:
            draft_attn = draft_attn.mean(dim=1).squeeze()
        attn_shape = draft_attn.shape
        output_mask = draft_attn.new_zeros((attn_shape[0]+1, attn_shape[1] + 1))
        output_mask[-1] = 1
        output_mask = top_p_triton_optimized(draft_attn, top_p, output_mask=output_mask)
        return output_mask

    def get_custom_mask(self, draft_attn, top_p=0.95, strategy="none"):
        """
        Create a custom attention mask using nucleus sampling (top-p).
        
        Args:
            draft_attn: Attention probabilities (after softmax) in the shape [num_q, num_q + num_kv]
                        where num_q is the query sequence length and
                        num_q + num_kv is the total sequence length (including KV cache)
        
        Returns:
            attention_mask: Boolean mask of the same shape as draft_attn, where True indicates
                        positions to keep and False indicates positions to mask out
        """
        # Average attention across heads if needed and ensure we have the right shape
        if len(draft_attn.shape) > 2:
            draft_attn = draft_attn.mean(dim=1).squeeze()
        
        # Initialize mask with all False (all masked out initially)
        attention_mask = torch.zeros_like(draft_attn, dtype=torch.bool)
        
        # Get number of queries and total sequence length
        num_q, total_seq_len = draft_attn.shape
        
        # Sort the probabilities in descending order for all queries at once
        sorted_probs, indices = torch.sort(draft_attn, dim=1, descending=True)
        
        # Compute cumulative probabilities for all queries
        cumulative_probs = torch.cumsum(sorted_probs, dim=1)
        
        # Create a mask where cumulative probability exceeds top_p
        # This gives us the tokens to keep in the nucleus for each query
        nucleus_mask = cumulative_probs <= top_p
        
        # Handle edge case: ensure at least one token is selected per query
        # If a row has all False, set the first position to True
        empty_rows = ~torch.any(nucleus_mask, dim=1)
        if torch.any(empty_rows):
            nucleus_mask[empty_rows, 0] = True
        
        # Create tensor of row indices
        batch_indices = torch.arange(num_q).unsqueeze(1).expand(-1, total_seq_len)
        
        # Use advanced indexing to set True values in the attention mask
        # For each position where nucleus_mask is True, get the corresponding index from indices
        for i in range(num_q):
            row_indices = indices[i][nucleus_mask[i]]
            attention_mask[i, row_indices] = True
        
        if strategy == "keep_prev":
            # Keep the previous tokens in the mask
            temp_lt1 = torch.tril(torch.ones_like(attention_mask), diagonal=attention_mask.shape[1]-attention_mask.shape[0])
            temp_lt2 = ~torch.tril(torch.ones_like(attention_mask), diagonal=max(attention_mask.shape[1]-attention_mask.shape[0] - 3, 0))    
            attention_mask = attention_mask | (temp_lt1 & temp_lt2)
        
        attn_shape = attention_mask.shape
        new_attention_mask = attention_mask.new_zeros((attn_shape[0]+1, attn_shape[1] + 1))
        new_attention_mask[:-1, :-1] = attention_mask
        new_attention_mask[-1] = 1
        custom_mask = new_attention_mask.to(torch.bool)
        return custom_mask
        
    def forward(
        self,
        input_ids,
        position_ids=None,
        position_embeddings=None,
        inputs_embeds=None,
        cache_lens=None,
        flex_attn=None,
        exec_type=None,
        tree_mask=None,
        induction_head=False,
        draft_attention_masks=None,
    ) -> Union[Tuple, BaseModelOutputWithPast]:
        if position_ids is None:
            if tree_mask is None:
                position_ids = torch.arange(0, input_ids.size(1))[None, :].to(input_ids.device)
            else:
                position_ids = tree_mask.sum(dim=-1) - 1
            if cache_lens is not None:
                position_ids = position_ids + cache_lens[:, None]
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        hidden_states = inputs_embeds
        # create position embeddings to be shared across the decoder layers
        if position_embeddings is None:
            position_embeddings = self.rotary_emb(hidden_states, position_ids)
        for layer_idx, decoder_layer in enumerate(self.layers):
            kv_mask = None
            if exec_type == "specattn_decoding":
                if self.layer_mapping[layer_idx] not in self.bsr_planner:
                    self.bsr_planner[self.layer_mapping[layer_idx]] = self.plan_from_mask(draft_attention_masks[self.layer_mapping[layer_idx]])
                kv_mask = None # no need for kv_mask when we have bsr planner generator
            if exec_type == "specattn_decoding" and layer_idx < 2:
                tmp_exec_type = "decoding"
            else:
                tmp_exec_type = exec_type
            layer_outputs = decoder_layer(
                hidden_states,
                position_embeddings,
                cache_lens,
                flex_attn,
                tmp_exec_type,
                tree_mask,
                induction_head,
                kv_mask=None if tmp_exec_type != "specattn_decoding" else kv_mask, ## RED FLAG : CHANGE THIS TO KV_MASK if not done already
                bsr_planner=None if tmp_exec_type != "specattn_decoding" else self.bsr_planner[self.layer_mapping[layer_idx]],
            )

            hidden_states = layer_outputs[0]

        hidden_states = self.norm(hidden_states)

        if exec_type == "glide_training":
            kv_cache = layer_outputs[1]
        else:
            kv_cache = None
        self.custom_masks.clear()
        self.bsr_planner.clear()
        
        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=kv_cache,
            hidden_states=None,
            attentions=None,
        )

class LlamaForCausalLM(LlamaPreTrainedModel, GenerationMixin):
    _tied_weights_keys = ["lm_head.weight"]

    def __init__(self, config):
        super().__init__(config)
        self.model = LlamaModel(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        # Initialize weights and apply final processing
        self.post_init()

    def get_input_embeddings(self):
        return self.model.embed_tokens

    def set_input_embeddings(self, value):
        self.model.embed_tokens = value

    def set_max_gen_len(self, max_gen_len):
        for layer in self.model.layers:
            layer.self_attn.max_len = max_gen_len
    
    def get_output_embeddings(self):
        return self.lm_head

    def set_output_embeddings(self, new_embeddings):
        self.lm_head = new_embeddings

    def set_decoder(self, decoder):
        self.model = decoder

    def get_decoder(self):
        return self.model

    def forward(
        self,
        input_ids,
        position_ids=None,
        position_embeddings=None,
        inputs_embeds=None,
        labels=None,
        cache_lens=None,
        exec_type="training",
        induction_head=False,
    ) -> Union[Tuple, CausalLMOutputWithPast]:

        outputs = self.model(
            input_ids=input_ids,
            position_ids=position_ids, 
            inputs_embeds=inputs_embeds,
            cache_lens=cache_lens,
            exec_type=exec_type,
            induction_head=induction_head,
        )

        hidden_states = outputs[0]
        last_kv = outputs[1]

        loss = None
        if labels is not None:
            from liger_kernel.transformers import LigerFusedLinearCrossEntropyLoss
            loss_fn = LigerFusedLinearCrossEntropyLoss()
            hidden_dim = hidden_states.size(-1)
            loss = loss_fn(self.lm_head.weight, hidden_states[:, 1:].reshape(-1, hidden_dim), labels[:, :-1].view(-1))
        else:
            logits = self.lm_head(hidden_states[:, -128:, :]).float()

        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=last_kv,
            hidden_states=None,
            attentions=None,
        )

if __name__ == "__main__":
    import torch
    from flashinfer import BlockSparseAttentionWrapper
    import numpy as np

    torch.manual_seed(42)
    B, L_q, L_k, H, D = 1, 5, 712, 32, 128  # batch, query len, kv len, heads, head dim
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Random inputs
    query_states = torch.randn(B, L_q, H, D, dtype=torch.float16, device=device)
    key_states = torch.ones(B, L_q, H, D, dtype=torch.float16, device=device)
    value_states = torch.ones(B, L_q, H, D, dtype=torch.float16, device=device)
    K_Cache = torch.ones(B, L_k, H, D, dtype=torch.float16, device=device)
    V_Cache = torch.ones(B, L_k, H, D, dtype=torch.float16, device=device)
    cache_seqlens = torch.tensor([L_k - L_q], device=device, dtype=torch.int32)  # simulate cache already filled up to L_k - L_q

    # Causal mask logic (as in plan_from_mask)
    num_q, total_seq_len = L_q, L_k
    idx_j = torch.arange(total_seq_len, device=device).unsqueeze(0)
    pos_i = torch.arange(num_q, device=device).unsqueeze(1)
    causal_mask = idx_j <= (cache_seqlens[0] + pos_i)
    # plan_from_mask logic
    torch_csr = causal_mask.to_sparse_csr()
    indptr_t = torch_csr.crow_indices().to(torch.int32)
    indices_t = torch_csr.col_indices().to(torch.int32)
    workspace = torch.empty(128*1024*1024, dtype=torch.uint8, device=device)
    bsr_planner = BlockSparseAttentionWrapper(workspace)
    bsr_planner.plan(
        indptr_t, indices_t,
        M=num_q, N=total_seq_len,
        R=1, C=1,
        num_qo_heads=H, num_kv_heads=H,
        head_dim=D
    )

    # Use both implementations
    attn_mod = LlamaAttention(LlamaConfig(hidden_size=H*D, num_attention_heads=H, num_key_value_heads=H, max_position_embeddings=1024, rope_theta=10000, attention_dropout=0.0, attention_bias=False, num_hidden_layers=1), 1)
    attn_mod = attn_mod.to(device).half()
    # Set caches
    attn_mod.K_Cache = K_Cache.clone()
    attn_mod.V_Cache = V_Cache.clone()

    # flashinfer_attention_from_planner_impl
    out_planner = attn_mod.flashinfer_attention_from_planner_impl(
        query_states, K_Cache.clone(), V_Cache.clone(), key_states, value_states, cache_seqlens, bsr_planner
    )
    # flash_attn_with_kvcache (should be equivalent for causal mask)
    from flash_attn import flash_attn_with_kvcache

    out_flashattn = flash_attn_with_kvcache(
        query_states, K_Cache.clone(), V_Cache.clone(),
        key_states, value_states,
        causal=True, cache_seqlens=cache_seqlens
    )

    # Compare outputs
    diff = (out_planner - out_flashattn).abs().max().item()
    print(f"Max absolute difference between planner and flash_attn_with_kvcache: {diff}")
    print("Shape of output:", out_planner.shape)
    print("Test passed!" if diff < 1e-2 else "Test failed!")
