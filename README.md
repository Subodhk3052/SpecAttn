# SpecAttn: Speculating Sparse Attention

[![GitHub stars](https://img.shields.io/github/stars/Harsh-Sensei/SpecAttn?style=social)](https://github.com/Harsh-Sensei/SpecAttn)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

**SpecAttn** is a training-free framework for accelerating LLM inference through dynamic sparse attention using draft models. TO put it briefly, it is a combination of speculative decoding and sparse attention.  

## Overview

SpecAttn accelerates LLM inference by combining speculative decoding with adaptive sparse attention. The key insight is to use a lightweight draft model to identify which tokens are most important for the high-capacity verifier model to attend to, reducing computational overhead while maintaining output quality.

![SpecAttn Architecture](assets/architecture.png)

## Key Features

- **Training-free**: Works with existing pre-trained models without fine-tuning
- **Adaptive sparsity**: Uses top-p sampling on attention weights to dynamically select important tokens
- **Cross-model layer mapping**: Efficiently maps layers between draft and verifier models
- **Seamless integration**: Compatible with existing speculative decoding frameworks

## How SpecAttn Works

### 1. Problem: Dense Attention is Expensive

Standard attention in transformers requires O(n²) computation for sequence length n, becoming prohibitively expensive for long contexts. Most fixed sparsity patterns (block-sparse, sliding window) cannot adapt to the content and may miss important long-range dependencies.

### 2. Our Solution: Dynamic Sparse Attention

SpecAttn uses a small draft model to speculate which tokens are important for the verifier model to attend to:

1. **Layer Mapping**: We establish an efficient mapping between draft and verifier model layers using a dynamic programming approach that maximizes attention pattern similarity.

2. **Top-p Token Selection**: For each layer and query, we:
   - Extract attention weights from the draft model
   - Select the minimal set of tokens that account for p% of the total attention mass using an efficient sorting-free algorithm
   - The verifier model only attends to these selected tokens

3. **Theoretical Guarantee**: This approach provides an error bound of (1-p)·‖V‖, allowing control over the accuracy-efficiency trade-off.

## Implementation Details

### Efficient Top-p Nucleus Sampling

To ensure high performance, we implement top-p nucleus sampling using a sorting-free approach:

- **Binary search algorithm**: Instead of expensive sorting operations (O(n log n)), we use binary search to find the optimal threshold (O(n log(1/eps))), making the selection process much faster for large attention matrices. 

- **Triton kernel implementation**: Our CUDA implementation processes each query in parallel, uses block processing for optimal memory access, and avoids unnecessary data transfers between CPU and GPU.



## Getting Started

```bash
git clone https://github.com/Harsh-Sensei/SpecAttn.git
cd SpecAttn
conda env create -f environment.yml
```

## Usage
To run the inference experiments
```bash
conda activate ml_sys_project
./run_spec_attn.sh
```

## Technical Details

### Framework Components

1. **Draft-Verifier Model Pairing**: 
   - Small draft model (e.g., llama-160m) paired with larger verifier model (e.g., LLaMA-2)
   - Efficient mapping between model layers using similarity analysis

2. **Dynamic Sparse Attention Mask Generation**:
   - Forward pass through draft model to extract attention patterns
   - Efficient top-p selection to identify important tokens

3. **Sparse Attention in Verifier Model**:
   - Apply generated masks to limit attention computation
   - Maintain quality while reducing computational complexity

## Analysis
(Unless specific otherwise, the draft model is Jackfram/llama-160m and the verifier model is llama2-7b)
There are two important analysis for the purpose of evaluating SpecAttn framework. One is, how much performance degradation is encountered due to the approximation of sparse attention. Second is how much latency is reduced.  
Some terminology for the following sections: 
1. p is used for the nucleus selection to get the top-p tokens using the draft models attention.

Below is a study of what fraction of tokens are selected for different sparsity values.  
![Sparsity vs Ratio by Layer](assets/sparsity_vs_ratio_by_layer.png)
Higher the slope towards higher p-value (the sparsity value) the better the compression. It can be observed that the slope for layer 0 (towards higher higher p) is the least among all layers. Below is the graph obtained by averaging the layers.  
![Sparsity vs Ratio by Layer](assets/average_sparsity_vs_ratio.png)
It can be observed that having the p-value close to 0.95, the ratio of tokens taken is 0.4, indicating an average of 60% reduction in KV cache usage during verification. More details on KV cache reduction can be found in the below sections.  
Next important analysis is how much degradation this sparse approximation costs. During decoding, each new generated token has it only keys and values which needs to be appended to the KV cache. Since the hidden states are obtained from a approximation of attention, the keys and values deviate from the thier values without the approximation and this accumulates over each decoding step. Below is graph depicting this "pollution" is KV cache along the decoding steps. This can be studied in two different ways, one is use the actual ground truth tokens while decoding, and the other is to use the argmax of the logits for the next token. The first one is to emphasize the deviation from ideal behaviour in justkeys and values of the generated tokens, while the second analysis also emphasizes how this "pollution" effects the generation of tokens.  
Below is graph showing the l2 distance of obtained keys and and values from the ones which had no approaximation (without using the ground truth). The comparison is also made with "self-guided", in which rather than using the draft model, the verifier model's attention is used for the sake of comparison (note that it is impractical to use verifier models's attention to get sparse attention, since we already used all the tokens to get the attention weights). It can be seen (as expected) that self-guided has lower drift in KV cache as compared to using draft attention.   
![Draft Attention](assets/kv_distance_analysis_draft.png)  
![Self-guided](assets/kv_distance_analysis_self_guided.png)   

Below are similar graphs when using the ground truth tokens for decoding, the kv cache drift for self-guided goes upto ~120, while that for draft goes to 160.
![Draft Attention](assets/kv_distance_analysis_draft_gt.png)  
![Self-guided](assets/kv_distance_analysis_self_guided_gt.png)   

### Perplexity analysis
(in this section perplexity values are essentially -logp)
The perplexity analysis done is similar to the one in [Quest](https://arxiv.org/pdf/2406.10774). PG-19 is used as dataset. ~200 tokens are used in prefill stage and 512 tokens are decoded. Ground truth tokens are fed at each decoding step and average perplexity is found for each deocding stage (average across all the texts).  
Below graph shows the average perplexity when p=0.95. Average sparse selection ratio: 0.326842, which means ~68% reduction. 
![Cumulative perplexity](assets/cumulative_perplexity_p_0.95.png)

### Effect of head specific masks

## Benchmarks
### Flashinfer vs FlexAttention

## Performance Optimization

The implementation includes several optimizations:

- **Sorting-free top-p algorithm**: Uses binary search instead of sorting for faster token selection (O(n log(max_val)) vs O(n log n))
- **Triton CUDA kernels**: Parallel processing of queries for maximum GPU utilization
- **Block processing**: Optimized memory access patterns for better throughput
- **Minimal data transfer**: Keeps computation on GPU to avoid PCIe bottlenecks


# Optimization Journey
This section details the entire process of optimizing the SpecAttn framework. It describes the various experiments, benchmarking and new implementations done to get insights for the optimization. This shall be useful for future work for inference optimization. 
## Naive implementation
In order to have **SpecAttn** to work, we need to have an optimized version sparse attention implementation. We use [BlockSparseAttentionWrapper](https://docs.flashinfer.ai/api/sparse.html) in order to first create sparse indices from arbitrary mask and then calculate the self-attention output. This is done at each layer of the verifier model.
Latency table :
## Reducing number of planner generations
It can be seen that SpecAttn is slower than speculative decoding with flash attention (it does surpass torch and flash attention implemetations) indicating that SpecAttn is detrimental to speculative decoding. Hence we started profiling the implementation to identify the bottlenecks. Below are some important highlights of the profiling (done using [cProfile](https://docs.python.org/3/library/profile.html)). 

It can be observed that flashinfer implementation is taking up a significant protion of latency. To tackle this, we reduced the number of times we need to create the block sparse attention planner. Since we require only `num_layers_draft` (number of layers in draft model) planners, but we were creating it for every large layer, we optimized the framework by storing the planners so that it can be reduced of other verifer model, hence reducing the number of planner creations from `num_layers_verifier` `->` `num_layers_draft`. This yielded the following results, 

## Mask generation improvement
Another thing to notice in the profiling output is that the mask generation process from draft model's attention weights also takes up significant time. In order to tackle that, we implemented an approximate sorting-free triton kernel for top-p nucleus identification. The idea is taken from [Twilight](https://arxiv.org/pdf/2502.02770) work. This reduces the mask generation time significantly as shown in the below graph.

## Flashinfer's block sparse benchmarking
From the profiling output, it can also be inferred that flashinfer's block sparse attention takes up significant time. Further, we need to check how much performance gain can be achieved by sparsifying the attention computation. It is surprising to see that using block sparse is detrimental to performance when cache length is higher. This indicates implementation of a better sparse attention kernels. 
## 

## Authors
- Harsh Shah
- Manan Sharma
- Annanya Chauhan

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

This work was started as part of the 15-624 Machine Learning Systems course at Carnegie Mellon University.