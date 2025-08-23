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
Below graph shows the average perplexity when p=0.95. Average sparse selection ratio: 0.317726, which means ~68% reduction.  
![Cumulative perplexity](assets/cumulative_perplexity_p_0.95.png)
Difference in perplexity :  
![Difference perplexity](assets/perplexity_difference_p_0.95.png)
Some aggregated results for perplexity by this method is given below. 
```bash
Average sparse perplexity: 6.307
Average baseline perplexity: 5.860
Average difference: 0.447
Average relative increase: 7.63%
```

A similar analysis for quest gives the following graph. Notice how the error keeps on accumulating as the number of decoding step increases.
![Cumulative Perplexity](assets/quest_cumulative_perplexity.png)
![Perplexity Difference](assets/quest_perplexity_difference.png)

```bash
  Average Quest perplexity: 6.327                        
  Average baseline perplexity: 5.860                          
  Average difference: 0.467                
  Average relative increase: 7.97%  
```
For 1024 decoding steps and 256 token budget, we get the below numbers :
```bash
  Average Quest perplexity: 7.007
  Average baseline perplexity: 6.158     
  Average difference: 0.850         
  Average relative increase: 13.80% 
```
Some chunked result for 5 samples, 
```bash
SpecAttn, fixed k 16, chunk_size 16
  Average sparse perplexity: 11.859
  Average baseline perplexity: 8.467
  Average difference: 3.393
  Average relative increase: 40.07%
Average sparse selection ratio: 0.385359


Quest, fixed k 16, chunk_size 16 
  Average Quest perplexity: 9.798                                                               
  Average baseline perplexity: 8.468                                                            
  Average difference: 1.330                                                                     
  Average relative increase: 15.70% 
Average sparse selection ratio: 0.3559


SpecAttn, top_p 0.95, chunk_size 16
  Average sparse perplexity: 10.554
  Average baseline perplexity: 8.467
  Average difference: 2.087
  Average relative increase: 24.65%
Average sparse selection ratio: 0.427226


SpecAttn, top_p 0.98, chunk_size 16
  Average sparse perplexity: 9.295
  Average baseline perplexity: 8.467
  Average difference: 0.828
  Average relative increase: 9.78%
Average sparse selection ratio: 0.613698


```

From the above, it is surprising to note that the if we keep the same top_k for quest and SpecAttn, SpecAttn has a worse performance, indicating the token chunks selected by SpecAttn are not good enough. So another immediate experiment that should be done is dynamic quest using.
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

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

This work was started as part of the 15-624 Machine Learning Systems course at Carnegie Mellon University.

# Appendix

## Pseudo Code for Speculative Sampling

*Source: [https://jaykmody.com/blog/speculative-sampling/](https://jaykmody.com/blog/speculative-sampling/)*

### Helper Function

```python
def max_fn(x):
    """
    Computes the positive part of a probability distribution and normalizes it.
    
    This function is used in the rejection sampling step to create a proper 
    probability distribution from the difference between target and draft 
    distributions (q - p). Only positive values are kept, and the result 
    is normalized to sum to 1.
    
    Args:
        x (np.array): Input probability distribution or difference vector
        
    Returns:
        np.array: Normalized probability distribution with only positive values
    """
    # Keep only positive values, set negative values to 0
    x_max = np.where(x > 0, x, 0)
    
    # Normalize to ensure the result sums to 1 (valid probability distribution)
    return x_max / np.sum(x_max)
```

### Main Speculative Sampling Algorithm

```python
def speculative_sampling(x, draft_model, target_model, N, K):
    """
    Implements speculative sampling to accelerate autoregressive generation.
    
    The algorithm works by using a faster draft model to generate K candidate 
    tokens, then using the target model to verify these candidates. Accepted 
    tokens are kept, rejected tokens trigger resampling from a corrected 
    distribution.
    
    Args:
        x (np.array): Initial sequence of tokens
        draft_model (callable): Fast draft model for generating candidates
        target_model (callable): Target model for verification
        N (int): Number of new tokens to generate
        K (int): Number of draft tokens to generate per iteration
        
    Returns:
        np.array: Extended sequence with N additional tokens sampled from 
                 target distribution
    """
    # NOTE: The original paper uses 1-based indexing, but Python uses 0-based
    # indexing. We account for this with -1 adjustments when using n, T, or t
    
    n = len(x)              # Current sequence length
    T = len(x) + N          # Target final sequence length

    # Continue until we've generated N new tokens
    while n < T:
        
        # ========================================================================
        # Step 1: Generate K draft tokens using the fast draft model
        # ========================================================================
        x_draft = x.copy()  # Start with current sequence
        
        # Autoregressively generate K candidate tokens
        for _ in range(K):
            # Get probability distribution from draft model
            p = draft_model(x_draft)
            
            # Sample next token from draft model's distribution
            next_token = sample(p[-1])  # p[-1] is distribution for next position
            x_draft = np.append(x_draft, next_token)

        # ========================================================================
        # Step 2: Get target model probabilities for the draft sequence
        # ========================================================================
        # Run target model forward pass on the entire draft sequence
        # This gives us the "ground truth" probabilities q for comparison
        q = target_model(x_draft)

        # ========================================================================
        # Step 3: Accept/reject draft tokens using the acceptance criterion
        # ========================================================================
        all_accepted = True  # Track if all K draft tokens are accepted
        
        # Evaluate each of the K draft tokens
        for _ in range(K):
            i = n - 1                    # Index of current position (0-based)
            j = x_draft[i + 1]          # The draft token at position i+1
            
            # Acceptance probability: min(1, q(x_j) / p(x_j))
            # This ensures we don't over-sample from regions where draft 
            # model has higher probability than target model
            acceptance_prob = min(1, q[i][j] / p[i][j])
            
            if np.random.random() < acceptance_prob:
                # Token is accepted - add it to our sequence
                x = np.append(x, j)
                n += 1
            else:
                # Token is rejected - resample from corrected distribution
                
                # Create corrected distribution: max(0, q - p) normalized
                # This removes the "excess" probability that the draft model
                # assigned compared to the target model
                corrected_dist = max_fn(q[i] - p[i])
                
                # Sample replacement token from corrected distribution
                replacement_token = sample(corrected_dist)
                x = np.append(x, replacement_token)
                n += 1
                
                # Mark that not all tokens were accepted and break the loop
                all_accepted = False
                break

        # ========================================================================
        # Step 4: If all draft tokens were accepted, sample one more token
        # ========================================================================
        if all_accepted:
            # All K draft tokens were accepted, so we can generate one more
            # token directly from the target model's distribution
            final_token = sample(q[-1])  # q[-1] is distribution for next position
            x = np.append(x, final_token)
            n += 1

        # Sanity check: sequence length should match our counter
        assert n == len(x), f"Length mismatch: n={n}, len(x)={len(x)}"

    return x
```

## Proof of Correctness

### Theorem
*The speculative sampling algorithm samples from the target distribution.*

### Proof

Let's prove that the above algorithm correctly samples from the target distribution **q** even though it uses a draft distribution **p** for efficiency.

**Given:** A sample **x'** from the draft distribution **p**

**To Prove:** The final sample **X** follows the target distribution **q**

The final sample **X** can take value **x** in two mutually exclusive scenarios:

1. **Direct acceptance:** **x' = x** and **x'** is accepted
2. **Rejection and resampling:** **x'** is rejected and **x** is chosen during resampling

This gives us the fundamental equation:

```
P(X = x) = P(x' = x) × P(x' is accepted | x' = x) + P(x' is rejected) × P(X = x | x' is rejected)
```

**Step 1: Identify the components**

From our algorithm:
- **P(x' = x) = p(x)** (draft distribution)
- **P(x' is accepted | x' = x) = min(1, q(x)/p(x))** (acceptance criterion)  
- **P(X = x | x' is rejected) = max(0, q(x) - p(x)) / Σ_z max(0, q(z) - p(z))** (resampling distribution)

**Step 2: Calculate the rejection probability**

The probability that any sample is rejected:

```
P(x' is rejected) = 1 - P(x' is accepted)
                  = 1 - Σ_z P(x' is accepted | x' = z) × P(x' = z)
                  = 1 - Σ_z min(1, q(z)/p(z)) × p(z)
                  = 1 - Σ_z min(p(z), q(z))
                  = Σ_z (q(z) - min(p(z), q(z)))
                  = Σ_z max(0, q(z) - p(z))
```

This sum is exactly the normalization constant in our resampling distribution!

**Step 3: Substitute and simplify**

Substituting back into our fundamental equation:

```
P(X = x) = p(x) × min(1, q(x)/p(x)) + Σ_z max(0, q(z) - p(z)) × [max(0, q(x) - p(x)) / Σ_z max(0, q(z) - p(z))]
```

The normalization constants cancel:

```
P(X = x) = p(x) × min(1, q(x)/p(x)) + max(0, q(x) - p(x))
         = min(p(x), q(x)) + max(0, q(x) - p(x))
         = q(x)
```

**Conclusion:** The algorithm correctly samples from the target distribution **q**, regardless of the choice of draft distribution **p**. This mathematical guarantee allows us to use a faster draft model for candidate generation while maintaining the quality of the target model's distribution.

