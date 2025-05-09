# SpecAttn: Speculating Sparse Attention

[![GitHub stars](https://img.shields.io/github/stars/Harsh-Sensei/SpecAttn?style=social)](https://github.com/Harsh-Sensei/SpecAttn)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

**SpecAttn** is a training-free framework for accelerating LLM inference through dynamic sparse attention using draft models.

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

- **Binary search algorithm**: Instead of expensive sorting operations (O(n log n)), we use binary search to find the optimal threshold (O(n log(max_val))), making the selection process much faster for large attention matrices.

- **Triton kernel implementation**: Our CUDA implementation processes each query in parallel, uses block processing for optimal memory access, and avoids unnecessary data transfers between CPU and GPU.

- **Performance**: This implementation is 5-10x faster than traditional sorting-based approaches for large matrices, critical for real-time inference with long contexts.

```python
# Simplified usage example
def get_sparse_attention_mask(draft_attn, p=0.9):
    """
    Create a sparse attention mask using nucleus sampling (top-p).
    
    Args:
        draft_attn: Attention weights from draft model [num_queries, num_queries + kv_cache_size]
        p: Probability threshold (e.g., 0.9 for 90% of attention mass)
    
    Returns:
        attention_mask: Boolean mask for sparse attention
    """
    return top_p_triton(draft_attn, p)
```

### Attention Matrix Format

Our implementation handles attention matrices with the shape `[num_queries, num_queries + kv_cache_size]`, where each row represents the attention weights for one query token and sums to 1.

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
   - Small draft model (e.g., GPT-2) paired with larger verifier model (e.g., LLaMA-2)
   - Efficient mapping between model layers using similarity analysis

2. **Dynamic Sparse Attention Mask Generation**:
   - Forward pass through draft model to extract attention patterns
   - Efficient top-p selection to identify important tokens

3. **Sparse Attention in Verifier Model**:
   - Apply generated masks to limit attention computation
   - Maintain quality while reducing computational complexity

### Performance Optimization

The implementation includes several optimizations:

- **Sorting-free top-p algorithm**: Uses binary search instead of sorting for faster token selection (O(n log(max_val)) vs O(n log n))
- **Triton CUDA kernels**: Parallel processing of queries for maximum GPU utilization
- **Block processing**: Optimized memory access patterns for better throughput
- **Minimal data transfer**: Keeps computation on GPU to avoid PCIe bottlenecks


## Authors
- Harsh Shah
- Manan Sharma
- Annanya Chauhan

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

This work was done as part of the 15-624 Machine Learning Systems course at Carnegie Mellon University.