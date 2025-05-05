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

## How It Works

### 1. Problem: Dense Attention is Expensive

Standard attention in transformers requires O(n²) computation for sequence length n, becoming prohibitively expensive for long contexts. Most fixed sparsity patterns (block-sparse, sliding window) cannot adapt to the content and may miss important long-range dependencies.

### 2. Our Solution: Dynamic Sparse Attention

SpecAttn uses a small draft model to speculate which tokens are important for the verifier model to attend to:

1. **Layer Mapping**: We establish an efficient mapping between draft and verifier model layers using a dynamic programming approach that maximizes attention pattern similarity.

2. **Top-p Token Selection**: For each layer, we:
   - Extract attention weights from the draft model
   - Select the minimal set of tokens that account for p% of the total attention mass
   - The verifier model only attends to these selected tokens

3. **Theoretical Guarantee**: This approach provides an error bound of (1-p)·‖V‖, allowing control over the accuracy-efficiency trade-off.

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

## Authors
- Harsh Shah
- Manan Sharma
- Annanya Chauhan

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

This work was done as part of the 15-624 Machine Learning Systems course at Carnegie Mellon University.