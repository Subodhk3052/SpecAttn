# Experiment Plan
What is the cost function?
- similarity - lambda * fraction of tokens [yep]
- KL div [yep] - Going with this
- 
How to map?  
- Monotonic
- Argmax   
How aligned are different attentions?
- KL div
- Corr
Reduction in KV cache, Reduction in perplexity

Results of sorting-free kernel  

---------------------------------------------------------------------------

Results of chunking 
- Quest

---------------------------------------------------------------------------


# Experiments
## Best mapping using KL divergence and argmax
Sequence length : 512   
Dataset : Wikitext  
Llama2 7B - Llama160m : Best Mapping Score (KL div sum): 61.0679
[llama2-llama160m](assets/aggregated_kl_divergence_with_mapping.png)
Llama2 7B - Tinyllama1.1B : Best Mapping Score (KL div sum): 8.4324
[llama2-llama160m](assets/aggregated_kl_divergence_with_mapping_tiny_llama.png)

## Correlation for best mapping (of top 100 tokens in verifier)
Mapping : `attention_efficient_mapping_wikitext_TinyLlama-1.1B-intermediate-step-1431k-3T_Llama-2-7b-hf_argmax_kl_divergence`  
Input : 2048 tokens  
![corrlation of attentions](assets/correlation_by_layer.png)
![KL div](assets/kl_divergence_by_layer.png)