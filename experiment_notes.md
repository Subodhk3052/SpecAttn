# Experiment Plan
What is the cost function?
- similarity - lambda * fraction of tokens [yep]
- KL div [yep] - Going with this
- 
How to map?  
- Monotonic
- Argmax   [yep] - Going with this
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

## Perplexity analysis 
For the below configuration 
```
{
  "draft_model": "TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T",
  "target_model": "meta-llama/Llama-2-7b-hf",
  "mapping_file": "/home/annanyac/ml_sys_project/SpecAttn/output/attention_efficient_mapping_wikitext_TinyLlama-1.1B-intermediate-step-1431k-3T_Llama-2-7b-hf_argmax_kl_divergence/argmax_best_mapping.json",
  "data_path": "emozilla/pg19-test",
  "output_dir": "../output/ppl_results",
  "max_decode_steps": 2048,
  "p_value": 0.97,
  "prefill_ratio": 0.1,
  "max_gen_len": 2048,
  "use_device_map": false,
  "use_quest": false,
  "chunk_size": 16,
  "num_samples": 100,
  "max_input_length": 2048
}
```
The KV cache usage is : Average sparse selection ratio: 0.282598 (so a reduction of ~72%)  
The cumulative perplexity (1/n*sum(1/p)) graph is as follows : 
![Cum perplexity](assets/cumulative_perplexity_p0.97_argmax_tinyllama-llama2.png)
![Perplexity diff](assets/perplexity_difference_p0.97_argmax_tinyllama-llama2.png)
This leads to the following results:
```                                                                           
  Average sparse perplexity: 6.799                                                                     
  Average baseline perplexity: 6.435                                                                    
  Average difference: 0.364                                                                             
  Average relative increase: 5.657%
```

If the top_p is chosen to be 0.99, we get the following results,  
Average sparse selection ratio: 0.545323 (so reduction of ~46%)
```                                                                           
  Average sparse perplexity: 6.493                                                                     
  Average baseline perplexity: 6.435                                                                    
  Average difference: 0.058                                                                             
  Average relative increase: 0.901%
```

If the top_p is chosen to be 0.95, we get the following results,  
Average sparse selection ratio: 0.189373
```
             
  Average sparse perplexity: 7.506                                                                     
  Average baseline perplexity: 6.435                                                  
  Average difference: 1.071                                                           
  Average relative increase: 16.643%
```

For a similar configuration (WITH CHUNK SIZE=16) the quest results are as follows:
KV cache usage : 22.6  
The cumulative perplexity graphs:
![Cum perplexity](assets/quest_cumulative_perplexity_budget256.png)
![Perplexity diff](assets/quest_perplexity_difference_budget256.png)
This leads to the following results:
```
  Average Quest perplexity: 7.823                                                                 
  Average baseline perplexity: 6.435             
  Average difference: 1.389                      
  Average relative increase: 21.58%
```

StreamingLLM (without chunking) performs bad on PG-19 dataset. For the following config :
```
{
  "model_name_or_path": "meta-llama/Llama-2-7b-hf",
  "data_path": "emozilla/pg19-test",
  "output_dir": "output/streamingllm_ppl_results",
  "max_decode_steps": 2048,
  "prefill_ratio": 0.1,
  "start_size": 4,
  "recent_size": 256,
  "use_device_map": false,
  "num_samples": 100,
  "max_input_length": 2048
}
```
the results are : 
```
  Average StreamingLLM perplexity: 186.242
  Average full attention perplexity: 6.435
  Average difference: 179.807
  Average relative increase: 2794.32%
```
Tabular summarization of results : 

## Performance Comparison Table
First 2 layers are full attention for all the methods.
| Method | Perplexity | Perplexity Difference | Relative Increase | KV Cache Reduction |
|--------|------------|----------------------|-------------------|-------------------|
| **Baseline** | 6.435 | 0.000 | 0.000% | 0% |
| **StreamingLLM** | 186.242 | +179.807 | +2794.32% | 77.4% |
| **Quest** | 7.823 | +1.389 | +21.58% | 77.4% |
| **SpecAttn (p=0.95)** | 7.506 | +1.071 | +16.643% | 81.1% |
| **SpecAttn (p=0.97)** | 6.799 | +0.364 | +5.657% | 71.7% |
| **SpecAttn (p=0.99)** | 6.493 | +0.058 | +0.901% | 45.5% |


