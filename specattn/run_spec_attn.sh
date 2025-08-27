#!/bin/bash

# Path to LongBench dataset
LONG_BENCH_PATH=../data/longbench/

# Grid search parameters
# PROMPT_LENGTHS=(10 100 1000)
# TOP_P_VALUES=(0.9 0.95 0.98)
# PROMPT_LENGTHS=(128 256 512 1024 2048)
TOP_P_VALUES=(0.97)
PROMPT_LENGTHS=(204)
NUM_DATAPOINTS=2
# MAX_GEN_LEN=1843
MAX_GEN_LEN=1843
# TOP_P_VALUES=(1.0)
# Path to the mapping file
# MAPPING_FILE="/zfsauton2/home/hshah2/mini_projects/attention_analysis/attention_jaccard_wikitext_llama-68m_Llama-2-7b-hf/monotonic_best_mapping.json"
MAPPING_FILE="../output/attention_efficient_mapping_wikitext_TinyLlama-1.1B-intermediate-step-1431k-3T_Llama-2-7b-hf_argmax_kl_divergence/argmax_best_mapping.json"
# Task name
TASK="gov_report"


# Create a results directory with timestamp
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
RESULTS_DIR="../output/specattn_latency_results"
mkdir -p $RESULTS_DIR

# Log file for the grid search
LOG_FILE="${RESULTS_DIR}/grid_search_log.txt"

echo "Starting grid search at $(date)" | tee -a $LOG_FILE
echo "Parameters:" | tee -a $LOG_FILE
echo "- Prompt lengths: ${PROMPT_LENGTHS[*]}" | tee -a $LOG_FILE
echo "- Top-p values: ${TOP_P_VALUES[*]}" | tee -a $LOG_FILE
echo "- Task: $TASK" | tee -a $LOG_FILE
echo "- Results directory: $RESULTS_DIR" | tee -a $LOG_FILE
echo "- Mapping file: $MAPPING_FILE" | tee -a $LOG_FILE

# Iterate through all combinations
for PROMPT_LENGTH in "${PROMPT_LENGTHS[@]}"; do
    for TOP_P in "${TOP_P_VALUES[@]}"; do
        echo -e "\n\n=======================================" | tee -a $LOG_FILE
        echo "Running with prompt_length=$PROMPT_LENGTH, top_p=$TOP_P" | tee -a $LOG_FILE
        echo "Started at: $(date)" | tee -a $LOG_FILE
        
        # Output file for this specific run
        OUTPUT_FILE="${RESULTS_DIR}/result_prompt${PROMPT_LENGTH}_topp${TOP_P}.txt"
    
        # Run the command and capture both stdout and stderr
        {   
            CUDA_VISIBLE_DEVICES=0 python  run_llama_spec_bench.py \
                --model_name llamaspec \
                --task $TASK \
                --data_path_prefix $LONG_BENCH_PATH \
                --prompt_len $PROMPT_LENGTH \
                --test_length $NUM_DATAPOINTS \
                --max_gen_len $MAX_GEN_LEN \
                --temperature 0 \
                --mapping_file $MAPPING_FILE \
                --top_p $TOP_P\
                --output_dir $RESULTS_DIR \
                --full_attention
                # --test_no_spec
        } > >(tee -a $OUTPUT_FILE) 2> >(tee -a "${OUTPUT_FILE}.err" >&2)

        
        # Record completion
        echo "Finished at: $(date)" | tee -a $LOG_FILE
        echo "Results saved to: $OUTPUT_FILE" | tee -a $LOG_FILE
        
        # Add a small delay to prevent resource contention
        sleep 2
    done
done

# Add second set of commands with CUDA_VISIBLE_DEVICES=1 and p=1
# echo -e "\n\n=======================================" | tee -a $LOG_FILE
# echo "Running additional tests with CUDA_VISIBLE_DEVICES=1 and top_p=1.0" | tee -a $LOG_FILE

# # Run for each prompt length with p=1
# for PROMPT_LENGTH in "${PROMPT_LENGTHS[@]}"; do
#     echo -e "\n-----------------------------------" | tee -a $LOG_FILE
#     echo "Running with CUDA_VISIBLE_DEVICES=1, prompt_length=$PROMPT_LENGTH, top_p=1.0" | tee -a $LOG_FILE
#     echo "Started at: $(date)" | tee -a $LOG_FILE
    
#     # Output file for this specific run
#     OUTPUT_FILE="${RESULTS_DIR}/result_cuda1_prompt${PROMPT_LENGTH}_topp1.0.txt"
    
#     # Run the command and capture both stdout and stderr
#     {
#         CUDA_VISIBLE_DEVICES=1 python run_llama_spec_bench.py \
#             --model_name llamaspec \
#             --task $TASK \
#             --data_path_prefix $LONG_BENCH_PATH \
#             --prompt_len $PROMPT_LENGTH \
#             --test_length $NUM_DATAPOINTS \
#             --max_gen_len $MAX_GEN_LEN \
#             --temperature 0 \
#             --mapping_file $MAPPING_FILE \
#             --top_p 1.0 \
#             --test_no_spec

#     } > >(tee -a $OUTPUT_FILE) 2> >(tee -a "${OUTPUT_FILE}.err" >&2)
    
#     # Record completion
#     echo "Finished at: $(date)" | tee -a $LOG_FILE
#     echo "Results saved to: $OUTPUT_FILE" | tee -a $LOG_FILE
    
#     # Add a small delay to prevent resource contention
#     sleep 2
# done

echo -e "\n\nGrid search completed at $(date)" | tee -a $LOG_FILE
echo "All results saved to $RESULTS_DIR" | tee -a $LOG_FILE