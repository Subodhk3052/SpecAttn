# Default parameters
# MODELPATH=${1:-"lmsys/longchat-7b-v1.5-32k"}
MODELPATH=${1:-"meta-llama/Llama-2-7b-hf"}

OUTPUT_DIR=${2:-"quest_ppl_results"}
DEVICE=${3:-"1"}
TOKEN_BUDGET=${4:-"256"}
CHUNK_SIZE=${5:-"16"}
MAX_DECODE_STEPS=${6:-"2048"}
NUM_SAMPLES=${7:-"100"}

echo "=================================="
echo "Quest Perplexity Analysis"
echo "=================================="
echo "Model: $MODELPATH"
echo "Output Directory: $OUTPUT_DIR"
echo "Device: $DEVICE"
echo "Token Budget: $TOKEN_BUDGET"
echo "Chunk Size: $CHUNK_SIZE"
echo "Max Decode Steps: $MAX_DECODE_STEPS"
echo "Number of Samples: $NUM_SAMPLES"
echo "=================================="

cd evaluation/pg19
# Create output directory
mkdir -p $OUTPUT_DIR

# Set CUDA device
export CUDA_VISIBLE_DEVICES=$DEVICE

# Run Quest analysis
echo "Starting Quest perplexity analysis..."
python -u ppl_detailed_eval.py \
    --model_name_or_path $MODELPATH \
    --output_dir $OUTPUT_DIR \
    --token_budget $TOKEN_BUDGET \
    --chunk_size $CHUNK_SIZE \
    --max_decode_steps $MAX_DECODE_STEPS \
    --num_samples $NUM_SAMPLES \
    --max_input_length 2048

echo "Quest perplexity analysis completed!"
echo "Results saved to: $OUTPUT_DIR"

# Optional: Display final summary if log file exists
if [ -f "$OUTPUT_DIR/quest_log.txt" ]; then
    echo ""
    echo "Summary:"
    echo "========"
    tail -n 10 "$OUTPUT_DIR/quest_log.txt"
fi