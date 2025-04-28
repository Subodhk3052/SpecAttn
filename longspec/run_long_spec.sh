LONG_BENCH_PATH=/home/scratch/hshah2/longbench

CUDA_VISIBLE_DEVICES=2 python inference_long-bench.py\
    --model_name llama8b\
    --method tree\
    --task gov_report\
    --data_path_prefix $LONG_BENCH_PATH\
    --test_length 0\
    --max_gen_len 1024\
    --temperature 0\
    --tree_shape 4 16 16 16 16