import os
import json
from datasets import load_dataset

# Assuming output_path is defined somewhere in your script
output_path = "/home/scratch/hshah2/longbench"  # Replace with actual path if needed

# Create the output directory if it doesn't exist
os.makedirs(output_path, exist_ok=True)

datasets = ["hotpotqa", "2wikimqa", "musique", "dureader", "narrativeqa", "qasper", "multifieldqa_en", \
    "multifieldqa_zh", "gov_report", "qmsum", "vcsum", "trec", "triviaqa", "lsht", "passage_count", \
    "passage_retrieval_en", "passage_retrieval_zh", "lcc", "repobench-p"]

for dataset in datasets:
    print(f"Processing dataset: {dataset}")
    data = load_dataset('THUDM/LongBench', dataset, split='test')
    
    # Define the output file path for this dataset
    output_file = os.path.join(output_path, f"{dataset}.jsonl")
    
    # Save the dataset as JSONL
    with open(output_file, 'w', encoding='utf-8') as f:
        for item in data:
            f.write(json.dumps(item) + '\n')
    
    print(f"Saved {dataset} to {output_file}")

print("All datasets processed successfully!")