import argparse
import statistics
import json
import os
import torch

def options():
    parser = argparse.ArgumentParser(description='Options')
    parser.add_argument('--input_dir', type=str, default="../models/mnli/")
    parser.add_argument('--model_name', type=str, default="microsoft/deberta-large-mnli")
    parser.add_argument('--num_models', type=int, default=8)
    parser.add_argument('--augment_size', type=int, default=1)
    args = parser.parse_args()
    return args

def get_accuracy(dir_name):
    config_path = os.path.join(dir_name, "all_results.json")
    with open(config_path) as f_in:
        config = json.load(f_in)
    return float(config["eval_accuracy"])

def main():
    args = options()
    accuracies = []
    model_dirs = []
    for idx in range(args.num_models):
        model_dir = os.path.join(args.input_dir, str(idx), args.model_name)
        accuracies.append(get_accuracy(model_dir))
        model_dirs.append("." + model_dir)
    median = statistics.median(accuracies)
    topk_values, topk_idx = torch.topk(-(torch.Tensor(accuracies) - median).abs(), args.augment_size)
    print(",".join([model_dirs[idx] for idx in topk_idx]))

if __name__ == "__main__":
    main()
