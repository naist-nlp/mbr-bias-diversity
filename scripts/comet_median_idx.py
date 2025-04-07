import argparse
import statistics
import json
import os
import torch
import glob

# models/mnli/7/microsoft/deberta-large-mnli/all_results.json

def options():
    parser = argparse.ArgumentParser(description='Options')
    parser.add_argument('--input_dir', type=str, default="../models/comet/")
    parser.add_argument('--num_models', type=int, default=8)
    parser.add_argument('--augment_size', type=int, default=1)
    args = parser.parse_args()
    return args

def get_score(dir_name):
    ckpts = {}
    for ckpt_name in glob.glob(dir_name + '/*'):
        ckpts[ckpt_name] = float(ckpt_name.split(".")[-2].split("=")[-1])
    ckpt = sorted(ckpts.items(), key=lambda x:x[1], reverse=True)[0]
    return ckpt

def main():
    args = options()
    scores = []
    file_paths = []
    for idx in range(args.num_models):
        model_dir = os.path.join(args.input_dir, str(idx))
        ckpt = get_score(model_dir)
        scores.append(ckpt[1])
        file_paths.append("." + ckpt[0])
    median = statistics.median(scores)
    topk_values, topk_idx = torch.topk(-(torch.Tensor(scores) - median).abs(), args.augment_size)
    print(",".join([file_paths[idx] for idx in topk_idx]))

if __name__ == "__main__":
    main()
