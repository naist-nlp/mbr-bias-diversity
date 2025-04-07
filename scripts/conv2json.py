import glob
import os
import argparse
import csv
import pandas as pd
import json
import datasets
import gzip

def options():
    parser = argparse.ArgumentParser(description='Options')
    parser.add_argument('--input_dir', type=str)
    parser.add_argument('--output', type=str)
    parser.add_argument('--dataset_dir', type=str, default="./model-based-mbr/dataset")
    args = parser.parse_args()
    return args

def load_dataset(args, n_lines, ref=False):
    dataset = args.input_dir.split("/")[4]
    if "wmt19" in dataset:
        subdir_name = "wmt19-text"
    elif "iwslt17" in dataset:
        subdir_name = "iwslt17-text"
    elif dataset == "xsum":
        subdir_name = "xsum"
    elif dataset == "cnndm":
        subdir_name = "cnn_cln"
    else:
        subdir_name = "hf"  # Using huggingface dataset

    if not (subdir_name == "hf"):
        if subdir_name in ["wmt19-text", "iwslt17-text", "wmt21"]:
            # dataset is wmt19.{src}-{trg}

            src_lang = dataset.split(".")[1].split("-")[0]
            trg_lang = dataset.split(".")[1].split("-")[1]

            if not ref:
                filename = dataset + "." + src_lang
            else:
                filename = dataset + "." + trg_lang
        else:
            if not ref:
                filename = "test.source"
            else:
                filename = "test.target"

        path = os.path.join(args.dataset_dir, subdir_name, filename)

        with open(path) as f:
            lines = f.read().splitlines()
    else:
        if dataset == "samsum":
            dataset = datasets.load_dataset("samsum", split="test")
            if not ref:
                lines = dataset["dialogue"]
            else:
                lines = dataset["summary"]
        elif dataset == "nocaps":
            dataset = datasets.load_dataset("HuggingFaceM4/NoCaps", split="validation")
            if not ref:
                lines = []
            else:
                lines = dataset["annotations_captions"]
        elif dataset == "mscoco-ft":
            if not ref:
                lines = []
            else:
                dataset = datasets.load_dataset("HuggingFaceM4/COCO", name="2014_captions", split="test")
                lines = [row["sentences_raw"] for row in dataset]
        else:
            assert False

    return lines[:n_lines]

def load_samples(args):
    files = glob.glob(args.input_dir + "/*")
    samples_lst = []
    probs_lst = []
    for sample_id in range(len(files)):
        samples_lst.append([])
        probs_lst.append([])
        file_name = "{:04}".format(sample_id)
        df = pd.read_csv(
                args.input_dir + "/" + file_name,
                sep=",",
                quoting=csv.QUOTE_ALL,
                quotechar='"',
                lineterminator="\n",
                header=0
            )
        for ln, row in enumerate(df.itertuples()):
            samples_lst[-1].append(row.text)
            probs_lst[-1].append(row.probability)
    return samples_lst, probs_lst

def main():
    args = options()
    samples_lst, probs_lst = load_samples(args)
    src_lst = load_dataset(args, n_lines=len(samples_lst)) 
    refs_lst = load_dataset(args, n_lines=len(samples_lst), ref=True)
    assert(len(samples_lst) == len(probs_lst))
    assert(len(samples_lst) == len(refs_lst))
    with open(args.output, "w") as f_out:
        if len(src_lst) == 0:
            for refs, samples, probs in zip(refs_lst, samples_lst, probs_lst):
                if not isinstance(refs, list):
                    refs = [refs]
                json.dump({"refs" : list(map(str, refs)), "samples" : list(map(str, samples)), "probs" : list(map(float, probs))}, f_out)
                f_out.write("\n")
        else:
            assert(len(src_lst) == len(refs_lst))
            for src, refs, samples, probs in zip(src_lst, refs_lst, samples_lst, probs_lst):
                if not isinstance(refs, list):
                    refs = [refs]
                json.dump({"src" : str(src), "refs" : list(map(str, refs)), "samples" : list(map(str, samples)), "probs" : list(map(float, probs))}, f_out)
                f_out.write("\n")

if __name__ == "__main__":
    main()
