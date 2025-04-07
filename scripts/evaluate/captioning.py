from numba import cuda 
import argparse
import json
import gzip
import evaluate
import numpy as np

def options():
    parser = argparse.ArgumentParser(description='Options')
    parser.add_argument('--input', type=str)
    parser.add_argument('--output', type=str)
    args = parser.parse_args()
    return args

def load_jsonl(file_name: str):
    jsonl_lst = []
    with gzip.open(file_name) as f_in:
        for line in f_in:
            line = line.strip()
            jsonl_lst.append(json.loads(line))
    return jsonl_lst

def main():
    args = options()
    
    references = []
    predictions = []
    overall_biases = []
    one_best_biases = []
    overall_diversities = []
    one_best_diversities = []
    
    for jsonl in load_jsonl(args.input):
        references.append(jsonl["refs"])
        predictions.append(jsonl["outputs"][0])
        overall_biases.append(np.mean(jsonl["biases"]))
        one_best_biases.append(jsonl["biases"][0])
        overall_diversities.append(np.mean(jsonl["diversities"]))
        one_best_diversities.append(jsonl["diversities"][0])
    references = [reference[:len(references[0])] for reference in references]
    
    assert(all(len(references[0]) == len(reference) for reference in references))
    assert(len(predictions) == len(references))
    
    sacrebleu = evaluate.load("sacrebleu")
    result_sacrebleu = sacrebleu.compute(predictions=predictions, references=references, tokenize="13a")
    
    chrf = evaluate.load("chrf")
    result_chrf = chrf.compute(predictions=predictions, references=references)
    result_chrfpp = chrf.compute(predictions=predictions, references=references, word_order=2)
    
    rouge = evaluate.load('rouge')
    result_rouge = rouge.compute(predictions=predictions, references=references)
    
    # batchfy multiple references
    folded_predictions = []
    folded_references = []
    for reference in references:
        folded_references.extend(reference)
    for prediction in predictions:
        folded_predictions.extend([prediction for idx in range(len(references[0]))])
    
    bleurt = evaluate.load("bleurt", "BLEURT-20")
    result_bleurt = bleurt.compute(predictions=folded_predictions, references=folded_references)
    bleurt_scores = result_bleurt["scores"]
    
    device = cuda.get_current_device()
    device.reset()

    bertscore = evaluate.load("bertscore")
    result_bertscore = bertscore.compute(predictions=folded_predictions, references=folded_references, lang="en", model_type="microsoft/deberta-xlarge-mnli", rescale_with_baseline=True)
    
    with open(args.output, "w") as f_out:
        json.dump({
            "avg_one_best_biases" : float(np.mean(one_best_biases)),
            "avg_overall_biases" : float(np.mean(overall_biases)),
            "avg_one_best_diversities" : float(np.mean(one_best_diversities)),
            "avg_overall_diversities" : float(np.mean(overall_diversities)),
            "sacrebleu" : result_sacrebleu,
            "chrf" : result_chrf,
            "chrfpp" : result_chrfpp,
            "rouge" : result_rouge,
            "bleurt" : np.mean(bleurt_scores),
            "bertscore" : {"precision" : np.mean(result_bertscore["precision"]), "recall" : np.mean(result_bertscore["recall"]), "f1" : np.mean(result_bertscore["f1"])}}, f_out)
        f_out.write("\n")


if __name__ == "__main__":
    main()
