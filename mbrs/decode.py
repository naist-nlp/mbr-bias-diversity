from mbrs.metrics import MetricCOMET
from mbrs.decoders import DecoderMBR
from mbrs.metrics.base import MetricBase
from mbrs.decoders.base import DecoderBase
from mbrs.decoders import DecoderReferenceBased
from mbrs import functional, timer

from dataclasses import dataclass
from typing import Optional
from torch import Tensor
from comet import download_model, load_from_checkpoint

import bert_score

import os
import argparse
import gzip
import json
import torch
import numpy as np

def options():
    parser = argparse.ArgumentParser(description='Options')
    parser.add_argument('--hypotheses', type=str)
    parser.add_argument('--pseudo_references', type=str)
    parser.add_argument('--metric', type=str, default="bertscore")
    parser.add_argument('--model_names', type=str, default="roberta-large")
    parser.add_argument('--output', type=str)
    parser.add_argument('--batch_size', type=int, default=64)
    args = parser.parse_args()
    
    return args

@dataclass
class ModifiedOutput:
    idx: list[int]
    sentences: list[str]
    scores: list[float]
    diversities: list[float]
    biases: list[float]

class ModifiedDecoderMBR(DecoderReferenceBased):
    """Modified MBR decoder class.

    - Time complexity: O(N^2)
    - Space complexity: O(N^2)

    References:
        S. Kumar and W. Byrne, 2004,
        "Minimum Bayes-Risk Decoding for Statistical Machine Translation".
        https://aclanthology.org/N04-1022

        B. Eikema and W. Aziz, 2020,
        "Is MAP Decoding All You Need?
        The Inadequacy of the Mode in Neural Machine Translation".
        https://aclanthology.org/2020.coling-main.398
    """

    def __init__(self, cfg: DecoderBase.Config, metrics: [MetricBase]) -> None:
        self.cfg = cfg
        self.metrics = metrics

    def decode(
        self,
        hypotheses: list[str],
        references: list[str],
        source: Optional[str] = None,
        gold_references: list[str] = None,
        nbest: int = 1,
        reference_lprobs: Optional[Tensor] = None,
    ) -> ModifiedOutput:
        """Select the n-best hypotheses based on the strategy.

        Args:
            hypotheses (list[str]): Hypotheses.
            references (list[str]): References.
            source (str, optional): A source.
            nbest (int): Return the n-best hypotheses.
            reference_lprobs (Tensor, optional): Log-probabilities for each reference sample.
              The shape must be `(len(references),)`. See `https://arxiv.org/abs/2311.05263`.

        Returns:
            DecoderMBR.Output: The n-best hypotheses.
        """
        with timer.measure("expectation"):

            pairwise_scores_lst = []
            for metric in self.metrics:
                pairwise_scores_lst.append(metric.pairwise_scores(hypotheses, references, source))
            pairwise_scores = torch.cat(pairwise_scores_lst, 1)
            assert(pairwise_scores.shape[0] == len(hypotheses))
            assert(pairwise_scores.shape[1] == len(references) * len(self.metrics))

            if reference_lprobs != None:
                lprobs_lst = []
                for mid in range(len(self.metrics)):
                    lprobs_lst.extend(reference_lprobs)
                reference_lprobs = lprobs_lst
                assert(len(reference_lprobs) == len(references) * len(self.metrics))
            
            expected_scores = functional.expectation(
                pairwise_scores,
                lprobs=reference_lprobs,
            )

        topk_scores, topk_indices = self.metrics[0].topk(expected_scores, k=nbest)
       
        pairwise_mean = pairwise_scores.mean(dim=1).unsqueeze(1)
        diversities = (pairwise_scores - pairwise_mean).pow(2)
        assert(diversities.shape == pairwise_scores.shape)
        diversities = diversities.mean(dim=1)
        assert(len(diversities.shape) == 1)
        assert(diversities.shape[0] == pairwise_scores.shape[0])
        # diversities = diversities.mean(dim=0)

        gold_scores = self.metrics[0].pairwise_scores(hypotheses, gold_references, source)
        assert(gold_scores.shape[0] == len(hypotheses)) 
        assert(gold_scores.shape[1] == len(gold_references)) 
        gold_scores = gold_scores.mean(dim=1).unsqueeze(1)
        assert(gold_scores.shape[0] == len(hypotheses))
        biases = (pairwise_scores - gold_scores).pow(2)
        assert(biases.shape == pairwise_scores.shape)
        biases = biases.mean(dim=1)
        assert(len(biases.shape) == 1)
        assert(biases.shape[0] == pairwise_scores.shape[0])
        assert(biases.shape[0] == gold_scores.shape[0])
        # biases = biases.mean(dim=0)
        
        return ModifiedOutput(
            idx=topk_indices,
            sentences=[hypotheses[idx] for idx in topk_indices],
            scores=topk_scores,
            biases=[biases[idx] for idx in topk_indices],
            diversities=[diversities[idx] for idx in topk_indices],
        )

class ModifiedMetricCOMET(MetricCOMET):
    
    def __init__(self, cfg: MetricCOMET.Config):
        self.cfg = cfg
        if os.path.exists(cfg.model):
            self.scorer = load_from_checkpoint(cfg.model)
        else:
            self.scorer = load_from_checkpoint(download_model(cfg.model))
        self.scorer.eval()
        for param in self.scorer.parameters():
            param.requires_grad = False

        if not cfg.cpu and torch.cuda.is_available():
            if cfg.fp16:
                self.scorer = self.scorer.half()
            elif cfg.bf16:
                self.scorer = self.scorer.bfloat16()
            self.scorer = self.scorer.cuda()

class MetricBERTScore():

    def __init__(self, args, model_name: str):
        self.args = args
        self.bertscore = bert_score.BERTScorer(model_type=model_name)

    def pairwise_scores(
            self, hypotheses: list[str], references: list[str], source: Optional[str] = None
    ) -> torch.Tensor:
        """
        # For debugging
        scores = []
        for hyp in hypotheses:
            results = self.bertscore.compute(
                    predictions=[hyp for idx in range(len(references))],
                    references=references,
                    batch_size=self.args.batch_size,
                    model_type="microsoft/deberta-large-mnli")
            scores.append(results["f1"])
        return torch.Tensor(scores)
        """
        folded_hypotheses = []
        folded_references = []
        for idx in range(len(hypotheses)):
            folded_references.extend(references)
        for hyp in hypotheses:
            folded_hypotheses.extend([hyp for idx in range(len(references))])
        results = self.bertscore.score(
                cands=folded_hypotheses,
                refs=folded_references,
                batch_size=self.args.batch_size)
        return torch.Tensor(results[2]).reshape(len(hypotheses), len(references))

    def topk(self, x, k = 1):
        values, indices = torch.topk(x, k=min(k, len(x)), largest=True)
        return values.tolist(), indices.tolist()

def load_jsonl(file_name: str):
    jsonl_lst = []
    if file_name.endswith(".gz"):
        with gzip.open(file_name) as f_in:
            for line in f_in:
                line = line.strip()
                jsonl_lst.append(json.loads(line))
    else:
        with open(file_name) as f_in:
            for line in f_in:
                line = line.strip()
                jsonl_lst.append(json.loads(line))
    return jsonl_lst

def load_metrics(args):
    metrics = []
    if args.metric == "comet":
        for model_name in args.model_names.split(","):
            # Setup COMET.
            metric_cfg = ModifiedMetricCOMET.Config(
                model=model_name,
                batch_size=args.batch_size,
                fp16=True,
            )
            metric = ModifiedMetricCOMET(metric_cfg)
            metrics.append(metric)
    elif args.metric == "bertscore":
        for model_name in args.model_names.split(","):
            metrics.append(MetricBERTScore(args, model_name=model_name))
    return metrics

def main():
    
    args = options()

    hyp_lst = load_jsonl(args.hypotheses)
    pr_lst = load_jsonl(args.pseudo_references)

    metrics = load_metrics(args)

    # Setup MBR decoding.
    decoder_cfg = ModifiedDecoderMBR.Config()
    decoder = ModifiedDecoderMBR(decoder_cfg, metrics)

    # Decode by COMET-MBR.
    # This example regards the hypotheses themselves as the pseudo-references.
    # Args: (hypotheses, pseudo-references, source)
    with open(args.output, "w") as f_out:
        idx = 0
        scores = []
        for hyp, pr in zip(hyp_lst, pr_lst):
            if "src" not in hyp:
                hyp["src"] = None
            output = decoder.decode(hyp["samples"], pr["samples"], source=hyp["src"], gold_references=hyp["refs"], nbest=len(hyp["samples"]))
            print(idx)
            print(output.sentences[0])
            print(float(output.scores[0]))
            print(float(output.biases[0]))
            print(float(output.diversities[0]))
            json.dump({
                        "src" : str(hyp["src"]),
                        "refs" : list(map(str, hyp["refs"])),
                        "outputs" : list(map(str, output.sentences)),
                        "scores" : list(map(float, output.scores)),
                        "biases" : list(map(float, output.biases)),
                        "diversities" : list(map(float, output.diversities))}, f_out)
            f_out.write("\n")
            idx += 1

if __name__ == "__main__":
    main()
