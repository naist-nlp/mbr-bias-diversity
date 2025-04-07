#!/bin/bash

mkdir -p ../output/full/decoded/xsum
../venv/bin/python3.11 decode.py --hypotheses ../output/full/samples/xsum/epsilon_064.jsonl.gz --pseudo_references ../output/full/samples/xsum/ancestral_064.jsonl.gz --metric bertscore --model_names microsoft/deberta-large-mnli --output ../output/full/decoded/xsum/ancestral_064.jsonl
gzip --force ../output/full/decoded/xsum/ancestral_064.jsonl
