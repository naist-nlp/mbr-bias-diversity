#!/bin/bash

mkdir -p ../output/1000/decoded/wmt19.en-de
../venv/bin/python3.11 decode.py --hypotheses ../output/1000/samples/wmt19.en-de/ancestral_064.jsonl.gz --pseudo_references ../output/1000/samples/wmt19.en-de/ancestral_064.jsonl.gz --metric comet --model_names Unbabel/wmt22-comet-da --output ../output/1000/decoded/wmt19.en-de/ancestral_ancestral_064.jsonl
gzip --force ../output/1000/decoded/wmt19.en-de/ancestral_ancestral_064.jsonl
