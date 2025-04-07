#!/bin/bash

mkdir -p ../output/full/decoded/wmt19.en-de
../venv/bin/python3.11 decode.py --hypotheses ../output/full/samples/wmt19.en-de/epsilon_064.jsonl.gz --pseudo_references ../output/full/samples/wmt19.en-de/ancestral_064.jsonl.gz --metric comet --model_names Unbabel/wmt22-comet-da --output ../output/full/decoded/wmt19.en-de/ancestral_064.jsonl
gzip --force ../output/full/decoded/wmt19.en-de/ancestral_064.jsonl
