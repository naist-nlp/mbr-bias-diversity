#!/bin/bash

mkdir -p ../output/full/decoded/wmt19.en-ru
../venv/bin/python3.11 decode.py --hypotheses ../output/full/samples/wmt19.en-ru/epsilon_064.jsonl.gz --pseudo_references ../output/full/samples/wmt19.en-ru/ancestral_032.jsonl.gz --metric comet --model_names Unbabel/wmt22-comet-da --output ../output/full/decoded/wmt19.en-ru/ancestral_032.jsonl
gzip --force ../output/full/decoded/wmt19.en-ru/ancestral_032.jsonl
