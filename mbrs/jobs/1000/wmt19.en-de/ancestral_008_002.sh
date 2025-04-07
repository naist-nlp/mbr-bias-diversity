#!/bin/bash

mkdir -p ../output/1000/decoded/wmt19.en-de
../venv/bin/python3.11 decode.py --hypotheses ../output/1000/samples/wmt19.en-de/epsilon_064.jsonl.gz --pseudo_references ../output/1000/samples/wmt19.en-de/ancestral_008.jsonl.gz --metric comet --model_names ../models/comet/5/epoch=3-step=14660-val_kendall=0.157.ckpt,../models/comet/4/epoch=3-step=14660-val_kendall=0.157.ckpt --output ../output/1000/decoded/wmt19.en-de/ancestral_008_002.jsonl
gzip --force ../output/1000/decoded/wmt19.en-de/ancestral_008_002.jsonl
