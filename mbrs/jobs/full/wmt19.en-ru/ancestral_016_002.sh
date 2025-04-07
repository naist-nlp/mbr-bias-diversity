#!/bin/bash

mkdir -p ../output/full/decoded/wmt19.en-ru
../venv/bin/python3.11 decode.py --hypotheses ../output/full/samples/wmt19.en-ru/epsilon_064.jsonl.gz --pseudo_references ../output/full/samples/wmt19.en-ru/ancestral_016.jsonl.gz --metric comet --model_names ../models/comet/5/epoch=3-step=14660-val_kendall=0.157.ckpt,../models/comet/4/epoch=3-step=14660-val_kendall=0.157.ckpt --output ../output/full/decoded/wmt19.en-ru/ancestral_016_002.jsonl
gzip --force ../output/full/decoded/wmt19.en-ru/ancestral_016_002.jsonl
