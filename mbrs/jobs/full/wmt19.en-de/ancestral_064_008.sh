#!/bin/bash

mkdir -p ../output/full/decoded/wmt19.en-de
../venv/bin/python3.11 decode.py --hypotheses ../output/full/samples/wmt19.en-de/epsilon_064.jsonl.gz --pseudo_references ../output/full/samples/wmt19.en-de/ancestral_064.jsonl.gz --metric comet --model_names ../models/comet/1/epoch=3-step=14660-val_kendall=0.157.ckpt,../models/comet/6/epoch=4-step=18325-val_kendall=0.157.ckpt,../models/comet/5/epoch=3-step=14660-val_kendall=0.157.ckpt,../models/comet/4/epoch=3-step=14660-val_kendall=0.157.ckpt,../models/comet/0/epoch=4-step=18325-val_kendall=0.158.ckpt,../models/comet/7/epoch=3-step=14660-val_kendall=0.156.ckpt,../models/comet/3/epoch=1-step=7330-val_kendall=0.156.ckpt,../models/comet/2/epoch=3-step=14660-val_kendall=0.156.ckpt --output ../output/full/decoded/wmt19.en-de/ancestral_064_008.jsonl
gzip --force ../output/full/decoded/wmt19.en-de/ancestral_064_008.jsonl
