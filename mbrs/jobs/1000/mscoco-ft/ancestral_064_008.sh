#!/bin/bash

mkdir -p ../output/1000/decoded/mscoco-ft
../venv/bin/python3.11 decode.py --hypotheses ../output/1000/samples/mscoco-ft/epsilon_064.jsonl.gz --pseudo_references ../output/1000/samples/mscoco-ft/ancestral_064.jsonl.gz --metric bertscore --model_names ../models/mnli/3/microsoft/deberta-large-mnli,../models/mnli/4/microsoft/deberta-large-mnli,../models/mnli/0/microsoft/deberta-large-mnli,../models/mnli/2/microsoft/deberta-large-mnli,../models/mnli/7/microsoft/deberta-large-mnli,../models/mnli/5/microsoft/deberta-large-mnli,../models/mnli/1/microsoft/deberta-large-mnli,../models/mnli/6/microsoft/deberta-large-mnli --output ../output/1000/decoded/mscoco-ft/ancestral_064_008.jsonl
gzip --force ../output/1000/decoded/mscoco-ft/ancestral_064_008.jsonl
