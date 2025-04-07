#!/bin/bash

mkdir -p ../output/full/decoded/mscoco-ft
../venv/bin/python3.11 decode.py --hypotheses ../output/full/samples/mscoco-ft/epsilon_064.jsonl.gz --pseudo_references ../output/full/samples/mscoco-ft/ancestral_004.jsonl.gz --metric bertscore --model_names ../models/mnli/3/microsoft/deberta-large-mnli,../models/mnli/4/microsoft/deberta-large-mnli,../models/mnli/0/microsoft/deberta-large-mnli,../models/mnli/2/microsoft/deberta-large-mnli,../models/mnli/7/microsoft/deberta-large-mnli,../models/mnli/5/microsoft/deberta-large-mnli,../models/mnli/1/microsoft/deberta-large-mnli,../models/mnli/6/microsoft/deberta-large-mnli --output ../output/full/decoded/mscoco-ft/ancestral_004_008.jsonl
gzip --force ../output/full/decoded/mscoco-ft/ancestral_004_008.jsonl
