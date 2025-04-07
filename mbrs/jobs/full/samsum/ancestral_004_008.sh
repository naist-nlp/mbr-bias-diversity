#!/bin/bash

mkdir -p ../output/full/decoded/samsum
../venv/bin/python3.11 decode.py --hypotheses ../output/full/samples/samsum/epsilon_064.jsonl.gz --pseudo_references ../output/full/samples/samsum/ancestral_004.jsonl.gz --metric bertscore --model_names ../models/mnli/3/microsoft/deberta-large-mnli,../models/mnli/4/microsoft/deberta-large-mnli,../models/mnli/0/microsoft/deberta-large-mnli,../models/mnli/2/microsoft/deberta-large-mnli,../models/mnli/7/microsoft/deberta-large-mnli,../models/mnli/5/microsoft/deberta-large-mnli,../models/mnli/1/microsoft/deberta-large-mnli,../models/mnli/6/microsoft/deberta-large-mnli --output ../output/full/decoded/samsum/ancestral_004_008.jsonl
gzip --force ../output/full/decoded/samsum/ancestral_004_008.jsonl
