#!/bin/bash

mkdir -p ../output/full/decoded/samsum
../venv/bin/python3.11 decode.py --hypotheses ../output/full/samples/samsum/epsilon_064.jsonl.gz --pseudo_references ../output/full/samples/samsum/ancestral_008.jsonl.gz --metric bertscore --model_names ../models/mnli/4/microsoft/deberta-large-mnli,../models/mnli/3/microsoft/deberta-large-mnli,../models/mnli/0/microsoft/deberta-large-mnli,../models/mnli/2/microsoft/deberta-large-mnli --output ../output/full/decoded/samsum/ancestral_008_004.jsonl
gzip --force ../output/full/decoded/samsum/ancestral_008_004.jsonl
