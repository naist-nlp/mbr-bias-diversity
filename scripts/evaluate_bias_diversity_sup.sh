#!/bin/bash -eu

#TYPES=("full" "1000")
TYPES=("1000")
HYPS=("beam_" "nucleus_" "ancestral_" "topk_")
PREFIXES=("beam_" "nucleus_" "ancestral_" "topk_" "epsilon_")
SIZES=("004" "008" "016" "032" "064")

DATASETS=("mscoco-ft" "nocaps" "samsum" "xsum" "wmt19.en-de" "wmt19.en-ru")
SCRIPTS=("captioning.py" "captioning.py" "summarization.py" "summarization.py" "mt.py" "mt.py")

for TYPE in ${TYPES[@]}; do
    for PREFIX in ${PREFIXES[@]}; do
        for HYP in ${HYPS[@]}; do
            ITER1=0
            for DATASET in ${DATASETS[@]}; do
                for SIZE in ${SIZES[@]}; do
                    INPUT_FILE="./output/${TYPE}/decoded/${DATASET}/${HYP}${PREFIX}${SIZE}.jsonl.gz"
                    echo ${INPUT_FILE}
                    OUTPUT_DIR="./output/${TYPE}/results/${DATASET}"
                    mkdir -p ${OUTPUT_DIR}
                    OUTPUT_FILE="${OUTPUT_DIR}/${HYP}${PREFIX}${SIZE}.jsonl"
                    echo ${OUTPUT_FILE}
                    ./venv/bin/python3.11 ./scripts/evaluate/${SCRIPTS[${ITER1}]} --input=${INPUT_FILE} --output=${OUTPUT_FILE}
                done
                ITER1=$(expr $ITER1 + 1)
            done
        done
    done
done
