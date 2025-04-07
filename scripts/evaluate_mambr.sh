#!/bin/bash -eu

TYPES=("full" "1000")
PREFIXES=("epsilon_" "beam_" "ancestral_")
SIZES=("004" "008" "016" "032" "064")
SUFFIXES=("_001" "_002" "_004" "_008")

DATASETS=("mscoco-ft" "nocaps" "samsum" "xsum" "wmt19.en-de" "wmt19.en-ru")
SCRIPTS=("captioning.py" "captioning.py" "summarization.py" "summarization.py" "mt.py" "mt.py")

for TYPE in ${TYPES[@]}; do
    ITER1=0
    for DATASET in ${DATASETS[@]}; do
        for SIZE in ${SIZES[@]}; do
            for PREFIX in ${PREFIXES[@]}; do
                for SUFFIX in ${SUFFIXES[@]}; do
                    INPUT_FILE="./output/${TYPE}/decoded/${DATASET}/${PREFIX}${SIZE}${SUFFIX}.jsonl.gz"
                    echo ${INPUT_FILE}
                    OUTPUT_DIR="./output/${TYPE}/results/${DATASET}"
                    mkdir -p ${OUTPUT_DIR}
                    OUTPUT_FILE="${OUTPUT_DIR}/${PREFIX}${SIZE}${SUFFIX}.jsonl"
                    echo ${OUTPUT_FILE}
                    ./venv/bin/python3.11 ./scripts/evaluate/${SCRIPTS[${ITER1}]} --input=${INPUT_FILE} --output=${OUTPUT_FILE}
                done
            done
        done
        ITER1=$(expr $ITER1 + 1)
    done
done
