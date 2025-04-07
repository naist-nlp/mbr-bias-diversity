#!/bin/bash

TYPES=("1000" "full")
DATASETS=("mscoco-ft" "nocaps" "samsum" "wmt19.en-de" "wmt19.en-ru" "xsum")
DIRS=("mscoco-ft/blip2-flan-t5-xl-coco" "nocaps/blip2-flan-t5-xl" "samsum/bart-large-cnn-samsum" "wmt19.en-de/wmt19-en-de" "wmt19.en-ru/wmt19-en-ru" "xsum/bart-large-xsum")
SIZES=("004" "008" "016" "032" "064")
SAMPLES=("beam-" "eps-0.00_topk-00_topp-0.90_" "eps-0.00_topk-00_topp-1.00_" "eps-0.00_topk-10_topp-1.00_" "eps-0.02_topk-00_topp-1.00_")
PREFIXIES=("beam_" "nucleus_" "ancestral_" "topk_" "epsilon_")

for TYPE in ${TYPES[@]}; do
    ITER1=0
    for DATASET in ${DATASETS[@]}; do
        ITER2=0
        for SAMPLE in ${SAMPLES[@]}; do
            for SIZE in ${SIZES[@]}; do
                INPUT_DIR="./model-based-mbr/samples/${TYPE}/${DIRS[${ITER1}]}/${SAMPLE}${SIZE}"
                echo ${INPUT_DIR}
                mkdir -p "./output/${TYPE}/samples/${DATASET}"
                OUTPUT_FILE="./output/${TYPE}/samples/${DATASET}/${PREFIXIES[${ITER2}]}${SIZE}.jsonl"
                echo ${OUTPUT_FILE}
                ./venv/bin/python3.11 ./scripts/conv2json.py --input_dir=${INPUT_DIR} --output=${OUTPUT_FILE}
            gzip --force ${OUTPUT_FILE}
            done
            ITER2=$(expr $ITER2 + 1)
        done
        ITER1=$(expr $ITER1 + 1)
    done
done
