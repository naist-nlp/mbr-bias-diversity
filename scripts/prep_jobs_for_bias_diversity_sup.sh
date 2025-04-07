#!/bin/bash -eu

#TYPES=("full" "1000")
TYPES=("1000")
DATASETS=("mscoco-ft" "nocaps" "samsum" "wmt19.en-de" "wmt19.en-ru" "xsum")
METRICS=("bertscore" "bertscore" "bertscore" "comet" "comet" "bertscore")
MODELS=("microsoft/deberta-large-mnli" "microsoft/deberta-large-mnli" "microsoft/deberta-large-mnli" "Unbabel/wmt22-comet-da" "Unbabel/wmt22-comet-da" "microsoft/deberta-large-mnli")
SIZES=("004" "008" "016" "032" "064")
HYPS=("beam_" "nucleus_" "ancestral_" "topk_")
SAMPLES=("beam_" "nucleus_" "ancestral_" "topk_" "epsilon_")

for TYPE in ${TYPES[@]}; do
    ITER1=0
    for DATASET in ${DATASETS[@]}; do
        for HYP in ${HYPS[@]}; do
            for SAMPLE in ${SAMPLES[@]}; do
                for SIZE in ${SIZES[@]}; do
                    OUTPUT_DIR="../output/${TYPE}/decoded/${DATASET}"
                    OUTPUT_FILE="${OUTPUT_DIR}/${HYP}${SAMPLE}${SIZE}.jsonl"
                    echo ${OUTPUT_FILE}
                    SCRIPT_DIR="./mbrs/jobs/${TYPE}/${DATASET}"
                    SCRIPT_FILE="${SCRIPT_DIR}/${HYP}${SAMPLE}${SIZE}.sh"
                    echo ${SCRIPT_FILE}
                    mkdir -p ${SCRIPT_DIR}
                    HYP_FILE="../output/${TYPE}/samples/${DATASET}/${HYP}064.jsonl.gz"
                    REF_FILE="../output/${TYPE}/samples/${DATASET}/${SAMPLE}${SIZE}.jsonl.gz"
                    METRIC=${METRICS[${ITER1}]}
                    MODEL=${MODELS[${ITER1}]}
                    echo "#!/bin/bash" > ${SCRIPT_FILE}
                    echo "" >> ${SCRIPT_FILE}
                    echo "mkdir -p ${OUTPUT_DIR}" >> ${SCRIPT_FILE}
                    echo "../venv/bin/python3.11 decode.py --hypotheses ${HYP_FILE} --pseudo_references ${REF_FILE} --metric ${METRIC} --model_names ${MODEL} --output ${OUTPUT_FILE}" >> ${SCRIPT_FILE}
                    echo "gzip --force ${OUTPUT_FILE}" >> ${SCRIPT_FILE}
                done
            done
        done
        ITER1=$(expr $ITER1 + 1)
    done
done
