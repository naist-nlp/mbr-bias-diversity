#!/bin/bash -eu

TYPES=("full" "1000")
DATASETS=("mscoco-ft" "nocaps" "samsum" "wmt19.en-de" "wmt19.en-ru" "xsum")
SAMPLES=("beam_" "epsilon_" "ancestral_")
SIZES=("004" "008" "016" "032" "064")
MODELS=(1 2 4 8)
SUFFIXES=("001" "002" "004" "008")

for TYPE in ${TYPES[@]}; do
    for DATASET in ${DATASETS[@]}; do
        for SIZE in ${SIZES[@]}; do
            ITER1=0
            for MODEL in ${MODELS[@]}; do
                for SAMPLE in ${SAMPLES[@]}; do
                    OUTPUT_DIR="../output/${TYPE}/decoded/${DATASET}"
                    OUTPUT_FILE="${OUTPUT_DIR}/${SAMPLE}${SIZE}_${SUFFIXES[${ITER1}]}.jsonl"
                    echo ${OUTPUT_FILE}
                    SCRIPT_DIR="./mbrs/jobs/${TYPE}/${DATASET}"
                    SCRIPT_FILE="${SCRIPT_DIR}/${SAMPLE}${SIZE}_${SUFFIXES[${ITER1}]}.sh"
                    echo ${SCRIPT_FILE}
                    mkdir -p ${SCRIPT_DIR}
                    HYPE_FILE="../output/${TYPE}/samples/${DATASET}/epsilon_064.jsonl.gz"
                    REF_FILE="../output/${TYPE}/samples/${DATASET}/${SAMPLE}${SIZE}.jsonl.gz"
                    echo "#!/bin/bash" > ${SCRIPT_FILE}
                    echo "" >> ${SCRIPT_FILE}
                    echo "mkdir -p ${OUTPUT_DIR}" >> ${SCRIPT_FILE}
                    if [[ ${DATASET} =~ "wmt19" ]]
                    then
                        MODEL_NAMES=`./venv/bin/python3.11 ./scripts/comet_median_idx.py --input_dir ./models/comet --num_models 8 --augment_size ${MODEL}`
                        echo "../venv/bin/python3.11 decode.py --hypotheses ${HYPE_FILE} --pseudo_references ${REF_FILE} --metric comet --model_names ${MODEL_NAMES} --output ${OUTPUT_FILE}" >> ${SCRIPT_FILE}
                    else
                        MODEL_NAMES=`./venv/bin/python3.11 ./scripts/bertscore_median_idx.py --input_dir ./models/mnli/ --model_name microsoft/deberta-large-mnli --num_models 8 --augment_size ${MODEL}`
                        echo "../venv/bin/python3.11 decode.py --hypotheses ${HYPE_FILE} --pseudo_references ${REF_FILE} --metric bertscore --model_names ${MODEL_NAMES} --output ${OUTPUT_FILE}" >> ${SCRIPT_FILE}
                    fi
                    echo "gzip --force ${OUTPUT_FILE}" >> ${SCRIPT_FILE}
                done
                ITER1=$(expr $ITER1 + 1)
            done
        done
    done
done
