#!/bin/bash -eu

IDX=${1}
ROOT=${PWD}
TASK_NAME=mnli

cd ${ROOT}/transformers/examples/pytorch/text-classification

${ROOT}/venv/bin/python3.11 run_glue.py \
    --model_name_or_path microsoft/deberta-large \
    --task_name ${TASK_NAME} \
    --do_train \
    --seed ${IDX} \
    --data_seed ${IDX} \
    --max_seq_length 448 \
    --per_device_train_batch_size 16 \
    --per_device_eval_batch_size 16 \
    --gradient_accumulation_steps 4 \
    --learning_rate 8e-6 \
    --warmup_steps 500 \
    --eval_steps 1000 \
    --logging_steps 1000 \
    --save_steps 1000 \
    --num_train_epochs 2 \
    --evaluation_strategy "steps" \
    --save_strategy "steps" \
    --save_total_limit 2 \
    --load_best_model_at_end \
    --output_dir ${ROOT}/models/${TASK_NAME}/${IDX}/microsoft/deberta-large-mnli \
    --overwrite_output_dir \
    --fp16
