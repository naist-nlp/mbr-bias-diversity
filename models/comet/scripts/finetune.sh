#!/bin/bash -eu

IDX=${1}

../../venv/bin/comet-train \
    --cfg configs/models/regression_model.yaml \
    --seed_everything ${IDX}
