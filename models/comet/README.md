
./scripts/download.sh

../../venv/bin/comet-train --cfg configs/0/models/regression_model.yaml --seed_everything 0
../../venv/bin/comet-train --cfg configs/1/models/regression_model.yaml --seed_everything 1
../../venv/bin/comet-train --cfg configs/2/models/regression_model.yaml --seed_everything 2
../../venv/bin/comet-train --cfg configs/3/models/regression_model.yaml --seed_everything 3
../../venv/bin/comet-train --cfg configs/4/models/regression_model.yaml --seed_everything 4
../../venv/bin/comet-train --cfg configs/5/models/regression_model.yaml --seed_everything 5
../../venv/bin/comet-train --cfg configs/6/models/regression_model.yaml --seed_everything 6
../../venv/bin/comet-train --cfg configs/7/models/regression_model.yaml --seed_everything 7
