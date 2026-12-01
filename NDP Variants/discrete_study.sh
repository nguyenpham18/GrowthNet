#!/bin/sh
# Does the fully discrete Lineage NDP reach a 200 average on Lunar Lander with more time?
# 3 seeds x 15 minutes on 9 workers, about 50 minutes including the final tests.
cd "$(dirname "$0")" || exit 1
mkdir -p runs/lineage
: > runs/lineage/discrete-study-results.txt
for seed in 1 2 3; do
  echo "=== discrete, seed $seed ==="
  "${PYTHON:-python}" -u lunar_lander.py train --seed $seed --label "discrete-long-s$seed" \
    --popsize 240 --episodes 4 --generations 5000 --minutes 15 --workers 9 --print-every 10 2>&1 | tee "runs/lineage/discrete-long-s$seed.log"
  { echo "seed $seed"; grep -E 'Champion on|interneurons,|Traceback|Error' "runs/lineage/discrete-long-s$seed.log"; } >> runs/lineage/discrete-study-results.txt
done
echo STUDY_DONE >> runs/lineage/discrete-study-results.txt
cat runs/lineage/discrete-study-results.txt
