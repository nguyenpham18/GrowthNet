#!/bin/sh
# Does growth matter when the embryo has no direct sensory -> motor synapses?
# 3 seeds x (parent regularisation on / off). About 35 minutes on 9 workers.
cd "$(dirname "$0")" || exit 1
mkdir -p runs/lineage
: > runs/lineage/study-results.txt
for seed in 1 2 3; do
  for pull in 0.5 0.0; do
    echo "=== seed $seed, parent pull $pull ==="
    "${PYTHON:-python}" -u lunar_lander.py train --no-reflex-arcs --parent-pull $pull --seed $seed --label "grow-pull$pull-s$seed" \
      --popsize 200 --episodes 4 --generations 250 --minutes 6 --workers 9 --print-every 5 2>&1 | tee "runs/lineage/study-pull$pull-s$seed.log"
    echo "pull=$pull seed=$seed: $(grep -E 'Champion on|Traceback|Error' "runs/lineage/study-pull$pull-s$seed.log" | tail -1)" >> runs/lineage/study-results.txt
  done
done
echo STUDY_DONE >> runs/lineage/study-results.txt
cat runs/lineage/study-results.txt
