#!/bin/bash
# Second training stage, then the final test. Finished parts are skipped. Run run_all.sh first.
# Every copy of `own` is trained for another 3 million steps with little randomness and small, careful updates.
#   fast:   gamma 0.995, looks about 0.4 s ahead
#   steady: gamma 0.998, looks about 1 s ahead
# Chosen on terrains 4100 to 4139 with seeds 0 and 5. Final test: terrains 7000 to 7039, used once.
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1
P=${PYTHON:-python}
for s in 0 5 1 2 3 4; do
  [ -f results/models/fast_s$s/model.zip ] || echo "--name fast --gamma 0.995 --seed $s --start-from own_s$s"
  [ -f results/models/steady_s$s/model.zip ] || echo "--name steady --gamma 0.998 --seed $s --start-from own_s$s"
done | xargs -P "${JOBS:-3}" -L 1 "$P" -m ballbot.train --steps 3e6 --clip 0.1 --lr 1e-4 --normalize-advantage \
  --random-goal --own-frame --push 30 --std 0.3

for name in authors own_s{0..5} fast_s{0..5} steady_s{0..5}; do
  echo "$name 4000 0 90"; echo "$name 2000 20 90"; echo "$name 2000 30 90"
  case $name in fast*|steady*) for goal in 0 180 270; do echo "$name 4000 0 $goal"; done;; esac
done | while read -r name steps push goal; do
  [ -f "results/raw/eval_7000/${name}_real_False_perlin_$push.0_$goal.0_$steps.csv" ] ||
    echo "--agent $name --steps $steps --push $push --goal $goal"
done | xargs -P "${JOBS:-3}" -L 1 "$P" -m ballbot.evaluate --episodes 40 --first-terrain 7000
echo ALLDONE
