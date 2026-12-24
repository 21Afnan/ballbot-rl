#!/bin/bash
# Final check of the claim "drives in any direction": the six final robots, other three directions, same fresh terrains.
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1
for s in 0 1 2 3 4 5; do for g in 0 180 270; do echo "--agent own_s$s --goal $g"; done; done |
  xargs -P "${JOBS:-3}" -L 1 "${PYTHON:-python}" -m ballbot.evaluate --episodes 20 --first-terrain 6000
