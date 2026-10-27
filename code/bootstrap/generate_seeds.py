"""Generate the 1000 per-iteration bootstrap seeds (config/seeds.json).

The shipped config/seeds.json was produced by this script; rerunning it
reproduces the same file.

    python code/bootstrap/generate_seeds.py
"""

import json
from pathlib import Path

import numpy as np

N = 1000
MASTER_SEED = 42

rng = np.random.default_rng(MASTER_SEED)
seeds = rng.integers(0, 2**31, size=N).tolist()

out = Path(__file__).resolve().parents[2] / 'config' / 'seeds.json'
out.parent.mkdir(exist_ok=True)
with open(out, 'w') as f:
    json.dump(seeds, f)

print(f"Wrote {N} seeds → {out}")
