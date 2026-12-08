from pathlib import Path
import numpy as np
from keyboard_opt import coords, ga, get_d

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)

f = np.loadtxt(DATA_DIR / "f_matrix.csv", delimiter=",")
d = get_d(coords) / 2.0  # convert grid units to key-widths (1 key pitch = 2 units)

lines = []

# Evaluate mutation-only baseline (pc=0) and crossover operators on separate tuning seeds 100..104
for pm in [0.5, 0.8]:
    for k in [3, 5]:
        res = [ga(f, d, pc=0.0, pm=pm, k=k, seed=s)[1] for s in range(100, 105)]
        line = f"crossover=none pc=0.0 pm={pm} k={k} mean={np.mean(res):.2f} best={np.min(res):.2f}"
        print(line)
        lines.append(line)

for crossover in ["ox", "pmx", "cx"]:
    for pc in [0.6, 0.9]:
        for pm in [0.5, 0.8]:
            for k in [3, 5]:
                res = [ga(f, d, pc=pc, pm=pm, k=k, crossover=crossover, seed=s)[1] for s in range(100, 105)]
                line = f"crossover={crossover} pc={pc} pm={pm} k={k} mean={np.mean(res):.2f} best={np.min(res):.2f}"
                print(line)
                lines.append(line)

(RESULTS_DIR / "tune_results.txt").write_text("\n".join(lines) + "\n")
