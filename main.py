from pathlib import Path
import time
import numpy as np
from scipy.stats import wilcoxon
from keyboard_opt import (
    coords,
    cost,
    faq_2opt,
    ga,
    get_d,
    gilmore_lawler,
    hessian_eigs,
    is_valid_permutation,
    letters,
    sa,
)

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)

f = np.loadtxt(DATA_DIR / "f_matrix.csv", delimiter=",")
d = get_d(coords) / 2.0  # 1 key-width = 2 coordinate units
total_bigrams = f.sum()
qwerty = np.arange(26)
n_runs = 20
n_pop = 200
max_evals = 100000
eval_grid = np.arange(200, max_evals + 1, 200)

log_lines = []


def log(msg=""):
    print(msg)
    log_lines.append(msg)


def step_curve(eval_hist, cost_hist, grid):
    idx = np.clip(np.searchsorted(eval_hist, grid, side="right") - 1, 0, len(cost_hist) - 1)
    return cost_hist[idx]


def format_layout(p):
    slot_letter = {p[i]: letters[i] for i in range(26)}
    rows = []
    for y in [5, 3, 1]:
        row = sorted((k for k in range(26) if coords[k, 1] == y), key=lambda k: coords[k, 0])
        rows.append(" " * ((5 - y) // 2) + " ".join(slot_letter[k] for k in row))
    return "\n".join(rows)


def layout_from_rows(row_strings):
    p = np.full(26, -1)
    for y, row_letters in zip([5, 3, 1], row_strings):
        slots = sorted((k for k in range(26) if coords[k, 1] == y), key=lambda k: coords[k, 0])
        for slot, ch in zip(slots, row_letters):
            p[letters.index(ch)] = slot
    assert is_valid_permutation(p), "Invalid layout string"
    return p


def eval_physical_layout(row_map):
    c_arr = np.zeros((26, 2))
    for y, pairs in row_map.items():
        for x, ch in pairs:
            c_arr[letters.index(ch)] = [x, y]
    return float(np.sum(f * (get_d(c_arr) / 2.0)))


c_qwerty = cost(qwerty, f, d)
log(f"QWERTY cost (key-widths): {c_qwerty:.2f}  ({c_qwerty / total_bigrams:.4f} key-widths/bigram)")

c_dvorak = eval_physical_layout({
    5: list(zip([7, 9, 11, 13, 15, 17, 19], "PYFGCRL")),
    3: list(zip([2, 4, 6, 8, 10, 12, 14, 16, 18, 20], "AOEUIDHTNS")),
    1: list(zip([5, 7, 9, 11, 13, 15, 17, 19, 21], "QJKXBMWVZ")),
})
c_colemak = eval_physical_layout({
    5: list(zip([1, 3, 5, 7, 9, 11, 13, 15, 17], "QWFPGJLUY")),
    3: list(zip([2, 4, 6, 8, 10, 12, 14, 16, 18, 20], "ARSTDHNEIO")),
    1: list(zip([3, 5, 7, 9, 11, 13, 15], "ZXCVBKM")),
})
log(
    f"Dvorak physical layout (key-widths): {c_dvorak:.2f}  ({c_dvorak / total_bigrams:.4f} key-widths/bigram)  "
    f"improvement vs QWERTY (%): {100 * (1 - c_dvorak / c_qwerty):+.2f}"
)
log(
    f"Colemak physical layout (key-widths): {c_colemak:.2f}  ({c_colemak / total_bigrams:.4f} key-widths/bigram)  "
    f"improvement vs QWERTY (%): {100 * (1 - c_colemak / c_qwerty):+.2f}"
)

p_ok = layout_from_rows(["PZGBTKURVN", "HYCISELWJ", "QADXOFM"])
c_ok = cost(p_ok, f, d)
log(
    f"Onsorodi & Korhan layout (key-widths): {c_ok:.2f}  ({c_ok / total_bigrams:.4f} key-widths/bigram)  "
    f"improvement vs QWERTY (%): {100 * (1 - c_ok / c_qwerty):.2f}"
)

p_qq = layout_from_rows(["QWDRTUYLKP", "ZASEHNIOM", "XFVCGBJ"])
c_qq = cost(p_qq, f, d)
log(
    f"Quasi-QWERTY layout (key-widths): {c_qq:.2f}  ({c_qq / total_bigrams:.4f} key-widths/bigram)  "
    f"improvement vs QWERTY (%): {100 * (1 - c_qq / c_qwerty):.2f}"
)

rng = np.random.default_rng(0)
rand = np.array([cost(rng.permutation(26), f, d) for _ in range(10000)])
log(f"random layouts mean: {rand.mean():.2f}  min: {rand.min():.2f}")
log(f"fraction of random layouts better than QWERTY: {np.mean(rand < c_qwerty):.4f}")

e = hessian_eigs(f, d)
log(f"Hessian eigenvalues  positive: {np.sum(e > 1e-9)}  negative: {np.sum(e < -1e-9)}")

lb = gilmore_lawler(f, d)
log(f"Gilmore-Lawler bound: {lb:.2f}  ({lb / total_bigrams:.4f} key-widths/bigram)")
t = time.time()
p_ref, c_ref = faq_2opt(f, d, 30)
assert is_valid_permutation(p_ref), "FAQ + 2-opt returned invalid permutation"
log(f"FAQ + 2-opt best of 30: {c_ref:.2f}  ({c_ref / total_bigrams:.4f} key-widths/bigram)  time: {time.time() - t:.4f} s")


def run(method, **kw):
    costs, curves, ps, times = [], [], [], []
    for s in range(n_runs):
        t0 = time.time()
        p, c, (ev, ch) = method(f, d, max_evals=max_evals, seed=s, **kw)
        times.append(time.time() - t0)
        assert is_valid_permutation(p), f"Invalid permutation on seed {s}"
        costs.append(c)
        curves.append(step_curve(ev, ch, eval_grid))
        ps.append(p)
    costs = np.array(costs)
    log(
        f"mean: {costs.mean():.2f} ± {costs.std():.2f}  median: {np.median(costs):.2f}  "
        f"best: {costs.min():.2f}  worst: {costs.max():.2f}"
    )
    log(
        f"mean/bigram (key-widths): {costs.mean() / total_bigrams:.4f}  "
        f"best/bigram: {costs.min() / total_bigrams:.4f}"
    )
    log(
        f"improvement vs QWERTY (%): mean {100 * (1 - costs.mean() / c_qwerty):.2f}  "
        f"best {100 * (1 - costs.min() / c_qwerty):.2f}"
    )
    log(f"gap to lower bound (%): best {100 * (costs.min() / lb - 1):.2f}")
    log(f"avg time (s): {np.mean(times):.4f}")
    return costs, np.array(curves), np.array(ps)


configs = [
    ("GA (OX)", ga, {"n_pop": n_pop, "crossover": "ox", "pc": 0.6, "pm": 0.8, "k": 5}),
    ("GA (no crossover)", ga, {"n_pop": n_pop, "pc": 0.0, "pm": 0.8, "k": 5}),
    ("GA (CX)", ga, {"n_pop": n_pop, "crossover": "cx", "pc": 0.6, "pm": 0.8, "k": 5}),
    ("GA (PMX)", ga, {"n_pop": n_pop, "crossover": "pmx", "pc": 0.6, "pm": 0.8, "k": 5}),
    ("GA (CX tuned)", ga, {"n_pop": n_pop, "crossover": "cx", "pc": 0.9, "pm": 0.8, "k": 5}),
    ("SA", sa, {"L": 200}),
]

results = {}
for name, method, kw in configs:
    log(f"\n{name}")
    results[name] = run(method, **kw)

log(f"\nConstraint check: all {len(configs) * n_runs} returned layouts verified valid permutations (0 violations)")

all_c = np.concatenate([results[name][0] for name, _, _ in configs])
all_p = np.vstack([results[name][2] for name, _, _ in configs])
best_c = all_c.min()
best_p = all_p[np.argmin(all_c)]
log(
    f"\nbest layout: {best_c:.2f} ({best_c / total_bigrams:.4f} key-widths/bigram)  "
    f"improvement vs QWERTY (%): {100 * (1 - best_c / c_qwerty):.2f}"
)
log(format_layout(best_p))

for name, _, _ in configs:
    c_arr = results[name][0]
    log(f"{name} runs within 0.1% of best: {np.sum(c_arr <= 1.001 * best_c)} / {n_runs}")

sa_c = results["SA"][0]
for ga_name in ["GA (OX)", "GA (PMX)", "GA (CX tuned)"]:
    stat, p_val = wilcoxon(sa_c, results[ga_name][0], alternative="less")
    log(f"Wilcoxon paired test (SA < {ga_name}, n={n_runs}): W={stat:.1f}, p={p_val:.6g}")

np.savez(
    RESULTS_DIR / "run_data.npz",
    eval_grid=eval_grid,
    c_qwerty=c_qwerty,
    c_ref=c_ref,
    best_c=best_c,
    best_p=best_p,
    total_bigrams=total_bigrams,
    names=np.array([name for name, _, _ in configs]),
    final_costs=np.array([results[name][0] for name, _, _ in configs]),
    curves=np.array([results[name][1] for name, _, _ in configs]),
    final_perms=np.array([results[name][2] for name, _, _ in configs]),
)
(RESULTS_DIR / "results.txt").write_text("\n".join(log_lines) + "\n")
