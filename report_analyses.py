from pathlib import Path
import time
import numpy as np
from scipy.stats import wilcoxon
from keyboard_opt import (
    coords,
    ga,
    get_d,
    is_two_opt_local_min,
    is_valid_permutation,
    sa,
    swap,
    two_opt_steepest,
)

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)

f = np.loadtxt(DATA_DIR / "f_matrix.csv", delimiter=",")
d = get_d(coords) / 2.0  # 1 key-width = 2 coordinate units
total_bigrams = f.sum()
qwerty = np.arange(26)

data = np.load(RESULTS_DIR / "run_data.npz", allow_pickle=False)
names = list(data["names"])
final_costs = data["final_costs"]
final_perms = data["final_perms"]
c_ref = float(data["c_ref"])
best_c = float(data["best_c"])
best_p = data["best_p"]

idx_by_name = {name: i for i, name in enumerate(names)}
n_runs = final_costs.shape[1]
max_evals = 100000

log_lines = []


def log(msg=""):
    print(msg)
    log_lines.append(msg)


log("=== EXPERIMENT 2: MULTIMODALITY & LOCAL OPTIMALITY ===")
is_min, n_imp, min_delta = is_two_opt_local_min(best_p, f, d)
log(f"Best overall layout ({best_c:.2f}): 2-opt local min = {is_min}, improving swaps = {n_imp}/325, min delta = +{min_delta:.4f}")

n_local = 100
local_costs, local_perms, local_swaps = [], [], []
t0 = time.time()
for s in range(n_local):
    rng = np.random.default_rng(s)
    p_loc, c_loc, n_sw = two_opt_steepest(rng.permutation(26), f, d)
    assert is_valid_permutation(p_loc)
    ok, _, _ = is_two_opt_local_min(p_loc, f, d)
    assert ok
    local_costs.append(c_loc)
    local_perms.append(p_loc)
    local_swaps.append(n_sw)
local_costs = np.array(local_costs)
local_swaps = np.array(local_swaps)
distinct_layouts = len({tuple(p) for p in local_perms})
distinct_costs = len({round(c, 2) for c in local_costs})
log(
    f"100 random 2-opt starts ({time.time() - t0:.2f} s): "
    f"distinct layouts = {distinct_layouts}/{n_local}, distinct costs (0.01) = {distinct_costs}/{n_local}"
)
log(
    f"  mean: {local_costs.mean():.2f} ± {local_costs.std():.2f}  median: {np.median(local_costs):.2f}  "
    f"best: {local_costs.min():.2f} ({local_costs.min() / total_bigrams:.4f})  "
    f"worst: {local_costs.max():.2f} ({local_costs.max() / total_bigrams:.4f})"
)
log(f"  avg swaps to converge: {local_swaps.mean():.1f} (min {local_swaps.min()}, max {local_swaps.max()})")

log("\nFinal-solution diversity & 2-opt local optimality across main.py methods (n=20):")
for name in names:
    perms = final_perms[idx_by_name[name]]
    n_unique = len({tuple(p) for p in perms})
    min_flags, rem_swaps = [], []
    for p in perms:
        ok, n_i, _ = is_two_opt_local_min(p, f, d)
        min_flags.append(ok)
        rem_swaps.append(n_i)
    log(
        f"  {name:18s}: distinct layouts = {n_unique:2d}/{n_runs}, "
        f"2-opt local mins = {sum(min_flags):2d}/{n_runs}, "
        f"mean improving swaps left = {np.mean(rem_swaps):.2f}"
    )

log("\n=== EXPERIMENT 3: INITIAL-GUESS SENSITIVITY ===")
p_2opt_q, c_2opt_q, sw_q = two_opt_steepest(qwerty, f, d)
assert is_valid_permutation(p_2opt_q)
log(
    f"2-opt from QWERTY: cost = {c_2opt_q:.2f} ({c_2opt_q / total_bigrams:.4f} key-widths/bigram), "
    f"swaps = {sw_q} (percentile among 100 random 2-opt starts: {100 * np.mean(local_costs <= c_2opt_q):.1f}%)"
)

sa_rand_c = final_costs[idx_by_name["SA"]]
sa_qwerty_c = []
t0 = time.time()
for s in range(n_runs):
    p, c, _ = sa(f, d, max_evals=max_evals, L=200, seed=s, init=qwerty)
    assert is_valid_permutation(p)
    sa_qwerty_c.append(c)
sa_qwerty_c = np.array(sa_qwerty_c)
w_sa, p_sa = wilcoxon(sa_rand_c, sa_qwerty_c, alternative="two-sided")
log(
    f"SA (random init): mean = {sa_rand_c.mean():.2f} ± {sa_rand_c.std():.2f}, "
    f"median = {np.median(sa_rand_c):.2f}, best = {sa_rand_c.min():.2f}"
)
log(
    f"SA (QWERTY init): mean = {sa_qwerty_c.mean():.2f} ± {sa_qwerty_c.std():.2f}, "
    f"median = {np.median(sa_qwerty_c):.2f}, best = {sa_qwerty_c.min():.2f} ({time.time() - t0:.1f} s)"
)
log(f"  Wilcoxon two-sided (SA random vs QWERTY, n={n_runs}): W={w_sa:.1f}, p={p_sa:.4g}")

ga_rand_c = final_costs[idx_by_name["GA (CX tuned)"]]
ga_qwerty_c = []
t0 = time.time()
for s in range(n_runs):
    init_rng = np.random.default_rng(1000 + s)
    init_pop = [qwerty.copy()]
    for _ in range(199):
        q = qwerty.copy()
        for _ in range(int(init_rng.integers(1, 4))):
            q = swap(q, init_rng)
        init_pop.append(q)
    p, c, _ = ga(f, d, max_evals=max_evals, pc=0.9, pm=0.8, k=5, crossover="cx", seed=s, init_pop=init_pop)
    assert is_valid_permutation(p)
    ga_qwerty_c.append(c)
ga_qwerty_c = np.array(ga_qwerty_c)
w_ga, p_ga = wilcoxon(ga_rand_c, ga_qwerty_c, alternative="two-sided")
log(
    f"GA (CX tuned, random pop):          mean = {ga_rand_c.mean():.2f} ± {ga_rand_c.std():.2f}, "
    f"median = {np.median(ga_rand_c):.2f}, best = {ga_rand_c.min():.2f}"
)
log(
    f"GA (CX tuned, QWERTY-seeded pop):   mean = {ga_qwerty_c.mean():.2f} ± {ga_qwerty_c.std():.2f}, "
    f"median = {np.median(ga_qwerty_c):.2f}, best = {ga_qwerty_c.min():.2f} ({time.time() - t0:.1f} s)"
)
log(f"  Wilcoxon two-sided (GA random vs QWERTY-seeded, n={n_runs}): W={w_ga:.1f}, p={p_ga:.4g}")

np.savez(
    RESULTS_DIR / "analysis_data.npz",
    local_costs=local_costs,
    distinct_layouts=distinct_layouts,
    c_2opt_q=c_2opt_q,
    sa_rand_c=sa_rand_c,
    sa_qwerty_c=sa_qwerty_c,
    ga_rand_c=ga_rand_c,
    ga_qwerty_c=ga_qwerty_c,
    total_bigrams=total_bigrams,
    best_c=best_c,
    c_ref=c_ref,
)
(RESULTS_DIR / "analysis_results.txt").write_text("\n".join(log_lines) + "\n")
