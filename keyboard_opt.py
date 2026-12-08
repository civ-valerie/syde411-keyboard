import numpy as np
from scipy.optimize import quadratic_assignment, linear_sum_assignment

letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

# centroids from Lauren's d_matrix.py, slot k is where letter k is on QWERTY
coords = np.array([
    [2, 3], [11, 1], [7, 1], [6, 3], [5, 5], [8, 3], [10, 3], [12, 3], [15, 5],
    [14, 3], [16, 3], [18, 3], [15, 1], [13, 1], [17, 5], [19, 5], [1, 5],
    [7, 5], [4, 3], [9, 5], [13, 5], [9, 1], [3, 5], [5, 1], [11, 5], [3, 1]
])


def get_d(coords):
    d = np.zeros((26, 26))
    for i in range(26):
        for j in range(26):
            d[i, j] = np.linalg.norm(coords[i] - coords[j])
    return d


def is_valid_permutation(p):
    return len(p) == 26 and np.array_equal(np.sort(p), np.arange(26))


def cost(p, f, d):
    # p[i] = slot of letter i
    return np.sum(f * d[np.ix_(p, p)])


def swap_delta(p, i, j, S, d):
    # Exact change in cost(p, f, d) when swapping p[i] and p[j], where S = f + f.T
    u, v = p[i], p[j]
    delta = np.dot(S[i] - S[j], d[v, p] - d[u, p])
    delta -= (S[i, i] - S[j, i]) * d[v, u]
    delta += (S[i, j] - S[j, j]) * d[v, u]
    return float(delta)


def two_opt_steepest(p_init, f, d):
    p = p_init.copy()
    S = f + f.T
    n = len(p)
    n_swaps = 0
    while True:
        best_delta = -1e-9
        best_pair = None
        for i in range(n):
            for j in range(i + 1, n):
                delta = swap_delta(p, i, j, S, d)
                if delta < best_delta:
                    best_delta = delta
                    best_pair = (i, j)
        if best_pair is None:
            break
        i, j = best_pair
        p[i], p[j] = p[j], p[i]
        n_swaps += 1
    return p, float(cost(p, f, d)), n_swaps


def is_two_opt_local_min(p, f, d):
    S = f + f.T
    n = len(p)
    improving = 0
    min_delta = np.inf
    for i in range(n):
        for j in range(i + 1, n):
            delta = swap_delta(p, i, j, S, d)
            if delta < -1e-9:
                improving += 1
            if delta < min_delta:
                min_delta = delta
    return improving == 0, improving, float(min_delta)


def swap(p, rng):
    q = p.copy()
    i, j = rng.choice(len(p), 2, replace=False)
    q[i], q[j] = q[j], q[i]
    return q


# GA
def tournament_idx(costs, k, rng):
    idx = rng.choice(len(costs), k, replace=False)
    return int(idx[np.argmin(costs[idx])])


def ox(a, b, rng):
    n = len(a)
    i, j = np.sort(rng.choice(n, 2, replace=False))
    child = np.full(n, -1)
    child[i:j + 1] = a[i:j + 1]
    seg = set(a[i:j + 1])
    child[child == -1] = [g for g in b if g not in seg]
    return child


def pmx(a, b, rng):
    n = len(a)
    i, j = np.sort(rng.choice(n, 2, replace=False))
    child = np.full(n, -1)
    child[i:j + 1] = a[i:j + 1]
    seg = set(a[i:j + 1])
    pos_b = {val: idx for idx, val in enumerate(b)}
    for k in range(i, j + 1):
        val = b[k]
        if val not in seg:
            pos = k
            while i <= pos <= j:
                pos = pos_b[a[pos]]
            child[pos] = val
    mask = child == -1
    child[mask] = b[mask]
    return child


def cx(a, b, rng):
    n = len(a)
    child = np.full(n, -1)
    pos_a = {val: idx for idx, val in enumerate(a)}
    use_a = True
    for start in range(n):
        if child[start] != -1:
            continue
        idx = start
        src = a if use_a else b
        while child[idx] == -1:
            child[idx] = src[idx]
            idx = pos_a[b[idx]]
        use_a = not use_a
    return child


CROSSOVERS = {"ox": ox, "pmx": pmx, "cx": cx}


def ga(f, d, n_pop=200, max_evals=100000, pc=0.6, pm=0.8, k=5, n_elite=2, crossover="ox", seed=0, init=None, init_pop=None):
    rng = np.random.default_rng(seed)
    cross_fn = CROSSOVERS[crossover] if (crossover is not None and pc > 0) else None
    if init_pop is not None:
        pop = np.array([p.copy() for p in init_pop])
        n_pop = len(pop)
    else:
        pop = np.array([rng.permutation(26) for _ in range(n_pop)])
        if init is not None:
            pop[0] = init
    costs = np.array([cost(p, f, d) for p in pop])
    evals = n_pop
    best_idx = np.argmin(costs)
    best_p = pop[best_idx].copy()
    best_c = costs[best_idx]
    eval_hist = [evals]
    cost_hist = [best_c]

    while evals < max_evals:
        order = np.argsort(costs)
        new_pop = [pop[i].copy() for i in order[:n_elite]]
        new_costs = [costs[i] for i in order[:n_elite]]

        while len(new_pop) < n_pop and evals < max_evals:
            win_a = tournament_idx(costs, k, rng)
            a = pop[win_a]
            crossed = cross_fn is not None and rng.random() < pc
            if crossed:
                b = pop[tournament_idx(costs, k, rng)]
                c = cross_fn(a, b, rng)
            else:
                c = a.copy()
            mutated = rng.random() < pm
            if mutated:
                c = swap(c, rng)

            if crossed or mutated:
                c_cost = cost(c, f, d)
                evals += 1
            else:
                c_cost = costs[win_a]
            new_pop.append(c)
            new_costs.append(c_cost)

        pop = np.array(new_pop)
        costs = np.array(new_costs)
        gen_best = np.argmin(costs)
        if costs[gen_best] < best_c:
            best_c = costs[gen_best]
            best_p = pop[gen_best].copy()
        eval_hist.append(evals)
        cost_hist.append(best_c)

    return best_p, best_c, (np.array(eval_hist), np.array(cost_hist))


# SA
def sa(f, d, max_evals=100000, L=200, seed=0, init=None):
    rng = np.random.default_rng(seed)
    p = rng.permutation(26) if init is None else init.copy()
    c = cost(p, f, d)
    evals = 1

    # starting T: accept about 80% of uphill moves
    ups = []
    for _ in range(200):
        dc = cost(swap(p, rng), f, d) - c
        evals += 1
        if dc > 0:
            ups.append(dc)
    T = -np.mean(ups) / np.log(0.8) if ups else 1.0
    n_steps = max(1, int(np.ceil((max_evals - evals) / L)))
    alpha = 0.001 ** (1 / n_steps)

    best = p.copy()
    best_c = c
    eval_hist = [evals]
    cost_hist = [best_c]
    for _ in range(n_steps):
        for _ in range(L):
            if evals >= max_evals:
                break
            q = swap(p, rng)
            cq = cost(q, f, d)
            evals += 1
            if cq < c or rng.random() < np.exp(-(cq - c) / T):
                p = q
                c = cq
                if c < best_c:
                    best = p.copy()
                    best_c = c
        eval_hist.append(evals)
        cost_hist.append(best_c)
        T = T * alpha

    return best, best_c, (np.array(eval_hist), np.array(cost_hist))


# scipy FAQ + 2-opt, used as a reference
def faq_2opt(f, d, n_restarts):
    best_p = None
    best_c = np.inf
    for s in range(n_restarts):
        r1 = quadratic_assignment(f, d, method="faq", options={"P0": "randomized", "rng": np.random.default_rng(s)})
        guess = np.column_stack((np.arange(26), r1.col_ind))
        r2 = quadratic_assignment(f, d, method="2opt", options={"partial_guess": guess, "rng": np.random.default_rng(s)})
        if r2.fun < best_c:
            best_p = r2.col_ind
            best_c = r2.fun
    return best_p, best_c


def gilmore_lawler(f, d):
    f = (f + f.T) / 2
    L = np.zeros((26, 26))
    for i in range(26):
        fi = np.sort(np.delete(f[i], i))[::-1]
        for k in range(26):
            dk = np.sort(np.delete(d[k], k))
            L[i, k] = fi @ dk
    r, c = linear_sum_assignment(L)
    return L[r, c].sum()


def hessian_eigs(f, d):
    # Hessian of the relaxed problem is kron(f + f^T, d)
    ef = np.linalg.eigvalsh(f + f.T)
    ed = np.linalg.eigvalsh(d)
    return np.outer(ef, ed).ravel()


def print_layout(p):
    slot_letter = {}
    for i in range(26):
        slot_letter[p[i]] = letters[i]
    for y in [5, 3, 1]:
        row = [k for k in range(26) if coords[k, 1] == y]
        row.sort(key=lambda k: coords[k, 0])
        print(" " * ((5 - y) // 2) + " ".join(slot_letter[k] for k in row))
