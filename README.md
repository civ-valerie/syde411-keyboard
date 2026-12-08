# SYDE 411: Accessible Keyboard Layout Optimization (Group 11)

This project optimizes the 26-letter **Windows On-Screen Keyboard** for users who type with joysticks, single pointers, or other assistive input devices. Because single-pointer typing moves sequentially from one key to the next, placing commonly paired letters closer together reduces pointer travel distance, effort, and fatigue.

**Group 11 (University of Waterloo, SYDE 411):** Kevin Fan, Valerie Stoica, Lauren Smillie, and Zoey-Qixuan Yang.

---

## Problem & Notation Overview

We model keyboard design as a **Quadratic Assignment Problem (QAP)** assigning the 26 English letters (`A`–`Z`) to 26 fixed key positions (arranged in three staggered rows of 10, 9, and 7 keys):

* **Letter-pair frequency matrix (`f`, stored in `data/f_matrix.csv`):** A `26 × 26` matrix where entry $f_{ij}$ is the number of times letter $i$ (row, `A=0` … `Z=25`) is followed immediately by letter $j$ (column) across the 3,000 most common English words (32,624 total bigrams, sourced from Table B of Onsorodi & Korhan, 2020).
* **Key coordinates (`coords`) & distance matrix (`d`):** `coords` holds the $(x, y)$ center coordinates of all 26 keys on the staggered Windows On-Screen Keyboard (indexed so slot `k` matches letter `k` on QWERTY). Because adjacent keys are 2 grid units apart, `d = get_d(coords) / 2.0` gives the `26 × 26` straight-line (Euclidean) distance matrix in **physical key-widths**.
* **Layout permutation (`p`):** A candidate keyboard is stored as a length-26 permutation `p`, where `p[i]` is the key slot assigned to letter `i`. Storing layouts as permutations automatically enforces all assignment constraints (one letter per key, one key per letter, no duplicates or missing letters). Under this indexing, `np.arange(26)` represents the **QWERTY** layout.
* **Objective function (`cost(p, f, d)`):**
  $$F(p) = \sum_{i=0}^{25} \sum_{j=0}^{25} f_{ij}\, d_{p_i,\, p_j}$$
  This measures total frequency-weighted pointer travel distance in **key-widths**. Dividing by `f.sum() = 32,624` gives the **mean travel distance per letter pair (key-widths/bigram)**. For example, QWERTY averages `3.2445` key-widths/bigram compared to `1.9137` on our best optimized layout (`-41.02%`).

---

## Algorithms & Diagnostics Implemented

All optimization and analysis routines live in [`keyboard_opt.py`](keyboard_opt.py):

* **Genetic Algorithm (`ga`):** Evolves a population of 200 layouts using elitism (top 2 kept unchanged), tournament selection (best of `k` random candidates), two-letter swap mutation (`pm`), and four permutation-safe crossover modes (`pc`):
  * **No crossover (`pc=0`):** Mutation-only baseline.
  * **Order Crossover (`ox`):** Copies a contiguous slice of letters from parent `a` and fills remaining slots in parent `b`'s order.
  * **Partially Mapped Crossover (`pmx`):** Copies a slice from parent `a` and resolves duplicate slots via a position mapping between both parents.
  * **Cycle Crossover (`cx`):** Alternates closed loops of matching positions between both parents so every letter keeps its exact slot from either parent.
* **Simulated Annealing (`sa`):** Improves one layout at a time via random two-letter swaps. Better swaps are always accepted; worse swaps are accepted with probability $\exp(-\Delta F / T)$ to escape local minima. Initial temperature $T_0$ is auto-calibrated from 200 trial swaps to accept ~80% of worsening swaps and cooled geometrically ($\alpha \approx 0.986$ every 200 swaps) down to $0.1\%$ of $T_0$.
* **Greedy Pairwise-Swap Local Search (`two_opt_steepest`):** Checks all $\binom{26}{2} = 325$ possible two-letter swaps per step and applies the best improving swap until no pairwise swap improves the layout (used to quantify multimodality and verify `2-opt` local optimality).
* **External Benchmarks & Mathematical Checks:**
  * `faq_2opt`: SciPy's Fast Approximate QAP continuous relaxation (`faq`) followed by `2-opt` polishing over 30 random restarts.
  * `gilmore_lawler`: Computes the Gilmore–Lawler lower bound (a guaranteed mathematical cost floor obtained by relaxing pairwise dependencies into a linear assignment problem).
  * `hessian_eigs`: Computes the 676 eigenvalues of the relaxed objective's Hessian $H = (f + f^T) \otimes d$ (`290` positive and `386` negative, confirming an indefinite, non-convex problem).

---

## Repository Structure

```text
syde411-keyboard/
├── keyboard_opt.py       # Core optimization algorithms, bounds, and 2-opt diagnostics
├── make_f.py             # Parses data/pone.0226611.s001.docx (Table B) into data/f_matrix.csv
├── tune_ga.py            # Grid search over 28 GA parameter combos on tuning seeds 100–104
├── main.py               # Main 20-seed test benchmark (seeds 0–19) comparing GA variants & SA
├── report_analyses.py    # 100-start 2-opt multimodality study & QWERTY vs. random initial-guess tests
├── make_figures.py       # Generates all 6 report PNG figures into figures/
├── requirements.txt      # Python package dependencies
├── data/
│   ├── f_matrix.csv              # 26×26 English bigram frequency matrix (f)
│   └── pone.0226611.s001.docx    # Supplementary appendix from Onsorodi & Korhan (2020)
├── results/
│   ├── results.txt               # Full numerical summary from main.py
│   ├── tune_results.txt          # 28-configuration GA tuning output from tune_ga.py
│   ├── analysis_results.txt      # Multimodality and initial-guess test output
│   ├── run_data.npz              # Saved NumPy arrays from main.py (costs, curves, permutations)
│   └── analysis_data.npz         # Saved NumPy arrays from report_analyses.py
└── figures/
    ├── ga_param_heatmap.png      # GA parameter tuning heatmap (28 configs × 5 seeds)
    ├── final_costs.png           # Boxplots of final test costs across 20 runs
    ├── slide_layout.png          # QWERTY vs. best optimized layout (top-10 letters shaded)
    ├── multimodality.png         # Histogram of 100 distinct 2-opt local minima
    ├── slide_convergence.png     # Convergence curves (median & IQR) with 50k–100k zoom inset
    └── initial_guess.png         # Initial-guess sensitivity across 2-opt, tuned GA, and SA
```

---

## Setup & Usage

Install dependencies (Python 3.10+ recommended):

```bash
pip install -r requirements.txt
```

Run the pipeline from the repository root:

```bash
# 1. (Optional) Regenerate data/f_matrix.csv from the supplementary Word file
python3 make_f.py

# 2. Run the GA hyperparameter grid search on seeds 100–104 (~5 min)
python3 tune_ga.py

# 3. Run the main 20-seed benchmark on seeds 0–19 (~3.5 min)
python3 main.py

# 4. Run multimodality and initial-guess sensitivity analyses (~1.5 min)
python3 report_analyses.py

# 5. Regenerate all 6 report figures into figures/ (< 2 s, uses saved results/*.npz)
python3 make_figures.py
```

---

## Summary of Key Results

All metaheuristics were evaluated on **20 shared test seeds (`0`–`19`)** using an equal budget of **100,000 unique layout evaluations** per run:

| Method | Mean ± Std (key-widths) | Best (key-widths / bigram) | Best Reduction vs. QWERTY | Avg. Runtime |
| --- | --- | --- | --- | --- |
| QWERTY (baseline) | 105,847.67 | 105,847.67 (3.2445) | — | — |
| Gilmore–Lawler Lower Bound | 46,649.58 | 46,649.58 (1.4299) | — | — |
| FAQ + 2-opt (best of 30) | — | 62,737.43 (1.9230) | 40.73% | 0.15 s (total) |
| GA (OX, `pc=0.6`) | 63,640.59 ± 511.14 | 62,785.36 (1.9245) | 40.68% | 2.32 s |
| GA (no crossover, `pc=0.0`) | 63,470.22 ± 560.87 | 62,803.37 (1.9251) | 40.67% | 1.57 s |
| GA (CX, `pc=0.6`) | 63,268.65 ± 459.00 | 62,795.97 (1.9248) | 40.67% | 2.44 s |
| GA (PMX, `pc=0.6`) | 63,263.71 ± 374.59 | 62,511.98 (1.9161) | 40.94% | 2.38 s |
| GA (CX tuned, `pc=0.9`) | 63,070.29 ± 432.23 | **62,432.10 (1.9137)** | **41.02%** | 2.69 s |
| **Simulated Annealing (SA)** | **62,878.47 ± 286.36** | **62,432.10 (1.9137)** | **41.02%** | **1.06 s** |

**Best layout found** (independently reached by both SA and tuned CX-GA; 1.9137 key-widths/bigram, `-41.02%` vs. QWERTY):

```text
J B Y L A T S H W Z
 Q F P R E I C V K
  X M U O N D G
```

---

## References

* A. H. H. Onsorodi and O. Korhan, "Application of a Genetic Algorithm to the Keyboard Layout Problem," *PLOS ONE*, vol. 15, no. 1, p. e0226611, Jan. 2020.
* Y. Li, L. Chen, and R. S. Goonetilleke, "A Heuristic-Based Approach to Optimize Keyboard Design for Single-Finger Keying Applications," *International Journal of Industrial Ergonomics*, vol. 36, no. 8, pp. 695–704, Aug. 2006.
