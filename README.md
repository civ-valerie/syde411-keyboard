# syde411-keyboard

Code, data, and figures for SYDE 411 Group 11 (Kevin Fan, Valerie Stoica, Lauren Smillie, Zoey-Qixuan Yang).

The goal of this project is to optimize the 26-letter layout of the Windows On-Screen Keyboard for people typing with a single pointer, joystick, or other assistive input device. Instead of two hands typing in parallel, a single pointer moves sequentially from key to key, so putting commonly paired letters next to each other cuts down total travel distance.

## Data and notation

We treat the keyboard layout as a Quadratic Assignment Problem (QAP) assigning A-Z onto 26 fixed key slots (three staggered rows of 10, 9, and 7 keys):

- `f` (`data/f_matrix.csv`): 26x26 English bigram (letter-pair) frequency matrix extracted from Table B of Onsorodi and Korhan (2020). Entry `f[i, j]` is how many times letter `i` (row, `A=0` to `Z=25`) is followed immediately by letter `j` (column) across the 3,000 most common English words (32,624 bigrams total, including 1,057 double letters with zero travel).
- `coords` and `d` (`keyboard_opt.py`): `coords` stores the `(x, y)` center coordinates of all 26 keys on the staggered Windows On-Screen Keyboard, indexed so slot `k` matches letter `k` on QWERTY. Adjacent keys are 2 grid units apart, so `d = get_d(coords) / 2.0` gives the 26x26 Euclidean distance matrix in physical key-widths.
- `p`: A length-26 permutation where `p[i]` is the key slot assigned to letter `i`. Using permutations enforces all assignment constraints automatically (one letter per key, one key per letter). Under this indexing, `np.arange(26)` is QWERTY.
- `cost(p, f, d)`: Computes `sum(f[i, j] * d[p[i], p[j]])`, the total weighted pointer travel in key-widths. Dividing by `32,624` gives average key-widths per bigram (e.g., `3.2445` on QWERTY vs. `1.9137` on our best layout).

## What each file does

- `keyboard_opt.py`: Core implementations of the genetic algorithm (`ga` with no crossover, `ox`, `pmx`, and `cx`), simulated annealing (`sa` with auto-calibrated starting temperature for ~80% initial uphill acceptance and geometric cooling), steepest-descent `2-opt` local search, SciPy's `faq_2opt` benchmark, the Gilmore-Lawler lower bound, and relaxed Hessian eigenvalues (`290` positive, `386` negative).
- `make_f.py`: Reads Table B from `data/pone.0226611.s001.docx`, transposes it so rows are the first letter and columns are the second, and writes `data/f_matrix.csv`.
- `tune_ga.py`: Sweeps 28 GA parameter combinations (`crossover`, `pc`, `pm`, `k`) across five separate tuning seeds (`100` to `104`) and saves `results/tune_results.txt`.
- `main.py`: Evaluates baselines (QWERTY, Dvorak, Colemak, Onsorodi & Korhan, Quasi-QWERTY, 10,000 random layouts, Gilmore-Lawler bound, and 30 restarts of SciPy `FAQ + 2-opt`) and runs 20 paired test seeds (`0` to `19`) for all GA variants and SA at 100,000 unique evaluations per run. Saves `results/results.txt` and `results/run_data.npz`.
- `report_analyses.py`: Runs 100 random starts of steepest-descent `2-opt` to count distinct local minima, checks `2-opt` local optimality of final solutions, and tests QWERTY vs. random initial guesses for `2-opt`, tuned GA, and SA. Saves `results/analysis_results.txt` and `results/analysis_data.npz`.
- `make_figures.py`: Generates all six report plots in `figures/` from the saved `.npz` and `.txt` outputs (`ga_param_heatmap.png`, `final_costs.png`, `layout_comparison.png`, `multimodality.png`, `slide_convergence.png`, `initial_guess.png`).

## Setup and running

```bash
pip install -r requirements.txt
```

```bash
python3 make_f.py           # optional: regenerate data/f_matrix.csv from the docx appendix
python3 tune_ga.py          # GA parameter sweep on seeds 100-104 (~5 min)
python3 main.py             # main 20-seed benchmark (~3.5 min)
python3 report_analyses.py  # multimodality + initial-guess checks (~1.5 min)
python3 make_figures.py     # regenerate all 6 figures in figures/ (< 2 s)
```

## Results summary

All metaheuristic runs used 20 shared test seeds (`0` to `19`) and 100,000 unique evaluations per run. Dvorak and Colemak were scored on their actual US physical key coordinates on the Windows On-Screen Keyboard (including the right-hand punctuation slots where those layouts place letters such as S, O, and Z). Both score worse than QWERTY for single-pointer typing because they split vowels and common consonants onto opposite sides of the home row to encourage two-hand alternation.

Onsorodi & Korhan [1] and Quasi-QWERTY [5] use the same 26 QWERTY letter slots, allowing a direct same-metric comparison. Quasi-QWERTY keeps every key within 1.80 key-widths of QWERTY (`0.97` average shift) for learnability and still cuts travel by 20.54%. Removing that proximity constraint lets our SA and tuned CX-GA runs reach a 41.02% reduction (36.28% shorter than Onsorodi & Korhan and 25.77% shorter than Quasi-QWERTY).

| Method | Mean +/- Std (key-widths) | Best (kw/bigram) | Best vs. QWERTY | Avg. Time |
| --- | --- | --- | --- | --- |
| Dvorak (physical layout) [2] | 140,181.35 | 140,181.35 (4.2969) | -32.44% | - |
| Colemak (physical layout) [3] | 120,835.48 | 120,835.48 (3.7039) | -14.16% | - |
| QWERTY (baseline) | 105,847.67 | 105,847.67 (3.2445) | - | - |
| Onsorodi & Korhan layout [1] | 97,982.37 | 97,982.37 (3.0034) | +7.43% | - |
| Quasi-QWERTY layout [5] | 84,111.33 | 84,111.33 (2.5782) | +20.54% | - |
| Gilmore-Lawler lower bound | 46,649.58 | 46,649.58 (1.4299) | - | - |
| FAQ + 2-opt (best of 30) | - | 62,737.43 (1.9230) | +40.73% | 0.15 s (total) |
| GA (OX, `pc=0.6`) | 63,640.59 +/- 511.14 | 62,785.36 (1.9245) | +40.68% | 2.32 s |
| GA (no crossover, `pc=0.0`) | 63,470.22 +/- 560.87 | 62,803.37 (1.9251) | +40.67% | 1.57 s |
| GA (CX, `pc=0.6`) | 63,268.65 +/- 459.00 | 62,795.97 (1.9248) | +40.67% | 2.44 s |
| GA (PMX, `pc=0.6`) | 63,263.71 +/- 374.59 | 62,511.98 (1.9161) | +40.94% | 2.38 s |
| GA (CX tuned, `pc=0.9`) | 63,070.29 +/- 432.23 | 62,432.10 (1.9137) | +41.02% | 2.69 s |
| Simulated Annealing (SA) | 62,878.47 +/- 286.36 | 62,432.10 (1.9137) | +41.02% | 1.06 s |

Best layout found (reached independently by both SA and tuned CX-GA, 1.9137 key-widths/bigram):

```text
J B Y L A T S H W Z
 Q F P R E I C V K
  X M U O N D G
```

## References

1. A. H. H. Onsorodi and O. Korhan, "Application of a Genetic Algorithm to the Keyboard Layout Problem," PLOS ONE, vol. 15, no. 1, p. e0226611, 2020.
2. A. Dvorak and W. L. Dealey, "Typewriter keyboard," U.S. Patent 2,040,248, 1936.
3. S. Coleman, "Colemak keyboard layout," 2006. https://colemak.com/
4. Y. Li, L. Chen, and R. S. Goonetilleke, "A Heuristic-Based Approach to Optimize Keyboard Design for Single-Finger Keying Applications," International Journal of Industrial Ergonomics, vol. 36, no. 8, pp. 695-704, 2006.
5. X. Bi, B. A. Smith, and S. Zhai, "Quasi-Qwerty soft keyboard optimization," Proc. CHI '10, pp. 283-286, 2010.
