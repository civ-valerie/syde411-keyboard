from pathlib import Path
import re
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy.stats import wilcoxon
from keyboard_opt import coords, cost, get_d, is_valid_permutation, letters

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"
FIGURES_DIR.mkdir(exist_ok=True)

f = np.loadtxt(DATA_DIR / "f_matrix.csv", delimiter=",")
total_bigrams = float(f.sum())
letter_freq = f.sum(axis=1) + f.sum(axis=0)
top10 = set(np.argsort(letter_freq)[::-1][:10])

run_data = np.load(RESULTS_DIR / "run_data.npz", allow_pickle=False)
eval_grid = run_data["eval_grid"] / 1000.0
c_qwerty = float(run_data["c_qwerty"])
c_ref = float(run_data["c_ref"])
best_c = float(run_data["best_c"])
best_p = run_data["best_p"]
names = list(run_data["names"])
final_costs = run_data["final_costs"]
curves = run_data["curves"]
idx_by_name = {name: i for i, name in enumerate(names)}

analysis_data = np.load(RESULTS_DIR / "analysis_data.npz", allow_pickle=False)
local_costs = analysis_data["local_costs"]
c_2opt_q = float(analysis_data["c_2opt_q"])
sa_rand_c = analysis_data["sa_rand_c"]
sa_qwerty_c = analysis_data["sa_qwerty_c"]
ga_rand_c = analysis_data["ga_rand_c"]
ga_qwerty_c = analysis_data["ga_qwerty_c"]
distinct_layouts = int(analysis_data["distinct_layouts"]) if "distinct_layouts" in analysis_data else len(local_costs)


def plot_ga_heatmap():
    row_keys = [
        ("none", 0.0, "No crossover (pc=0.0)"),
        ("ox", 0.6, "OX (pc=0.6)"),
        ("ox", 0.9, "OX (pc=0.9)"),
        ("pmx", 0.6, "PMX (pc=0.6)"),
        ("pmx", 0.9, "PMX (pc=0.9)"),
        ("cx", 0.6, "CX (pc=0.6)"),
        ("cx", 0.9, "CX (pc=0.9)"),
    ]
    col_keys = [
        (0.5, 3, "pm=0.5, k=3"),
        (0.5, 5, "pm=0.5, k=5"),
        (0.8, 3, "pm=0.8, k=3"),
        (0.8, 5, "pm=0.8, k=5"),
    ]
    records = {}
    pat = re.compile(r"crossover=(\w+)\s+pc=([\d.]+)\s+pm=([\d.]+)\s+k=(\d+)\s+mean=([\d.]+)\s+best=([\d.]+)")
    for line in (RESULTS_DIR / "tune_results.txt").read_text().splitlines():
        m = pat.search(line)
        if m:
            cr, pc, pm, k, mean_c, best_c_val = m.groups()
            records[(cr, float(pc), float(pm), int(k))] = (float(mean_c), float(best_c_val))

    mean_grid = np.zeros((len(row_keys), len(col_keys)))
    best_grid = np.zeros((len(row_keys), len(col_keys)))
    for r, (cr, pc, _) in enumerate(row_keys):
        for c, (pm, k, _) in enumerate(col_keys):
            m_val, b_val = records[(cr, pc, pm, k)]
            mean_grid[r, c] = m_val / total_bigrams
            best_grid[r, c] = b_val / total_bigrams

    plt.rcParams.update({"font.size": 10.5})
    fig, ax = plt.subplots(figsize=(7.6, 5.4))
    im = ax.imshow(mean_grid, cmap="YlGnBu_r", aspect="auto")
    cbar = fig.colorbar(im, ax=ax, pad=0.03)
    cbar.set_label("Mean travel distance (key-widths / bigram)", fontsize=10.5)

    ax.set_xticks(range(len(col_keys)))
    ax.set_xticklabels([lbl for _, _, lbl in col_keys], fontsize=10)
    ax.set_yticks(range(len(row_keys)))
    ax.set_yticklabels([lbl for _, _, lbl in row_keys], fontsize=10)
    ax.set_xlabel("Mutation rate (pm) and tournament size (k)", fontsize=11, labelpad=8)
    ax.set_ylabel("Crossover operator and rate (pc)", fontsize=11, labelpad=8)
    ax.set_title("GA Hyperparameter Design Space (5 seeds, 100k evals each)", fontsize=12.5, fontweight="bold", pad=12)

    mid = (mean_grid.min() + mean_grid.max()) / 2.0
    best_rc = np.unravel_index(np.argmin(mean_grid), mean_grid.shape)
    for r in range(len(row_keys)):
        for c in range(len(col_keys)):
            val, bval = mean_grid[r, c], best_grid[r, c]
            txt_col = "white" if val < mid else "#111111"
            ax.text(c, r - 0.10, f"{val:.3f}", ha="center", va="center", fontsize=10.5, fontweight="bold", color=txt_col)
            ax.text(c, r + 0.21, f"best {bval:.3f}", ha="center", va="center", fontsize=8, color=txt_col, alpha=0.92)
            if (r, c) == best_rc:
                ax.add_patch(mpatches.Rectangle((c - 0.48, r - 0.48), 0.96, 0.96, fill=False, edgecolor="#e74c3c", linewidth=2.4))
    for sep in [0.5, 2.5, 4.5]:
        ax.axhline(sep, color="white", linewidth=2.0)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "ga_param_heatmap.png", dpi=240)
    plt.close(fig)


def plot_convergence():
    _, p_sa_tuned = wilcoxon(final_costs[idx_by_name["SA"]], final_costs[idx_by_name["GA (CX tuned)"]], alternative="less")
    plt.rcParams.update({"font.size": 11, "axes.edgecolor": "#444444", "axes.linewidth": 0.9})
    fig, ax = plt.subplots(figsize=(7.2, 4.8))

    styles = [
        ("GA (OX)", "#7f7f7f", "--", 1.7),
        ("GA (no crossover)", "#444444", ":", 1.7),
        ("GA (PMX)", "#e67e22", "-", 1.9),
        ("GA (CX tuned)", "#8e44ad", "-.", 2.1),
        ("SA", "#1f77b4", "-", 2.5),
    ]
    for name, col, ls, lw in styles:
        h = curves[idx_by_name[name]] / total_bigrams
        ax.plot(eval_grid, np.median(h, axis=0), color=col, ls=ls, lw=lw, label=name)
        if name in ("SA", "GA (CX tuned)"):
            q25, q75 = np.percentile(h, [25, 75], axis=0)
            ax.fill_between(eval_grid, q25, q75, color=col, alpha=0.14)

    ax.axhline(c_qwerty / total_bigrams, color="#c0392b", ls="--", lw=1.6, label=f"QWERTY ({c_qwerty / total_bigrams:.2f})")
    ax.axhline(c_ref / total_bigrams, color="#111111", ls=":", lw=1.5, label=f"FAQ + 2-opt ({c_ref / total_bigrams:.2f})")
    ax.set_xlabel("Unique function evaluations (thousands)", fontsize=12)
    ax.set_ylabel("Mean travel distance (key-widths / bigram)", fontsize=12)
    ax.set_title("Convergence across 20 runs (median & IQR)", fontsize=13, fontweight="bold", pad=10)
    ax.set_xlim(0, 100)
    ax.set_ylim(1.88, 3.42)
    ax.grid(alpha=0.25, linewidth=0.6)
    ax.legend(loc="upper right", bbox_to_anchor=(0.99, 0.90), fontsize=8.8, ncol=2, frameon=True, framealpha=0.95)

    axins = ax.inset_axes([0.38, 0.21, 0.59, 0.39])
    for name, col, ls, lw in styles:
        h = curves[idx_by_name[name]] / total_bigrams
        axins.plot(eval_grid, np.median(h, axis=0), color=col, ls=ls, lw=lw)
    axins.axhline(c_ref / total_bigrams, color="#111111", ls=":", lw=1.3)
    axins.set_xlim(50, 100)
    axins.set_ylim(1.918, 1.962)
    axins.set_title(f"Zoom: 50k–100k evals (SA vs GA-CX tuned: p={p_sa_tuned:.4f})", fontsize=8.8, pad=4)
    axins.tick_params(labelsize=8.5)
    axins.grid(alpha=0.25, linewidth=0.5)
    ax.indicate_inset_zoom(axins, edgecolor="#555555", alpha=0.6)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "slide_convergence.png", dpi=240)
    plt.close(fig)


def layout_from_rows(row_strings):
    p = np.full(26, -1)
    for y, row_letters in zip([5, 3, 1], row_strings):
        slots = sorted((k for k in range(26) if coords[k, 1] == y), key=lambda k: coords[k, 0])
        for slot, ch in zip(slots, row_letters):
            p[letters.index(ch)] = slot
    assert is_valid_permutation(p)
    return p


def plot_layout_comparison():
    d = get_d(coords) / 2.0
    qwerty = np.arange(26)
    p_ok = layout_from_rows(["PZGBTKURVN", "HYCISELWJ", "QADXOFM"])
    p_qq = layout_from_rows(["QWDRTUYLKP", "ZASEHNIOM", "XFVCGBJ"])

    layouts = [
        ("QWERTY (Baseline)", qwerty),
        ("Onsorodi & Korhan [1]", p_ok),
        ("Quasi-QWERTY [8]", p_qq),
        ("Our Optimized (SA / Tuned CX-GA)", best_p),
    ]

    fig, axs = plt.subplots(2, 2, figsize=(11.2, 5.6))
    for ax, (label, p) in zip(axs.ravel(), layouts):
        c_val = cost(p, f, d)
        red = 100.0 * (1.0 - c_val / c_qwerty)
        mean_disp = float(np.mean([d[i, p[i]] for i in range(26)]))
        for i in range(26):
            x0, y0 = coords[p[i]]
            is_top = i in top10
            ax.add_patch(
                mpatches.FancyBboxPatch(
                    (x0 - 0.85, y0 - 0.85),
                    1.7,
                    1.7,
                    boxstyle="round,pad=0.05,rounding_size=0.18",
                    facecolor="#d6eaf8" if is_top else "#f8f9f9",
                    edgecolor="#1f77b4" if is_top else "#555555",
                    linewidth=1.5 if is_top else 0.9,
                )
            )
            ax.text(
                x0,
                y0,
                letters[i],
                ha="center",
                va="center",
                fontsize=10.5,
                fontweight="bold" if is_top else "normal",
                color="#0b3c5d" if is_top else "#222222",
            )
        ax.set_xlim(-0.5, 20.5)
        ax.set_ylim(-0.3, 6.3)
        ax.set_aspect("equal")
        ax.axis("off")
        if red == 0.0:
            sub = f"{c_val / total_bigrams:.2f} kw/bigram | avg shift: 0.00 kw"
        else:
            sub = f"{c_val / total_bigrams:.2f} kw/bigram (-{red:.1f}%) | avg shift: {mean_disp:.2f} kw"
        ax.set_title(f"{label}\n{sub}", fontsize=10.5, fontweight="bold", pad=6)

    legend_patch = mpatches.Patch(
        facecolor="#d6eaf8",
        edgecolor="#1f77b4",
        linewidth=1.4,
        label="Top 10 most frequent letters (E, A, I, R, T, O, N, S, L, C; 75.4% of letter occurrences)",
    )
    fig.legend(handles=[legend_patch], loc="lower center", frameon=False, fontsize=9.8)
    plt.tight_layout(rect=[0, 0.06, 1, 1], h_pad=1.2, w_pad=0.8)
    plt.savefig(FIGURES_DIR / "layout_comparison.png", dpi=240)
    plt.close(fig)


def plot_final_costs():
    plt.rcParams.update({"font.size": 10.5})
    fig, ax = plt.subplots(figsize=(7.8, 4.5))
    all_runs = [final_costs[i] / total_bigrams for i in range(len(names))]
    bp = ax.boxplot(all_runs, tick_labels=names, patch_artist=True, widths=0.55)
    box_colors = ["#d5d8dc", "#aeb6bf", "#a9dfbf", "#f5cba7", "#d2b4de", "#85c1e9"]
    for patch, col in zip(bp["boxes"], box_colors):
        patch.set_facecolor(col)
        patch.set_alpha(0.85)
    for med in bp["medians"]:
        med.set_color("#1b2631")
        med.set_linewidth(1.8)
    ax.axhline(c_ref / total_bigrams, color="#111111", ls=":", lw=1.6, label=f"FAQ + 2-opt best ({c_ref / total_bigrams:.3f})")
    ax.set_ylabel("Final mean distance per bigram (key-widths)", fontsize=11)
    ax.set_title("Final Cost Distribution Across 20 Test Runs (100k Evals Each)", fontsize=12, fontweight="bold", pad=10)
    ax.tick_params(axis="x", rotation=15, labelsize=10)
    ax.grid(axis="y", alpha=0.25, linewidth=0.6)
    ax.legend(fontsize=9.5, loc="upper right", frameon=True)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "final_costs.png", dpi=240)
    plt.close(fig)


def plot_multimodality():
    plt.rcParams.update({"font.size": 10.5})
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.hist(local_costs / total_bigrams, bins=18, color="#5dade2", edgecolor="#1b4f72", alpha=0.82)
    ax.axvline(c_2opt_q / total_bigrams, color="#c0392b", ls="--", lw=1.8, label=f"2-opt from QWERTY ({c_2opt_q / total_bigrams:.3f})")
    ax.axvline(c_ref / total_bigrams, color="#111111", ls=":", lw=1.6, label=f"FAQ + 2-opt best ({c_ref / total_bigrams:.3f})")
    ax.axvline(best_c / total_bigrams, color="#1e8449", ls="-", lw=2.0, label=f"SA best ({best_c / total_bigrams:.3f})")
    ax.set_xlabel("2-opt local minimum cost (key-widths / bigram)", fontsize=11)
    ax.set_ylabel("Count (out of 100 random starts)", fontsize=11)
    ax.set_title(f"Multimodality: {distinct_layouts} Distinct 2-opt Local Minima from 100 Random Starts", fontsize=11.5, fontweight="bold", pad=10)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=9.2, frameon=True)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "multimodality.png", dpi=240)
    plt.close(fig)


def plot_initial_guess():
    plt.rcParams.update({"font.size": 10.5})
    fig, ax = plt.subplots(figsize=(7.6, 4.5))
    groups = [
        ("2-opt\n(Random, n=100)", local_costs / total_bigrams),
        ("GA (CX tuned)\nRandom pop", ga_rand_c / total_bigrams),
        ("GA (CX tuned)\nQWERTY pop", ga_qwerty_c / total_bigrams),
        ("SA\nRandom start", sa_rand_c / total_bigrams),
        ("SA\nQWERTY start", sa_qwerty_c / total_bigrams),
    ]
    bp = ax.boxplot([g[1] for g in groups], tick_labels=[g[0] for g in groups], patch_artist=True, widths=0.55)
    colors = ["#aed6f1", "#d2b4de", "#a569bd", "#85c1e9", "#2e86c1"]
    for patch, col in zip(bp["boxes"], colors):
        patch.set_facecolor(col)
        patch.set_alpha(0.78)
    ax.scatter([1], [c_2opt_q / total_bigrams], color="#c0392b", marker="D", s=55, zorder=5, label=f"2-opt from QWERTY ({c_2opt_q / total_bigrams:.3f})")
    ax.axhline(best_c / total_bigrams, color="#1e8449", ls="--", lw=1.3, label=f"Best overall SA ({best_c / total_bigrams:.3f})")
    ax.set_ylabel("Final mean distance per bigram (key-widths)", fontsize=11)
    ax.set_title("Effect of Initial Guess on Local Search, Tuned GA, and SA", fontsize=12, fontweight="bold", pad=10)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=9, loc="upper right", frameon=True)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "initial_guess.png", dpi=240)
    plt.close(fig)


if __name__ == "__main__":
    plot_ga_heatmap()
    plot_convergence()
    plot_layout_comparison()
    plot_final_costs()
    plot_multimodality()
    plot_initial_guess()
    print("Generated all 6 report figures in figures/")
