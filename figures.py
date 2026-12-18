"""Regenerate the success rates and the Conover-Holm groupings in section 5.2."""
from itertools import combinations
import pandas as pd
import scikit_posthocs as sp
from scipy.stats import friedmanchisquare
from matplotlib.figure import Figure
from inputs import save

LABELS = {"Naive": "Naive RAG", "DOCRAG": "DOCRAG", "Context": "Context-Level DOCRAG",
          "Entity": "Entity-Level DOCRAG", "Both": "Both-Level DOCRAG", "Fusion": "Entity-Level RAG Fusion"}


def groups(names, p):
    maximal = []
    for size in range(len(names), 1, -1):
        for subset in combinations(names, size):
            if any(set(subset) <= set(group) for group in maximal):
                continue
            if all(p.loc[i, j] > .05 for i, j in combinations(subset, 2)):
                maximal.append(subset)
    return maximal


def plot(path, rates, sets, name, limits, ticks):
    fig = Figure(figsize=(8.0, 2.85))
    ax = fig.add_axes([.29, .13, .43, .73])
    ax.set_xlim(*limits)
    ax.set_ylim(-.5, 5.5)
    ax.set_xticks(ticks, [f"{v:.2f}" for v in ticks])
    ax.tick_params(axis="both", length=0, labelsize=9, pad=6, colors="#213750")
    ax.set_yticks(range(6), [LABELS[m] for m in rates.index])
    ax.spines[:].set_visible(False)
    ax.grid(axis="x", color="#dce4ec", linewidth=.7)
    for i, rate in enumerate(rates):
        ax.plot(limits, [i, i], color="#e5ebf1", linewidth=.7, zorder=0)
        ax.scatter(rate, i, s=40, color="#006c70", zorder=3)
        ax.text(1.13, i, f"{rate:.3f}", ha="right", va="center", transform=ax.get_yaxis_transform(),
                fontsize=10, color="#17365a", clip_on=False)
    for col, group in enumerate(sets):
        rows = [rates.index.get_loc(m) for m in group]
        ax.plot([1.32 + .115*col]*len(rows), rows, marker="o", markersize=4, color="#293b57",
                lw=1.6, transform=ax.get_yaxis_transform(), clip_on=False)
    for x, label in ((0, name), (1.24, "Groups")):
        ax.text(x, 1.06, label, fontsize=10, weight="bold", color="#17365a", transform=ax.transAxes)
    fig.savefig(path, metadata={"CreationDate": None, "ModDate": None})


def generate(out):
    summaries = []
    for metric, file, title, limits, ticks in [
        ("recall", "fig-08-complete-recall.pdf", "Complete recall", (.86, 1), [.86,.90,.94,.98,1]),
        ("execution", "fig-09-execution-accuracy.pdf", "Execution accuracy", (.72,.83), [.72,.74,.76,.78,.80,.82])
    ]:
        df = pd.read_csv(out / f"paired_{metric}.csv").set_index(["split", "idx"], verify_integrity=True)
        if df.shape != (1810, 6) or not df.isin([0, 1]).all().all():
            raise ValueError(f"Invalid paired matrix for {metric}")
        test = friedmanchisquare(*df.to_numpy().T)
        p = sp.posthoc_conover_friedman(df.reset_index(drop=True), p_adjust="holm")
        rates = df.mean().sort_values()
        cliques = groups(rates.index, p)
        summaries.append([metric, len(df), 5, test.statistic, test.pvalue])
        p.to_csv(out / f"conover_holm_{metric}.csv", index_label="pipeline", lineterminator="\n")
        save(out / f"rates_{metric}.csv", "pipeline successes n rate groups",
             ([m, df[m].sum(), len(df), rates[m], " ".join(str(i) for i, g in enumerate(cliques, 1) if m in g)]
              for m in rates.index))
        plot(out / file, rates, cliques, title, limits, ticks)
    save(out / "friedman.csv", "metric queries df statistic p", summaries)
