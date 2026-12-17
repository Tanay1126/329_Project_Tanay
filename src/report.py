"""Tables and charts for the results folder."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .evaluate import METRICS


CELL = 19  # header and row cells share one width so the columns line up


def _cell(mean, std):
    # A 1-trial run has no spread across trials (std is NaN), so show the mean alone.
    text = f"{mean:.3f}" if np.isnan(std) else f"{mean:.3f} ± {std:.3f}"
    return text.rjust(CELL)


def format_summary(summary):
    lines = [f"{'Model':<20}" + "".join(f"{m:>{CELL}}" for m in METRICS)]
    for model, r in summary.iterrows():
        lines.append(f"{model:<20}" + "".join(_cell(r[f"{m}_mean"], r[f"{m}_std"]) for m in METRICS))
    return "\n".join(lines)


def plot_summary(summary, path):
    models = list(summary.index)
    metrics = list(METRICS)
    x = np.arange(len(metrics))
    w = 0.8 / len(models)
    fig, ax = plt.subplots(figsize=(10, 5))
    for i, m in enumerate(models):
        ax.bar(x + i * w - 0.4 + w / 2, [summary.loc[m, f"{k}_mean"] for k in metrics], w,
               yerr=[summary.loc[m, f"{k}_std"] for k in metrics], capsize=2, label=m)
    ax.set_xticks(x, [k.upper().replace("_", "-") for k in metrics])
    ax.set_ylim(0, 1)
    ax.set_ylabel("Score (mean ± std over trials)")
    ax.set_title("At-risk prediction at the course halfway point")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_feature_importance(names, importances, path, top=15):
    order = np.argsort(importances)[::-1][:top][::-1]
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh([names[i] for i in order], importances[order])
    ax.set_title(f"Top {top} features (Random Forest importance)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
