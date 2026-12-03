"""EDA: which features separate confirmed AI calls from the comparison calls?"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
from sklearn.metrics import roc_auc_score


def separation_table(cf, labels):
    """Per call-level feature: medians by class, AUC (0.5 = no separation) and a rank test.
    With few positives read this as direction, not effect size."""
    y = labels.reindex(cf.index).dropna()
    rows = []
    for col in cf.columns.drop(["declared", "proxy_cue", "n_caller_turns"], errors="ignore"):
        x = cf.loc[y.index, col].astype(float)
        ok = x.notna()
        a, h = x[ok & (y == 1)], x[ok & (y == 0)]
        if len(a) < 3 or len(h) < 3:
            continue
        rows.append({"feature": col, "n_ai": len(a), "n_human": len(h),
                     "median_ai": a.median(), "median_human": h.median(),
                     "auc": roc_auc_score(y[ok], x[ok]),
                     "p_value": mannwhitneyu(a, h).pvalue})
    out = pd.DataFrame(rows)
    out["separation"] = (out["auc"] - 0.5).abs()
    return out.sort_values("separation", ascending=False).reset_index(drop=True)


def plot_top_features(cf, labels, table, path, top=9):
    y = labels.reindex(cf.index)
    feats = table["feature"].head(top).tolist()
    fig, axes = plt.subplots(3, 3, figsize=(13, 10))
    for ax, f in zip(axes.ravel(), feats):
        x = cf[f].astype(float)
        bins = np.histogram_bin_edges(x.dropna(), bins=30)
        ax.hist(x[y == 0].dropna(), bins=bins, alpha=0.6, density=True, label="human")
        ax.hist(x[y == 1].dropna(), bins=bins, alpha=0.6, density=True, label="AI")
        ax.set_title(f"{f}  (AUC {table.set_index('feature').loc[f, 'auc']:.2f})", fontsize=10)
    axes.ravel()[0].legend()
    fig.suptitle("Call-level features: confirmed AI vs comparison calls")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
