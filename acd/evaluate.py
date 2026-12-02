"""Pitch numbers and plots from a score trace (call_id, k, label, score)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .aggregate import decide


def decisions(trace, upper=4.0, lower=-4.0):
    rows = []
    for cid, g in trace.sort_values("k").groupby("call_id"):
        d, k = decide(g["score"].to_numpy(), upper, lower)
        rows.append({"call_id": cid, "label": g["label"].iloc[0], "decision": d, "decided_at_turn": k + 1})
    return pd.DataFrame(rows)


def metrics(dec, prevalence=None):
    """false_alarm_rate: share of human calls flagged AI. catch_rate: share of AI calls flagged.
    flag_precision is computed at the label set's own AI share unless `prevalence` (the real
    share of calls that are AI) is given; the label set is usually far richer in AI than
    production, so pass the real prevalence before quoting it."""
    h, a = dec[dec["label"] == 0], dec[dec["label"] == 1]
    far, catch = (h["decision"] == "ai").mean(), (a["decision"] == "ai").mean()
    prev = len(a) / len(dec) if prevalence is None else prevalence
    flagged = prev * catch + (1 - prev) * far
    return {
        "n_human": len(h), "n_ai": len(a),
        "false_alarm_rate": far, "catch_rate": catch,
        "flag_precision": prev * catch / flagged if flagged else np.nan,
        "prevalence_used": prev,
        "undecided_share": (dec["decision"] == "undecided").mean(),
        "median_turns_to_flag_ai": a.loc[a["decision"] == "ai", "decided_at_turn"].median(),
    }


def plot_traces(trace, path, upper=4.0, lower=-4.0, n=15, seed=0):
    rng = np.random.default_rng(seed)
    fig, ax = plt.subplots(figsize=(9, 5))
    for lab, color, name in [(0, "tab:blue", "human"), (1, "tab:red", "AI")]:
        ids = trace.loc[trace["label"] == lab, "call_id"].unique()
        for j, cid in enumerate(rng.choice(ids, min(n, len(ids)), replace=False)):
            g = trace[trace["call_id"] == cid].sort_values("k")
            ax.plot(g["k"] + 1, g["score"], color=color, alpha=0.5, label=name if j == 0 else None)
    ax.axhline(upper, ls="--", color="gray"); ax.axhline(lower, ls="--", color="gray")
    ax.set_xlabel("caller turn"); ax.set_ylabel("accumulated score (higher = AI)")
    ax.set_title("Score by turn; dashed lines are the decision thresholds"); ax.legend()
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)
