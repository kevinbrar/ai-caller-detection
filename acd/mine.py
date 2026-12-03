"""Task 1: rank unlabeled calls for review. No labels needed.

Three label-free signals per call:
- declared: a declaration phrase matched (path 1). proxy_cue: weaker "on behalf of"
  wording, which humans also use; a hint, not a declaration.
- hypothesis_score: average percentile rank of each feature in its hypothesised AI
  direction (features.SIGN). Pure first principles.
- oddness: isolation forest on call features. Finds unusual calls, which is not the
  same as AI calls; useful as a second opinion.
Send the top of this list to the LLM pre-screen (prompts/llm_prescreen.md), then to labelers.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from .features import SIGN


def rank_calls(cf, min_turns=3):
    cf = cf[cf["n_caller_turns"] >= min_turns]
    parts = []
    for f, s in SIGN.items():
        if s:
            parts.append(cf[f"{f}_mean"].rank(pct=True) if s > 0 else 1 - cf[f"{f}_mean"].rank(pct=True))
        parts.append(1 - cf[f"{f}_std"].rank(pct=True))   # sameness: low spread looks AI
    out = pd.DataFrame({"declared": cf["declared"], "proxy_cue": cf["proxy_cue"],
                        "hypothesis_score": pd.concat(parts, axis=1).mean(axis=1)})
    X = cf.drop(columns=["declared", "proxy_cue"]).astype(float)
    X = X.fillna(X.median()).fillna(0)
    out["oddness"] = -IsolationForest(n_estimators=200, random_state=0).fit(X).score_samples(X)
    return out.sort_values(["declared", "hypothesis_score"], ascending=False)


def label_batch(scores, n, flagged=None, shares=(0.65, 0.20, 0.15), seed=0):
    """Pick n calls for labelers: top-ranked, random among model-flagged, uniform random.
    scores: Series indexed by call_id (higher = more AI-like). flagged: optional bool Series.
    The uniform random stratum is what lets you estimate prevalence and misses."""
    rng = np.random.default_rng(seed)
    n_top, n_flag, n_rand = (int(round(n * s)) for s in shares)
    top = scores.sort_values(ascending=False).head(n_top).index
    rest = scores.index.difference(top)
    pool = rest.intersection(flagged[flagged].index) if flagged is not None else rest[:0]
    flag = rng.choice(pool, min(n_flag, len(pool)), replace=False) if len(pool) else []
    rest = rest.difference(flag)
    rand = rng.choice(rest, min(n - len(top) - len(flag), len(rest)), replace=False)
    out = pd.DataFrame({"call_id": list(top) + list(flag) + list(rand),
                        "stratum": ["top"] * len(top) + ["flagged_random"] * len(flag) + ["uniform_random"] * len(rand)})
    return out.sample(frac=1, random_state=seed).reset_index(drop=True)   # shuffle so labelers are blind to stratum
