"""Task 2: two foundational turn-level classifiers, scored out-of-fold by call.

- per_turn: a tree model scores each caller turn alone; aggregate.py accumulates the
  evidence with decay and a cap. Explicit aggregation.
- prefix: a tree model scores running statistics over turns 0..k, so it can see
  cross-turn sameness. Its probability is the score at turn k.
Both return a trace: one row per (call, caller turn) with the score after that turn.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedGroupKFold

from .aggregate import accumulate, log_odds
from .features import TURN_FEATURES, running_features


def _oof_proba(X, y, groups, n_splits=5, seed=0):
    """Out-of-fold probabilities; every turn of a call stays in the same fold."""
    p = np.full(len(y), np.nan)
    per_call = pd.Series(y).groupby(groups).first()
    n_splits = min(n_splits, int(per_call.value_counts().min()))   # needs >= 2 calls of each class
    for tr, te in StratifiedGroupKFold(n_splits, shuffle=True, random_state=seed).split(X, y, groups):
        m = HistGradientBoostingClassifier(max_depth=3, max_iter=150, learning_rate=0.05,
                                           class_weight="balanced", random_state=seed)
        p[te] = m.fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return p


def per_turn_trace(tf, labels, decay=0.9, cap=2.0):
    tf = tf[tf["call_id"].isin(labels.index)].reset_index(drop=True)
    y = labels.reindex(tf["call_id"]).to_numpy()
    p = _oof_proba(tf[TURN_FEATURES].to_numpy(float), y, tf["call_id"].to_numpy())
    # class_weight="balanced" trains at an effective 50/50 prior, so evidence is plain log-odds.
    ev = pd.Series(log_odds(p, 0.5), index=tf.index)
    score = ev.groupby(tf["call_id"]).transform(lambda e: accumulate(e.to_numpy(), decay, cap))
    return pd.DataFrame({"call_id": tf["call_id"], "k": tf["k"], "label": y, "score": score})


def prefix_trace(tf, labels):
    tf = tf[tf["call_id"].isin(labels.index)].reset_index(drop=True)
    rf = running_features(tf)
    y = labels.reindex(rf["call_id"]).to_numpy()
    p = _oof_proba(rf.drop(columns=["call_id", "k"]).to_numpy(float), y, rf["call_id"].to_numpy())
    return pd.DataFrame({"call_id": rf["call_id"], "k": rf["k"], "label": y, "score": log_odds(p, 0.5)})


def fit_final(tf, labels):
    """Fit the per-turn model on all labeled data, for scoring new calls."""
    tf = tf[tf["call_id"].isin(labels.index)]
    m = HistGradientBoostingClassifier(max_depth=3, max_iter=150, learning_rate=0.05,
                                       class_weight="balanced", random_state=0)
    return m.fit(tf[TURN_FEATURES].to_numpy(float), labels.reindex(tf["call_id"]).to_numpy())
