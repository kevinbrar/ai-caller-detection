"""Task 2: three foundational turn-level classifiers, scored out-of-fold by call.

- per_turn: a tree model scores each caller turn alone; aggregate.py accumulates the
  evidence with decay and a cap. Explicit aggregation.
- prefix: a tree model scores running statistics over turns 0..k, so it can see
  cross-turn sameness. Its probability is the score at turn k.
- ngram: a linear model on n-grams of the topic-free turn sequence (features.style_seq:
  function words kept, other words replaced by part-of-speech tags, turn boundaries
  marked), accumulated like per_turn. Learns openers, endings and phrasing habits from
  data instead of a hand-made list. Read its top weights with `top_ngrams`.
All return a trace: one row per (call, caller turn) with the score after that turn.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline

from .aggregate import accumulate, log_odds
from .features import TURN_FEATURES, running_features


def _trees(seed=0):
    return HistGradientBoostingClassifier(max_depth=3, max_iter=150, learning_rate=0.05,
                                          class_weight="balanced", random_state=seed)


def _ngrams():
    # min_df=5 drops rare sequences; on a few dozen positives raise C with care, it overfits.
    return make_pipeline(
        TfidfVectorizer(token_pattern=r"\S+", lowercase=False, ngram_range=(1, 3), min_df=5, sublinear_tf=True),
        LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000))


def _oof_proba(X, y, groups, make=_trees, n_splits=5, seed=0):
    """Out-of-fold probabilities; every turn of a call stays in the same fold."""
    p = np.full(len(y), np.nan)
    per_call = pd.Series(y).groupby(groups).first()
    n_splits = min(n_splits, int(per_call.value_counts().min()))   # needs >= 2 calls of each class
    for tr, te in StratifiedGroupKFold(n_splits, shuffle=True, random_state=seed).split(X, y, groups):
        p[te] = make().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return p


def _accumulated_trace(tf, labels, X, make, decay, cap):
    y = labels.reindex(tf["call_id"]).to_numpy()
    p = _oof_proba(X, y, tf["call_id"].to_numpy(), make)
    # class_weight="balanced" trains at an effective 50/50 prior, so evidence is plain log-odds.
    ev = pd.Series(log_odds(p, 0.5), index=tf.index)
    score = ev.groupby(tf["call_id"]).transform(lambda e: accumulate(e.to_numpy(), decay, cap))
    return pd.DataFrame({"call_id": tf["call_id"], "k": tf["k"], "label": y, "score": score})


def per_turn_trace(tf, labels, decay=0.9, cap=2.0):
    tf = tf[tf["call_id"].isin(labels.index)].reset_index(drop=True)
    return _accumulated_trace(tf, labels, tf[TURN_FEATURES].to_numpy(float), _trees, decay, cap)


def ngram_trace(tf, labels, decay=0.9, cap=2.0):
    tf = tf[tf["call_id"].isin(labels.index)].reset_index(drop=True)
    return _accumulated_trace(tf, labels, tf["style_seq"].to_numpy(), _ngrams, decay, cap)


def top_ngrams(tf, labels, n=25):
    """Fit the n-gram model on all labeled turns; return the sequences that pull hardest
    toward AI (positive weight) and toward human (negative). `<s>` marks a turn start and
    `</s>` a turn end, so this table is where openers and endings show up."""
    tf = tf[tf["call_id"].isin(labels.index)]
    m = _ngrams().fit(tf["style_seq"].to_numpy(), labels.reindex(tf["call_id"]).to_numpy())
    w = pd.Series(m[-1].coef_[0], index=m[0].get_feature_names_out()).sort_values()
    return pd.concat([w.tail(n)[::-1], w.head(n)]).rename("weight").rename_axis("ngram").reset_index()


def prefix_trace(tf, labels):
    tf = tf[tf["call_id"].isin(labels.index)].reset_index(drop=True)
    rf = running_features(tf)
    y = labels.reindex(rf["call_id"]).to_numpy()
    p = _oof_proba(rf.drop(columns=["call_id", "k"]).to_numpy(float), y, rf["call_id"].to_numpy())
    return pd.DataFrame({"call_id": rf["call_id"], "k": rf["k"], "label": y, "score": log_odds(p, 0.5)})


def fit_final(tf, labels):
    """Fit the per-turn model on all labeled data, for scoring new calls."""
    tf = tf[tf["call_id"].isin(labels.index)]
    return _trees().fit(tf[TURN_FEATURES].to_numpy(float), labels.reindex(tf["call_id"]).to_numpy())
