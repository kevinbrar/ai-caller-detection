"""Per-turn features for caller turns, and running (prefix) statistics per call.

Two feature families, both from first principles:
- timing: a default voice agent replies after a steady processing delay and never
  talks over the agent; a human's delay varies and sometimes overlaps.
- style: a human composes speech live (fillers, repeats, fragments, pronouns,
  "and ... and ... so" chains); an AI speaks written text (complete, dense, uniform).

SIGN records the hypothesised direction for each feature: +1 means "higher looks AI".
These are hypotheses to test in the EDA, not facts.
"""
import numpy as np
import pandas as pd
import spacy

from .phrases import declares, mask

_nlp = None
FILLERS = {"um", "uh", "er", "ah", "hmm", "mm", "erm", "uhm"}
MULTI_FILLERS = ("you know", "i mean", "kind of", "sort of")
FORMAL_OPENERS = ("certainly", "absolutely", "thank you", "of course", "understood",
                  "yes that is", "yes that's correct", "i understand", "i apologize")
DANGLING = {"DET", "ADP", "CCONJ", "SCONJ", "PART"}
SUBORD_DEPS = {"advcl", "ccomp", "xcomp", "relcl", "acl", "csubj"}
CONTENT = {"NOUN", "PROPN", "VERB", "ADJ", "ADV", "NUM"}

SIGN = {
    "gap_ms": +1, "overlap": -1, "words_per_sec": 0,
    "n_tokens": +1, "filler_rate": -1, "repeat_rate": -1, "fragment": -1,
    "dangling_end": -1, "pron_ratio": -1, "cconj_rate": -1, "subord_rate": +1,
    "dep_depth": +1, "content_density": +1, "mean_word_len": +1, "formal_opener": +1,
}
TURN_FEATURES = list(SIGN)


def nlp():
    global _nlp
    if _nlp is None:
        _nlp = spacy.load("en_core_web_sm", disable=["ner", "lemmatizer"])
    return _nlp


def _depth(tok):
    d = 0
    while tok.head.i != tok.i:
        tok, d = tok.head, d + 1
    return d


def style_features(doc):
    toks = [t for t in doc if not t.is_punct and not t.is_space]
    n = len(toks)
    if n == 0:
        return dict.fromkeys(TURN_FEATURES[3:], np.nan) | {"n_tokens": 0}
    low = [t.lower_ for t in toks]
    text = " ".join(low)
    pron = sum(t.pos_ == "PRON" for t in toks)
    noun = sum(t.pos_ in ("NOUN", "PROPN") for t in toks)
    return {
        "n_tokens": n,
        "filler_rate": (sum(w in FILLERS for w in low) + sum(text.count(m) for m in MULTI_FILLERS)) / n,
        "repeat_rate": sum(a == b for a, b in zip(low, low[1:])) / n,
        "fragment": float(not any(t.pos_ in ("VERB", "AUX") and "Fin" in t.morph.get("VerbForm") for t in toks)),
        "dangling_end": float(toks[-1].pos_ in DANGLING),
        "pron_ratio": pron / (pron + noun) if pron + noun else np.nan,
        "cconj_rate": sum(t.pos_ == "CCONJ" for t in toks) / n,
        "subord_rate": sum(t.dep_ in SUBORD_DEPS for t in toks) / n,
        "dep_depth": max(_depth(t) for t in toks),
        "content_density": sum(t.pos_ in CONTENT for t in toks) / n,
        "mean_word_len": float(np.mean([len(w) for w in low])),
        "formal_opener": float(text.startswith(FORMAL_OPENERS)),
    }


def turn_features(turns, mask_declarations=True):
    """One row per caller turn: call_id, k (caller turn number), declares, TURN_FEATURES."""
    t = turns.copy()
    g = t.groupby("call_id")
    prev_end, prev_is_caller = g["end_ms"].shift(), g["is_caller"].shift()
    # Response gap: silence between the agent finishing and the caller starting.
    t["gap_ms"] = np.where(prev_is_caller == False, t["start_ms"] - prev_end, np.nan)  # noqa: E712
    t["overlap"] = np.where(np.isnan(t["gap_ms"]), np.nan, (t["gap_ms"] < 0).astype(float))
    c = t[t["is_caller"]].copy()
    c["declares"] = c["text"].map(declares)
    texts = c["text"].map(mask) if mask_declarations else c["text"]
    style = pd.DataFrame([style_features(d) for d in nlp().pipe([str(x) for x in texts], batch_size=256)], index=c.index)
    c = pd.concat([c, style], axis=1)
    dur_s = (c["end_ms"] - c["start_ms"]).clip(lower=1) / 1000
    c["words_per_sec"] = c["n_tokens"] / dur_s
    c["k"] = c.groupby("call_id").cumcount()
    return c[["call_id", "k", "turn_idx", "declares"] + TURN_FEATURES].reset_index(drop=True)


def running_features(tf):
    """For each caller turn k, mean and spread of every feature over turns 0..k.
    The spread columns carry the "sameness" hypothesis: AI varies less across turns."""
    g = tf.groupby("call_id")[TURN_FEATURES]
    mean = g.expanding().mean().reset_index(level=0, drop=True).add_suffix("_mean")
    std = g.expanding().std().reset_index(level=0, drop=True).add_suffix("_std")
    return pd.concat([tf[["call_id", "k"]], mean, std], axis=1)


def call_features(tf):
    """One row per call: the running features at the last caller turn, plus declared flag."""
    rf = running_features(tf).groupby("call_id").tail(1).set_index("call_id").drop(columns="k")
    rf["n_caller_turns"] = tf.groupby("call_id").size()
    rf["declared"] = tf.groupby("call_id")["declares"].any()
    return rf
