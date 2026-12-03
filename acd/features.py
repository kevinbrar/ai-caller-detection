"""Per-turn features for caller turns, and running (prefix) statistics per call.

Each feature family comes from an established source rather than a hand-made list:

- timing            turn timestamps (gap before the caller speaks, overlap, speaking rate)
- disfluency        Switchboard annotation scheme categories (lexicons.py), plus restarts
- register          Biber (1988) "Variation across Speech and Writing", Dimension 1
                    (involved vs informational production), tagged by `biberplus`.
                    Prefix b_. This is the standard feature set for telling spoken from
                    written language, which is our core hypothesis about AI turns.
- syntax            dependency distance from `textdescriptives`; clause and fragment
                    measures from the spaCy parse; closed-class (function word) rate
- vocabulary        moving-average type-token ratio from `lexical-diversity`, over the
                    caller's words so far (plain type-token ratio depends on length)
- style_seq         not a number: the turn with content words replaced by their tag and
                    function words kept, for the learned n-gram model in model.py

SIGN is the hypothesised direction: +1 = higher looks AI, -1 = lower looks AI, 0 = no
prior. Hypotheses to test in the EDA, not facts.
"""
import warnings

import numpy as np
import pandas as pd
import spacy
from lexical_diversity import lex_div
from spacy.lang.en.stop_words import STOP_WORDS
from spacy.matcher import PhraseMatcher

from . import lexicons as L
from .phrases import declares, mask, proxy_cues

TIMING = {"gap_ms": +1, "overlap": -1, "words_per_sec": 0}
DISFLUENCY = {"filled_pause_rate": -1, "edit_term_rate": -1, "discourse_marker_rate": -1,
              "restart_rate": -1, "response_only": -1}
SYNTAX = {"n_tokens": +1, "fragment": -1, "dangling_end": -1, "subord_rate": +1, "cconj_rate": -1,
          "dep_distance": +1, "function_word_rate": -1, "pron_ratio": -1}
VOCAB = {"mattr": +1}
# Biber (1988) Dimension 1. Negative = "involved" pole (live conversation); positive =
# "informational" pole (planned, written). Tag names are biberplus's.
BIBER_INVOLVED = ["PRIV", "THATD", "CONT", "VPRT", "SPP2", "PROD", "XX0", "DEMP", "EMPH", "FPP1", "PIT",
                  "BEMA", "CAUS", "DPAR", "INPR", "HDG", "AMP", "SERE", "WHQU", "POMD", "ANDC", "WHCL", "STPR"]
BIBER_INFORMATIONAL = ["NN", "PIN", "JJ", "NOMZ", "PASS"]   # NOMZ, PASS: Dimensions 3 and 5, same pole
BIBER = {f"b_{t}": -1 for t in BIBER_INVOLVED} | {f"b_{t}": +1 for t in BIBER_INFORMATIONAL} | {"mean_word_len": +1}

SIGN = TIMING | DISFLUENCY | SYNTAX | VOCAB | BIBER
TURN_FEATURES = list(SIGN)

CLOSED_CLASS = {"ADP", "AUX", "CCONJ", "DET", "PART", "PRON", "SCONJ"}
SUBORD_DEPS = {"advcl", "ccomp", "xcomp", "relcl", "acl", "csubj", "csubjpass"}
MATTR_WINDOW = 50   # MATTR is stable from about 50 words (Zenker & Kyle 2021)

_nlp = _phrases = _biber = None


def nlp():
    """spaCy small English model (tagger + parser) with textdescriptives' dependency distance."""
    global _nlp, _phrases
    if _nlp is None:
        import textdescriptives  # noqa: F401  registers the pipeline component
        _nlp = spacy.load("en_core_web_sm", disable=["ner", "lemmatizer"])
        _nlp.add_pipe("textdescriptives/dependency_distance")
        _phrases = PhraseMatcher(_nlp.vocab, attr="LOWER")
        _phrases.add("E", [_nlp.make_doc(p) for p in L.EDIT_TERMS])
        _phrases.add("D", [_nlp.make_doc(p) for p in L.DISCOURSE_MARKERS])
    return _nlp


def biber_counts(text):
    """Count of each Biber tag in the text, via biberplus's rule tagger."""
    global _biber
    from biberplus.tagger import load_config, load_pipeline
    from biberplus.tagger.tagger import build_variable_dictionaries, tag_batch
    if _biber is None:
        cfg = load_config() | {"use_gpu": False, "function_words": False, "n_processes": 1}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _biber = (cfg, build_variable_dictionaries(), load_pipeline(cfg))
    cfg, patterns, pipe = _biber
    counts = {}
    for w in tag_batch(text, cfg, patterns, pipe):
        for t in w["tags"]:
            counts[t] = counts.get(t, 0) + 1
    return counts


def _restarts(low):
    """Immediate repeats of one to three words ("i i", "it was it was"): the simplest
    restart in the Switchboard scheme, [reparandum + repair] with identical words."""
    n, i = 0, 0
    while i < len(low):
        for k in (3, 2, 1):
            if low[i:i + k] == low[i + k:i + 2 * k] and i + 2 * k <= len(low):
                n, i = n + 1, i + k - 1
                break
        i += 1
    return n


def style_seq(toks):
    """Topic-free view of a turn: function words and interjections stay as words, every
    other word becomes its part-of-speech tag, with turn boundary markers."""
    out = [t.lower_ if (t.lower_ in STOP_WORDS or t.pos_ == "INTJ") else t.tag_ for t in toks]
    return " ".join(["<s>"] + out + ["</s>"])


def style_features(doc):
    """All non-timing features for one caller turn (a parsed spaCy doc)."""
    toks = [t for t in doc if not t.is_punct and not t.is_space]
    n = len(toks)
    if n == 0:
        return dict.fromkeys(TURN_FEATURES[len(TIMING):], np.nan) | {"n_tokens": 0, "style_seq": "<s> </s>", "tokens": []}
    low = [t.lower_ for t in toks]
    first = toks[0].i
    marker_tokens = set()   # token positions already counted as filler or marker
    counts = {"F": 0, "E": 0, "D": 0}
    for t in toks:
        if t.lower_ in L.FILLED_PAUSES:
            counts["F"] += 1
            marker_tokens.add(t.i)
    for mid, s, e in sorted(_phrases(doc), key=lambda m: m[1]):
        kind = doc.vocab.strings[mid]
        if e - s == 1 and doc[s].lower_ in L.BOUNDARY_ONLY and not (s == first or s - 1 in marker_tokens):
            continue
        counts[kind] += 1
        marker_tokens.update(range(s, e))
    pron = sum(t.pos_ == "PRON" for t in toks)
    noun = sum(t.pos_ in ("NOUN", "PROPN") for t in toks)
    out = {
        "filled_pause_rate": counts["F"] / n,
        "edit_term_rate": counts["E"] / n,
        "discourse_marker_rate": counts["D"] / n,
        "restart_rate": _restarts(low) / n,
        "response_only": float(all(w in L.RESPONSE_TOKENS for w in low)),
        "n_tokens": n,
        "fragment": float(not any(t.pos_ in ("VERB", "AUX") and "Fin" in t.morph.get("VerbForm") for t in toks)),
        "dangling_end": float(toks[-1].pos_ in CLOSED_CLASS - {"PRON"}),
        "subord_rate": sum(t.dep_ in SUBORD_DEPS for t in toks) / n,
        "cconj_rate": sum(t.pos_ == "CCONJ" for t in toks) / n,
        "dep_distance": doc._.dependency_distance["dependency_distance_mean"],
        "function_word_rate": sum(t.pos_ in CLOSED_CLASS for t in toks) / n,
        "pron_ratio": pron / (pron + noun) if pron + noun else np.nan,
        "mean_word_len": float(np.mean([len(w) for w in low])),
        "style_seq": style_seq(toks),
        "tokens": low,
    }
    b = biber_counts(doc.text)
    out.update({f"b_{t}": b.get(t, 0) / n for t in BIBER_INVOLVED + BIBER_INFORMATIONAL})
    return out


def _running_mattr(token_lists):
    """MATTR over all of the caller's words up to and including each turn."""
    seen, out = [], []
    for toks in token_lists:
        seen = seen + list(toks)
        out.append(lex_div.mattr(seen, window_length=MATTR_WINDOW) if len(seen) >= MATTR_WINDOW else np.nan)
    return out


def turn_features(turns, mask_declarations=True):
    """One row per caller turn: call_id, k (caller turn number), turn_idx, declares,
    proxy_cue, style_seq, and TURN_FEATURES."""
    t = turns.copy()
    g = t.groupby("call_id")
    prev_end, prev_is_caller = g["end_ms"].shift(), g["is_caller"].shift()
    # Response gap: silence between the agent finishing and the caller starting.
    t["gap_ms"] = np.where(prev_is_caller == False, t["start_ms"] - prev_end, np.nan)  # noqa: E712
    t["overlap"] = np.where(np.isnan(t["gap_ms"]), np.nan, (t["gap_ms"] < 0).astype(float))
    c = t[t["is_caller"]].copy()
    c["declares"] = c["text"].map(declares)
    c["proxy_cue"] = c["text"].map(proxy_cues)
    texts = [mask(x) if mask_declarations else str(x) for x in c["text"]]
    style = pd.DataFrame([style_features(d) for d in nlp().pipe(texts, batch_size=256)], index=c.index)
    c = pd.concat([c, style], axis=1)
    c["mattr"] = c.groupby("call_id")["tokens"].transform(_running_mattr)
    dur_s = (c["end_ms"] - c["start_ms"]).clip(lower=1) / 1000
    c["words_per_sec"] = c["n_tokens"] / dur_s
    c["k"] = c.groupby("call_id").cumcount()
    return c[["call_id", "k", "turn_idx", "declares", "proxy_cue", "style_seq"] + TURN_FEATURES].reset_index(drop=True)


def running_features(tf):
    """For each caller turn k, mean and spread of every feature over turns 0..k.
    The spread columns carry the "sameness" hypothesis: AI varies less across turns."""
    g = tf.groupby("call_id")[TURN_FEATURES]
    mean = g.expanding().mean().reset_index(level=0, drop=True).add_suffix("_mean")
    std = g.expanding().std().reset_index(level=0, drop=True).add_suffix("_std")
    return pd.concat([tf[["call_id", "k"]], mean, std], axis=1)


def call_features(tf):
    """One row per call: the running features at the last caller turn, plus declared flags."""
    rf = running_features(tf).groupby("call_id").tail(1).set_index("call_id").drop(columns="k")
    rf["n_caller_turns"] = tf.groupby("call_id").size()
    rf["declared"] = tf.groupby("call_id")["declares"].any()
    rf["proxy_cue"] = tf.groupby("call_id")["proxy_cue"].any()
    return rf
