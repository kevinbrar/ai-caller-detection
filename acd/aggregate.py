"""Turn-by-turn decision: accumulate evidence with decay and a per-turn cap.

score_t = decay * score_{t-1} + clip(evidence_t, -cap, +cap)

decay = 1 and cap = inf is Wald's sequential probability ratio test.
decay < 1 forgets old turns (handles a mid-call handoff); the cap means no single
turn can make or break the call.
"""
import numpy as np


def accumulate(evidence, decay=0.9, cap=2.0):
    out, s = [], 0.0
    for e in evidence:
        s = decay * s + float(np.clip(0.0 if np.isnan(e) else e, -cap, cap))
        out.append(s)
    return np.array(out)


def decide(scores, upper=4.0, lower=-4.0, min_turns=3):
    """Return (decision, turn) where decision is 'ai', 'human' or 'undecided'.
    No decision before min_turns caller turns, however strong the score."""
    for i, s in enumerate(scores):
        if i + 1 < min_turns:
            continue
        if s >= upper:
            return "ai", i
        if s <= lower:
            return "human", i
    return "undecided", len(scores) - 1


def log_odds(p, prior):
    """Evidence from a model probability: how far it moves the odds from the training prior."""
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p)) - np.log(prior / (1 - prior))
