"""Dummy data in the assumed shape, for smoke tests only.

The AI/human differences here are written in by hand from our hypotheses, so any
result on this data proves the code runs and nothing else.
"""
import numpy as np
import pandas as pd

from . import columns as C

AGENT = ["thank you for calling how can i help you today", "can i get your account number please",
         "okay and what is the service address", "is the name on the account still the same",
         "i can help with that give me one moment", "is there anything else i can help with"]
HUMAN = ["um yeah hi i i was calling about my my bill", "yeah", "uh hold on let me find it", "it's the the one on",
         "yeah so basically it went up and and i don't know why", "no that's it thanks", "oh okay", "uh huh",
         "i mean it was like forty bucks before and now it's you know way more", "sorry what was that"]
AI = ["I would like to inquire about a recent increase in the monthly bill for this account.",
      "Certainly, the account number is associated with the service address that I can provide.",
      "Yes, that is correct, the name on the account remains the same.",
      "Thank you for that information. Could you please explain the reason for the additional charge?",
      "I understand. I would like to request a review of the charges that were applied this month.",
      "No, that will be all. Thank you for your assistance today."]
DECLARE = "Hello, I am an AI assistant calling on behalf of a customer."


def make(n_human=300, n_ai=40, declared_share=0.5, seed=0):
    """Return (turns, labels). turns uses the raw column names from columns.py."""
    rng = np.random.default_rng(seed)
    rows, labels = [], []
    for i in range(n_human + n_ai):
        is_ai = i >= n_human
        cid = f"call{i:05d}"
        labels.append({"call_id": cid, "label": int(is_ai)})
        t = 0.0
        for k in range(int(rng.integers(4, 12))):
            a = rng.choice(AGENT)
            a_end = t + 400 * len(a.split()) + rng.normal(0, 200)
            rows.append((cid, "agent", a, t, a_end))
            if is_ai:
                gap = rng.normal(900, 90)
                text = DECLARE if k == 0 and rng.random() < declared_share else rng.choice(AI)
                rate = rng.normal(330, 15)
            else:
                gap = rng.lognormal(5.6, 0.9) - 250   # sometimes negative: talks over the agent
                text = rng.choice(HUMAN)
                rate = rng.normal(380, 90)
            start = a_end + gap
            end = start + max(rate, 150) * len(text.split())
            rows.append((cid, "caller", text, start, end))
            t = end + rng.lognormal(5.5, 0.6)
    turns = pd.DataFrame(rows, columns=[C.CALL_ID, C.SPEAKER, C.TEXT, C.START_MS, C.END_MS])
    return turns, pd.DataFrame(labels)
