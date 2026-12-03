"""Smoke tests on dummy data. They prove the code runs, not that the hypotheses hold."""
import subprocess
import sys

import numpy as np
import pandas as pd

from acd import aggregate, columns, evaluate, fake_data, features, mine, model, phrases


def _small():
    raw, lab = fake_data.make(n_human=40, n_ai=10, seed=1)
    return columns.load_turns(raw), lab.set_index("call_id")["label"]


def test_columns_standard_shape():
    turns, _ = _small()
    assert list(turns.columns) == ["call_id", "is_caller", "text", "start_ms", "end_ms", "turn_idx"]
    assert turns.groupby("call_id")["start_ms"].apply(lambda s: s.is_monotonic_increasing).all()
    assert turns["is_caller"].sum() == len(turns) / 2


def test_declaration_detect_and_mask():
    said = "Hello, I am an AI assistant calling on behalf of a customer."
    assert phrases.declares(said) and phrases.declares("i'm a bot")
    assert not phrases.declares("are you a robot or a real person")
    assert not phrases.declares(phrases.mask(said))
    for s in ["im a virtual assistant", "this is a i assistant calling for mr smith", "i am not a real person",
              "you are speaking with an automated voice agent"]:
        assert phrases.declares(s), s
    for s in ["i'm calling on behalf of my mother", "is this a i mean is this right", "i think this is a mistake",
              "i am not a robot", "i'm not an automated system", "you're a robot", "the last guy was talking to me like a robot"]:
        assert not phrases.declares(s), s
    assert phrases.proxy_cues("i'm calling on behalf of my mother")


def test_timing_features():
    turns = pd.DataFrame({
        "call_id": "c", "turn_idx": range(4), "is_caller": [False, True, False, True],
        "text": ["hi how can i help", "um yeah my my bill", "okay one moment", "I would like to review the charges."],
        "start_ms": [0.0, 1500.0, 3000.0, 3900.0], "end_ms": [1000.0, 2500.0, 4000.0, 6000.0]})
    tf = features.turn_features(turns)
    assert tf["gap_ms"].tolist() == [500.0, -100.0]
    assert tf["overlap"].tolist() == [0.0, 1.0]


def test_style_features_point_the_hypothesised_way():
    f = lambda s: features.style_features(features.nlp()(s))
    h = f("um yeah i i was calling about my my bill and")
    a = f("I would like to request a review of the charges that were applied this month.")
    assert set(features.TURN_FEATURES) - set(features.TIMING) - {"mattr"} <= set(h)
    assert h["filled_pause_rate"] > 0 == a["filled_pause_rate"] and h["restart_rate"] > 0 == a["restart_rate"]
    assert h["dangling_end"] == 1 and a["dangling_end"] == 0 and a["fragment"] == 0
    assert a["dep_distance"] > h["dep_distance"] and a["b_PASS"] > 0 and h["b_FPP1"] > a["b_FPP1"]
    m = f("well i mean it was like forty bucks and i don't you know get it")
    assert m["edit_term_rate"] > 0 and round(m["discourse_marker_rate"] * m["n_tokens"]) == 2   # "like" mid-clause not counted
    assert m["b_CONT"] > 0 and f("yeah okay")["response_only"] == 1
    assert a["style_seq"].startswith("<s> i would VB to") and f("")["n_tokens"] == 0


def test_accumulate_decay_and_cap():
    s = aggregate.accumulate([100.0, 0.0, np.nan], decay=0.5, cap=2.0)
    assert s.tolist() == [2.0, 1.0, 0.5]          # one huge turn is capped, then fades


def test_decide():
    assert aggregate.decide([9, 9, 9]) == ("ai", 2)            # never before min_turns
    assert aggregate.decide([0, 0, 0, -5]) == ("human", 3)
    assert aggregate.decide([1, 2, 3, 1]) == ("undecided", 3)


def test_label_batch_strata():
    scores = pd.Series(np.arange(100.0), index=[f"c{i}" for i in range(100)])
    flagged = scores > 50
    b = mine.label_batch(scores, 40, flagged)
    assert b["stratum"].value_counts().to_dict() == {"top": 26, "flagged_random": 8, "uniform_random": 6}
    assert b["call_id"].is_unique


def test_models_and_metrics():
    turns, labels = _small()
    tf = features.turn_features(turns)
    cf = features.call_features(tf)
    assert len(mine.rank_calls(cf)) == 50
    for fn in (model.per_turn_trace, model.prefix_trace, model.ngram_trace):
        m = evaluate.metrics(evaluate.decisions(fn(tf, labels)), prevalence=0.01)
        assert m["catch_rate"] > 0.8 and m["false_alarm_rate"] < 0.2
    assert model.fit_final(tf, labels).predict_proba(tf[features.TURN_FEATURES].to_numpy(float)).shape[1] == 2


def test_driver_demo(tmp_path):
    subprocess.run([sys.executable, "run_suite.py", "--demo", "--out", str(tmp_path)], check=True)
    for f in ["eda_separation.csv", "eda_top_features.png", "metrics.json", "label_batch.csv",
              "mining_ranked_calls.csv", "traces_per_turn.png", "traces_prefix.png", "traces_ngram.png",
              "ngram_top_weights.csv"]:
        assert (tmp_path / f).exists()
    subprocess.run([sys.executable, "run_suite.py", "--demo", "--keep-declarations", "--out", str(tmp_path / "k")], check=True)
