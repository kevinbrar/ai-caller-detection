"""Driver: run every path end to end and write tables and plots to an output folder.

  python run_suite.py --demo                      # dummy data, smoke test
  python run_suite.py --turns turns.parquet --labels labels.csv --out outputs/run1

--labels is optional. Without it only the label-free steps run (features, mining, label batch).
"""
import argparse
import json
from pathlib import Path

import pandas as pd

from acd import columns, eda, evaluate, fake_data, features, mine, model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--turns"); ap.add_argument("--labels"); ap.add_argument("--out", default="outputs/run")
    ap.add_argument("--demo", action="store_true", help="use dummy data")
    ap.add_argument("--keep-declarations", action="store_true", help="do not mask declaration phrases")
    ap.add_argument("--batch-size", type=int, default=200, help="calls in the labeling batch")
    ap.add_argument("--prevalence", type=float, help="real share of calls that are AI, for flag precision")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    if a.demo:
        raw, lab = fake_data.make()
        labels = lab.set_index("call_id")["label"]
    else:
        raw = columns.read_table(a.turns)
        labels = columns.load_labels(a.labels) if a.labels else None
    turns = columns.load_turns(raw)
    print(f"{turns['call_id'].nunique()} calls, {len(turns)} turns, {int(turns['is_caller'].sum())} caller turns")

    # 1. Features (declaration phrases masked by default so style features cannot see the giveaway)
    tf = features.turn_features(turns, mask_declarations=not a.keep_declarations)
    cf = features.call_features(tf)
    tf.to_parquet(out / "turn_features.parquet"); cf.to_parquet(out / "call_features.parquet")

    # 2. Mining: label-free ranking of every call
    ranked = mine.rank_calls(cf)
    ranked.to_csv(out / "mining_ranked_calls.csv")
    print(f"mining: {int(ranked['declared'].sum())} calls with a declaration phrase, "
          f"{int(ranked['proxy_cue'].sum())} with proxy wording")

    score, flagged = ranked["declared"] * 10 + ranked["hypothesis_score"], None
    if labels is not None:
        # 3. EDA: which features separate the classes
        table = eda.separation_table(cf, labels)
        table.to_csv(out / "eda_separation.csv", index=False)
        eda.plot_top_features(cf, labels, table, out / "eda_top_features.png")
        print("top separating features:\n", table.head(8)[["feature", "median_ai", "median_human", "auc"]].to_string(index=False))

        # 4. Turn-level classifiers, out-of-fold, with the pitch numbers
        results = {}
        for name, fn in [("ngram", model.ngram_trace), ("per_turn", model.per_turn_trace),
                         ("prefix", model.prefix_trace)]:
            trace = fn(tf, labels)
            trace.to_parquet(out / f"trace_{name}.parquet")
            dec = evaluate.decisions(trace)
            dec.to_csv(out / f"decisions_{name}.csv", index=False)
            results[name] = evaluate.metrics(dec, a.prevalence)
            evaluate.plot_traces(trace, out / f"traces_{name}.png")
        model.top_ngrams(tf, labels).to_csv(out / "ngram_top_weights.csv", index=False)
        (out / "metrics.json").write_text(json.dumps(results, indent=2, default=float))
        print(pd.DataFrame(results).round(3).to_string())
        flagged = dec.set_index("call_id")["decision"] == "ai"

    # 5. Next labeling batch
    batch = mine.label_batch(score, a.batch_size, flagged)
    batch.to_csv(out / "label_batch.csv", index=False)
    print(f"label batch: {batch['stratum'].value_counts().to_dict()}\nwrote {out}/")


if __name__ == "__main__":
    main()
