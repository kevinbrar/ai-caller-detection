# ai-caller-detection

A minimal rig for testing whether AI callers can be detected in call-center data from
**turn-level transcripts and turn timing only** (no audio).

It is an exploratory skeleton, written without access to the real data. An AI agent with
approved data access is expected to pilot it: fix the column names, run the suite, read the
results, and extend whatever shows signal. Start with [AGENTS.md](AGENTS.md).

## The idea in four lines

1. A human composes speech live: uneven response gaps, fragments, fillers, repairs, drift.
2. A voice agent that is not hiding runs transcribe -> generate -> speak: a steady delay,
   written-style complete turns, and sameness from turn to turn.
3. Both pass through the same speech-to-text black box, so we compare outputs to outputs.
4. No single turn decides; evidence is accumulated across turns with decay and a per-turn cap.

All of this is hypothesis. The rig exists to test it.

## Install and smoke test

```bash
pip install -e ".[test]"        # or: pip install git+https://github.com/kevinbrar/ai-caller-detection
python run_suite.py --demo      # dummy data -> outputs/run/
pytest -q
```

The dummy data has the AI/human differences written in by hand, so perfect scores on it
prove only that the code runs.

## Run on real data

1. Edit `acd/columns.py` so the column names match the data (one row per turn).
2. Export turns to parquet or CSV somewhere outside the repo (`data/` is git-ignored).
3. Run:

```bash
python run_suite.py --turns data/turns.parquet --out outputs/run1                          # no labels yet
python run_suite.py --turns data/turns.parquet --labels data/labels.csv --out outputs/run2 --prevalence 0.005
```

`labels.csv` has two columns: `call_id`, `label` (1 = AI, 0 = human).

## What comes out

| File | Meaning |
|---|---|
| `turn_features.parquet`, `call_features.parquet` | Features per caller turn and per call |
| `mining_ranked_calls.csv` | Every call ranked for review, no labels needed |
| `label_batch.csv` | Next calls for labelers: top-ranked, model-flagged random, uniform random |
| `eda_separation.csv`, `eda_top_features.png` | Which features separate confirmed AI from human calls (needs labels) |
| `trace_*.parquet`, `traces_*.png` | Score after each caller turn, for both models |
| `decisions_*.csv`, `metrics.json` | Per-call decision and the pitch numbers |

Pitch numbers in `metrics.json`: `false_alarm_rate` (human calls flagged), `catch_rate`
(AI calls flagged), `flag_precision` (flags that are truly AI; only meaningful with
`--prevalence`), `undecided_share`, `median_turns_to_flag_ai`.

## Layout

| Path | What it is |
|---|---|
| `acd/columns.py` | The only file that knows real column names |
| `acd/phrases.py` | Path 1: self-declaration phrases, and masking them |
| `acd/features.py` | Timing, disfluency, register, syntax and vocabulary features; running statistics |
| `acd/mine.py` | Task 1: label-free ranking and label-batch sampling |
| `acd/aggregate.py` | Decayed, capped evidence accumulator and decision rule |
| `acd/model.py` | Task 2: per-turn model + accumulator, and prefix model |
| `acd/eda.py`, `acd/evaluate.py` | Separation table, metrics, plots |
| `acd/fake_data.py` | Dummy data for smoke tests |
| `run_suite.py` | One driver that runs everything |
| `docs/APPROACHES.md` | Every approach: hypothesis, theory, tool, limits, how to read results, extensions, LLM-assisted data gathering |
| `docs/` | Also: full project context, research and tool choices, short extension list |
| `prompts/` | Prompts for schema mapping, LLM pre-screen, labelers, findings |

## Rules

No real data, labels, outputs or credentials in this repo. It is public.
