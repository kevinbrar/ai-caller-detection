# Instructions for the pilot agent

You are piloting an exploratory rig on real call-center data. The rig was written by
someone who could not see that data, so treat the code as a starting skeleton, not as
truth. This file is everything you need to start. When the user says "read AGENTS.md",
do the work below in order, stopping at each **STOP** to report before continuing.

## 1. What this is

AI voice agents now call the contact center on behalf of customers. We want to detect them
from **caller transcript text and turn timing only**. The path is text -> speech ->
speech-to-text, so watermarks, punctuation and formatting are gone.

The bet, all of it hypothesis until the data confirms it:

1. A human composes speech live: uneven response gaps, fragments, fillers, repairs, drift.
2. A voice agent that is not hiding runs transcribe -> generate -> speak, which leaves a
   steady reply delay, written-style complete turns, and sameness from turn to turn.
3. Both go through the same speech-to-text black box, so we compare outputs to outputs.
4. No single turn decides. Evidence is accumulated over turns with decay and a per-turn cap.

Two tasks:

- **Task 1, dataset (first):** find likely AI calls in the archive and get them labeled.
- **Task 2, production:** a small turn-level classifier whose score updates after every
  caller turn and settles toward AI or human.

The goal right now is a **feasibility demo in about two weeks**, covering AI callers that
declare themselves or are not trying to hide. Stealthy callers are out of scope.

More background, only if you need it: `docs/CONTEXT.md` (full reasoning and decisions),
`docs/RESEARCH.md` (links and theory), `docs/EXTENSIONS.md` (what to try after signal).

## 2. Rules

- **This repo is public.** Never commit data, labels, outputs, credentials, company names,
  table names, or transcript text. Data goes in `data/`, results in `outputs/`; both are
  git-ignored. Before any commit run `git status` and check nothing else slipped in.
- Commit code and doc changes locally with clear messages. Push only when the user asks.
- Keep it simple. Rewrite a function to fit the data rather than adding config layers or
  abstractions. Add sophistication only where the simple version has shown signal.
- CPU only. No LLM inside the classifier. LLMs are for mining and labeling support.
- The speech-to-text system is a fixed black box. Do not model or correct it.
- Every feature is a hypothesis. Report what the data says, including contradictions.
- No single turn may decide a call: keep the cap, the decay and `min_turns`.
- Keep declaration phrases masked when training (the default), or the model learns only
  the giveaway.
- Split by call (and by caller number if available), never by turn.
- Always report false-alarm rate together with flag precision at a stated prevalence.
- With fewer than about 100 confirmed AI calls, report direction, not effect sizes.
- Reports to the user contain aggregate numbers only.

## 3. What you already know about the data

- Source is Microsoft ACS. One row per turn (to verify). Caller and agent are separated.
- Timestamps and silences are in milliseconds.
- Known columns: `AgentRecordingSessionID` (call ID) and `RedactedText` (turn text; the
  name means nothing special). **Every other column name in `acd/columns.py` is a guess.**
- The data is in Databricks. Use the Databricks tooling available in your environment
  (MCP or CLI); ask the user for the table name if you cannot find it.
- A bulk LLM inference endpoint exists for the pre-screen step; ask the user how to call it.
- There are roughly 20-30 confirmed AI calls to start. Ask the user where that list is.

## 4. The code

| Path | What it does |
|---|---|
| `acd/columns.py` | The only file that knows real column names. Edit first. |
| `acd/phrases.py` | Regex for callers declaring they are AI; masks those phrases |
| `acd/features.py` | Per-caller-turn timing and style features (spaCy POS + parse); running mean and spread per call |
| `acd/mine.py` | Label-free ranking of calls; builds the labeling batch |
| `acd/aggregate.py` | `score_t = decay * score_{t-1} + clip(evidence_t)`; decision rule |
| `acd/model.py` | Two models: per-turn + accumulator, and prefix (running stats). Out-of-fold by call |
| `acd/eda.py`, `acd/evaluate.py` | Separation table, pitch metrics, plots |
| `acd/fake_data.py` | Dummy data. Results on it mean nothing beyond "the code runs" |
| `run_suite.py` | Runs everything and writes an output folder |
| `prompts/` | Prompts for the steps below |

Features, with the hypothesised AI direction (in `features.SIGN`):

| Feature | Meaning | AI expected |
|---|---|---|
| `gap_ms` | Silence between agent end and caller start | Longer, and steadier (`gap_ms_std` low) |
| `overlap` | Caller starts before agent ends | Rare |
| `words_per_sec` | Speaking rate | Steadier |
| `n_tokens` | Turn length | Longer |
| `filler_rate`, `repeat_rate` | "um", "you know", repeated words | Lower |
| `fragment`, `dangling_end` | No finite verb; ends on "the", "to", "and" | Lower |
| `pron_ratio` | Pronouns / (pronouns + nouns) | Lower |
| `cconj_rate`, `subord_rate` | "and/but/so" chaining vs subordinate clauses | Less chaining, more subordination |
| `dep_depth`, `content_density`, `mean_word_len` | Parse depth, content-word share, word length | Higher |
| `formal_opener` | Starts with "certainly", "thank you", ... | Higher |
| `*_std` | Spread of each feature across the call's turns | Lower (sameness) |

Outputs of a run:

| File | Meaning |
|---|---|
| `turn_features.parquet`, `call_features.parquet` | Features per caller turn, per call |
| `mining_ranked_calls.csv` | Every call ranked: `declared`, `hypothesis_score`, `oddness` |
| `label_batch.csv` | Calls for labelers: ~65% top-ranked, ~20% random among model-flagged, ~15% uniform random |
| `eda_separation.csv`, `eda_top_features.png` | Per feature: medians, AUC, p-value (needs labels) |
| `trace_*.parquet`, `traces_*.png` | Score after each caller turn, for both models |
| `decisions_*.csv`, `metrics.json` | Per-call decision; `false_alarm_rate`, `catch_rate`, `flag_precision`, `undecided_share`, `median_turns_to_flag_ai` |

## 5. Work order

### Step 0. Install and smoke test

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e ".[test]"
python run_suite.py --demo --out outputs/demo
pytest -q
```

Both must pass before touching real data. If the spaCy model fails to install, run
`python -m spacy download en_core_web_sm`.

### Step 1. Map the schema

Inspect the table and answer:

1. Is it one row per turn? If not, what is a row?
2. Which column says who is speaking, and which value marks the caller?
3. Which columns give turn start and end? Units? Same clock for both speakers?
4. How do overlaps, silences and very short turns appear?
5. What do redaction placeholders look like?
6. Are there caller-number, call-reason, queue, date or duration columns for stratifying?
7. Anything that already hints at automated callers (flags, dispositions, notes)?

Edit `acd/columns.py` so `load_turns` returns `call_id, turn_idx, is_caller, text,
start_ms, end_ms`. If end times or speaker labels do not exist, adapt `acd/features.py`
rather than inventing values. Update `tests/test_smoke.py` if you change behaviour.

Export a sample of a few thousand whole calls to `data/sample.parquet` and run:

```bash
python run_suite.py --turns data/sample.parquet --out outputs/sample
```

Check by eye: are `gap_ms` values plausible (mostly 0-3000 ms, some negative)? Is the
caller share of turns near half? Do placeholders distort token counts? If placeholders are
frequent, strip or normalise them in `features.turn_features` before parsing.

**STOP.** Report the schema answers, what you changed, and anything implausible.

### Step 2. Seed positives

- Run the declaration regex over as much of the archive as is practical. Read a sample of
  hits and misses; add real phrasings to `acd/phrases.py` and remove patterns that fire on
  humans. Count hits.
- Build `data/labels.csv` with columns `call_id,label` (1 = AI, 0 = human) from the user's
  confirmed list. For the comparison set, add a few thousand random calls as label 0,
  matched on call reason if such a column exists. Random calls are almost all human, but
  note in your report that this label is assumed, not checked.

### Step 3. EDA

```bash
python run_suite.py --turns data/eda.parquet --labels data/labels.csv --out outputs/eda_masked
python run_suite.py --turns data/eda.parquet --labels data/labels.csv --out outputs/eda_unmasked --keep-declarations
```

Read `eda_separation.csv` and the plot. Answer: which features separate, in which
direction, timing first? Does separation survive masking? Is anything just tracking turn
length (compare against `n_tokens`; if so, regress it out or bin by length)? Do
declared-AI calls with the declaration masked still look different from humans? That last
question is the key test of the whole bet.

**STOP.** Report with `prompts/04_findings_report.md` sections 1-4. Recommend which
features to keep, drop or fix.

### Step 4. Mine and label

- Run without labels over a large slice of the archive; take the top of
  `mining_ranked_calls.csv`. Adjust `mine.rank_calls` to weight the features that
  separated in Step 3 and drop those that did not.
- Pre-screen the top few thousand with `prompts/02_llm_prescreen.md` through the bulk
  endpoint. Use the verdicts to order what labelers see; never as final labels.
- Give labelers `label_batch.csv` and `prompts/03_labeler_guide.md`. They must not see
  which stratum a call came from. Total labeling budget is about 1-2k calls, so favour
  positives early and shift the shares in `mine.label_batch` if positives come slowly.
- Merge returned labels into `data/labels.csv`, keeping the stratum for each call. Repeat.

### Step 5. Model

Rerun Step 3's first command as labels grow. Compare `per_turn` and `prefix` in
`metrics.json` and the trace plots. Tune `decay`, `cap`, `upper`, `lower`, `min_turns` only
against out-of-fold or held-out calls. All current values are placeholders.

### Step 6. Pitch numbers

Fit on all labels (`model.fit_final`), score a large random batch, have labelers review
the calls it flags, and estimate prevalence from the uniform-random stratum. Then:

```bash
python run_suite.py --turns data/eval.parquet --labels data/labels.csv --out outputs/pitch --prevalence <estimate>
```

The demo needs five things: the groups look different; it holds with declarations masked;
the score converges over a call; false-alarm rate and flag precision on random calls;
median turns to decision.

**STOP.** Write the full report with `prompts/04_findings_report.md`.

## 6. Known weak spots in the skeleton

- `gap_ms` assumes the row before a caller turn is the agent turn it answers. Consecutive
  caller rows, split turns or missing agent rows break this.
- spaCy's parser is trained on written text; expect noise on unpunctuated transcripts.
- Style features are simple rates, not length-controlled.
- The comparison set is "random calls", not verified humans.
- The confirmed AI set is biased toward calls that were easy to notice.
- `flagged_random` in the label batch stays empty until a model flags calls outside the
  top-ranked set.

## 7. If text and timing do not pan out

Audio is the fallback and is expected to be strong: listening to a confirmed AI call, the
synthetic voice is obvious to a human ear. It is parked only because audio is harder to
get and there is no audio model in place yet. If Step 3 shows weak separation, say so
plainly and recommend the audio path (`docs/RESEARCH.md`, anti-spoofing section) instead
of piling complexity onto weak text features. While labeling, note any call where audio
would have settled it.
