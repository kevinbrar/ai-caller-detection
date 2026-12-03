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

**Read `docs/APPROACHES.md` before Step 3.** It is the reference for every approach in
this rig: hypothesis, theory, tool, limitations, how to read a positive or negative
result, when to extend or drop it, and how an LLM or other ML technique can speed up data
gathering for it. Use it to judge results and to choose what to build next.

More background, only if you need it: `docs/CONTEXT.md` (full reasoning and decisions),
`docs/RESEARCH.md` (links, theory, why each tool was chosen), `docs/EXTENSIONS.md` (short
list of what to try after signal).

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
| `acd/features.py` | Per-caller-turn features: timing, disfluency, register (biberplus), syntax, vocabulary; running mean and spread per call |
| `acd/lexicons.py` | Disfluency word lists by Switchboard category. Add the transcriber's spellings here |
| `acd/phrases.py` | Declaration patterns (spaCy token matcher): strong = says it is AI, weak = proxy wording |
| `acd/mine.py` | Label-free ranking of calls; builds the labeling batch |
| `acd/aggregate.py` | `score_t = decay * score_{t-1} + clip(evidence_t)`; decision rule |
| `acd/model.py` | Three models: per-turn trees + accumulator, prefix (running stats), learned n-grams + accumulator. Out-of-fold by call |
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
| `filled_pause_rate`, `edit_term_rate`, `discourse_marker_rate` | "um" / "I mean", "sorry" / "you know", turn-initial "well" (Switchboard categories) | Lower |
| `restart_rate` | Immediate repeats of 1-3 words ("i i", "it was it was") | Lower |
| `response_only` | Turn is only "yeah", "okay", "mhm" ... | Lower |
| `fragment`, `dangling_end` | No finite verb; ends on "the", "to", "and" | Lower |
| `subord_rate`, `cconj_rate`, `dep_distance` | Subordinate clauses; "and/but" chaining; mean distance between a word and its head | More subordination, less chaining, longer distance |
| `function_word_rate`, `pron_ratio` | Closed-class word share; pronouns / (pronouns + nouns) | Lower |
| `mattr` | Vocabulary variety over the caller's words so far (moving-average type-token ratio, window 50; empty until 50 words) | Unknown; sign is a guess |
| `b_PRIV`, `b_CONT`, `b_THATD`, `b_FPP1`, `b_HDG`, ... (23) | Biber's "involved" features: private verbs, contractions, that-deletion, first person, hedges ... per word | Lower |
| `b_NN`, `b_PIN`, `b_JJ`, `b_NOMZ`, `b_PASS`, `mean_word_len` | Biber's "informational" features: nouns, prepositions, adjectives, nominalisations, passives | Higher |
| `*_std` | Spread of each feature across the call's turns | Lower (sameness) |

Outputs of a run:

| File | Meaning |
|---|---|
| `turn_features.parquet`, `call_features.parquet` | Features per caller turn, per call |
| `mining_ranked_calls.csv` | Every call ranked: `declared`, `proxy_cue`, `hypothesis_score`, `oddness` |
| `ngram_top_weights.csv` | Word and tag sequences the n-gram model weights most toward AI and toward human; `<s>`/`</s>` mark turn start and end |
| `label_batch.csv` | Calls for labelers: ~65% top-ranked, ~20% random among model-flagged, ~15% uniform random |
| `eda_separation.csv`, `eda_top_features.png` | Per feature: medians, AUC, p-value (needs labels) |
| `trace_*.parquet`, `traces_*.png` | Score after each caller turn, for each model |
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

- Run the declaration patterns (`phrases.declares`, `phrases.proxy_cues`) over as much of the archive as is practical. Read a sample of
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

Read `eda_separation.csv`, the plot and `ngram_top_weights.csv` (are the top sequences
style, or call topic?). Judge each approach with `docs/APPROACHES.md`. Answer: which features separate, in which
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
- The "Flywheel" parts of `docs/APPROACHES.md` describe how to use cheap and expensive
  LLMs and clustering to find positives faster; section 11 has the overall cascade.
- Pre-screen the top few thousand with `prompts/02_llm_prescreen.md` through the bulk
  endpoint. Use the verdicts to order what labelers see; never as final labels.
- Give labelers `label_batch.csv` and `prompts/03_labeler_guide.md`. They must not see
  which stratum a call came from. Total labeling budget is about 1-2k calls, so favour
  positives early and shift the shares in `mine.label_batch` if positives come slowly.
- Merge returned labels into `data/labels.csv`, keeping the stratum for each call. Repeat.

### Step 5. Model

Rerun Step 3's first command as labels grow. Compare `ngram`, `per_turn` and `prefix` in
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
- Disfluency lists and declaration patterns were written without seeing the transcriber's
  spellings. If human calls show near-zero filler rates, the transcriber strips them.
- `mattr` is empty until a caller has spoken 50 words.
- The comparison set is "random calls", not verified humans.
- The confirmed AI set is biased toward calls that were easy to notice.
- `flagged_random` in the label batch stays empty until a model flags calls outside the
  top-ranked set.
