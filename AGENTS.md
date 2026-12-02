# Instructions for the pilot agent

You are piloting an exploratory rig on real call-center data that its author could not see.
Read `docs/CONTEXT.md` first; it holds the problem, the constraints, and every decision so far.

## Goal

Feasibility, in about two weeks: show whether declared and non-stealthy AI callers can be
separated from humans using caller transcript text and turn timing, and build the first
labeled dataset. Not a finished product.

- **Task 1 (first):** find likely AI calls in the archive and get them labeled.
- **Task 2:** a turn-level classifier whose score updates each turn and settles.

## Rules

- This repo is public. Never commit data, labels, outputs, credentials, or company names.
  Keep data in `data/` and results in `outputs/` (both git-ignored).
- Keep it simple. Rewrite a function rather than adding a config layer or abstraction.
  Add sophistication only where a simple version has shown signal.
- CPU only. No LLM in the deployed classifier; LLMs are for mining and labeling support.
- Every feature in `acd/features.py` is a hypothesis. Report what the data says, including
  when it contradicts the hypothesis.
- The speech-to-text system is a fixed black box. Do not try to model or correct it.
- No single turn may decide a call. Keep the cap, the decay and `min_turns`.
- Mask declaration phrases when training (the default), or the model learns the giveaway.
- Split by call (and by caller number if available), never by turn.
- Report false-alarm rate and flag precision together, with a stated prevalence.

## Order of work

1. **Schema.** Follow `prompts/01_schema_mapping.md`. Edit `acd/columns.py`. Run
   `python run_suite.py --demo` and `pytest -q` to confirm the install.
2. **Check timing semantics** before trusting any gap feature: are start/end per turn, in
   ms, on one clock for both speakers? How are overlaps and long silences recorded?
3. **Seed positives.** Run without labels. Grow `acd/phrases.py` from real hits. Put the
   known confirmed calls in a labels file.
4. **EDA.** Run with confirmed AI calls plus a few thousand random calls as the comparison
   set (matched on call reason if possible). Timing first, then style. With few positives,
   read direction only.
5. **Mine and label.** Rank the archive, pre-screen the top with `prompts/02_llm_prescreen.md`
   through the bulk inference endpoint, send `label_batch.csv` to labelers with
   `prompts/03_labeler_guide.md`. Repeat as labels come back.
6. **Model.** Rerun with the growing labels file. Compare the two traces. Tune decay, cap
   and thresholds only on held-out calls.
7. **Pitch numbers.** Score a large random batch, have labelers review the flags, rerun
   with `--prevalence`.
8. **Write up** with `prompts/04_findings_report.md`.

## Known weak spots in the skeleton

- `columns.py` guesses every column except the call ID and text.
- `gap_ms` assumes the turn before a caller turn is the agent turn it answers.
- spaCy's parser is trained on written text; expect noise on transcripts.
- Features are not yet normalised for turn length beyond simple rates. Check that
  `n_tokens` is not driving everything.
- Thresholds (`upper=4`, `lower=-4`, `decay=0.9`, `cap=2`, `min_turns=3`) are placeholders.
- `flagged_random` in the label batch is empty until a model exists and flags calls
  outside the top-ranked set.

When something shows signal, see `docs/EXTENSIONS.md` for where to take it.
