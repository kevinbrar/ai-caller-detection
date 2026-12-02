# Project context

A distillation of the planning discussion that produced this repo. Statements marked
*hypothesis* are untested.

## Problem

AI voice agents now call the contact center on behalf of customers. We want to detect them.
The path is text -> speech -> speech-to-text, so text watermarks, punctuation and formatting
are gone. What remains is how the caller's speech is put together and how it is timed.

Core intuition: a human composes speech live; an AI delivers a planned response.

## Data (as far as known)

- Source: Microsoft ACS. Turn level, caller and agent separated.
- Timestamps and silences in milliseconds.
- Known columns: `AgentRecordingSessionID` (call ID) and `RedactedText` (turn text; the name
  carries no special meaning). Everything else must be discovered by the pilot agent.
- Effectively unlimited unlabeled calls. About 20-30 confirmed AI calls at the start.
- Accessed locally through a CLI/MCP to Databricks. A bulk LLM inference endpoint exists.
- Speech-to-text is a one-way black box: we cannot inspect it or feed it inputs.

## Two tasks

1. **Dataset:** programmatically find likely AI calls, get them labeled. Comes first.
2. **Production:** a real-time, turn-level classifier. After turn 1 it gives a score (say
   0.4), revises after each turn, and eventually crosses a threshold toward human or AI.

## Constraints and guidance

- Deployed model must be our own small model, not an LLM (cannot be trivially copied).
  LLMs are fine for discovery, pre-screening and ground-truth generation.
- Aggregation with decay; no single turn should make or break a prediction.
- CPU only. Heavy-ish CPU work per turn is acceptable.
- Production may use no agent text at all, only agent timing metadata. *Hypothesis:* that
  is enough. The EDA should show what agent-text features would have added.
- Audio is out of scope for now; possible later.
- Drift, cost and hardening are parked. Focus is feasibility and first principles.
- Keep everything minimal. Test foundational versions, add sophistication where there is signal.

## Timeline and resources

- Pitch in about two weeks. Decision makers will likely hear false-positive rate as "accuracy".
- Labelers will review about 1-2k transcripts in total.
- Ceiling: about 10k calls, balanced (so about 5k confirmed AI). Work down from there.
- Strategy: mine easy cases first to get many positives in front of labelers and win
  approval; widen to harder cases afterwards.

Rough rule of thumb for confirmed AI calls (not measured): ~100 supports directional EDA;
300-500 a tree model with usable error bars; 1-2k learned text features; 5k a sequence model.

## Tiers

| Tier | What it is | How it gets caught |
|---|---|---|
| Easy | Declares itself | Phrase rules |
| Medium | Default voice agent, not hiding | Timing, written style, sameness, accumulated |
| Hard | Tuned to mimic humans | Later; possibly audio or probing |

*Hypothesis:* most current AI calls are easy or medium, and the medium tier is easy to catch
with the right method, because a default transcribe -> generate -> speak pipeline leaves:

- **Timing:** a processing delay before each reply, low variation, no talking over the agent.
- **Written-style turns:** complete, dense sentences where a human says "yeah" or trails off.
- **Sameness:** every turn resembles the last; humans drift.

Cheap test: take self-declared calls, mask the declaration, and check whether timing and
style alone separate them from random calls.

## Feature ideas

Original four families: syntactic completeness and dependency depth; disfluency and edit
marker ratios; pronoun-to-noun and function-word ratios; type-token ratio and function-word
cadence. Fleshed out at tagger level (POS + dependency parse, one step above regex):

| Family | Measure | Expected AI pattern (*hypothesis*) | In code |
|---|---|---|---|
| Timing | Response gap, its spread, overlap | Steady delay, no overlap | yes |
| Repairs | Repeated words, fillers, edit phrases | Few | yes |
| Fragments | No finite verb; dangling "the"/"to" ending | Nearly all full sentences | yes |
| Clause linking | "and ... and ... so" chains vs subordination; tree depth | More subordination | yes |
| Reference | Pronoun-to-noun ratio, vague nouns | Restates full noun phrases | partly |
| Information packing | Content words per turn | Dense, front-loaded | yes |
| Turn openers | "Certainly" vs "uh yeah" | Formal, repeated | yes |
| Consistency | Spread of all of the above across turns | Low | yes (`*_std`) |
| Answer shape | "yeah" vs "Yes, that is correct" | Echoes the question | no (needs agent text) |
| Parse cleanliness | How cleanly the parser handles the turn | Parses like written text | no |

Cautions: normalise for turn length or length drives everything; parsers are trained on
written text; in the one study found, coordination structure survived length control while
depth and vocabulary variety mostly did not, so clause linking and consistency are the
first bets.

## Production avenues

| # | Avenue | Positives needed | In code |
|---|---|---|---|
| 1 | Rules front layer (declaration phrases) | none | `phrases.py` |
| 2 | Per-turn scorer + decayed capped accumulator | tens-hundreds | `model.per_turn_trace` |
| 3 | Prefix model on running statistics | tens-hundreds | `model.prefix_trace` |
| 4 | Human-normality / anomaly model | none | `mine.rank_calls` (isolation forest) |
| 5 | Learned text features | hundreds | no |
| 6 | End-to-end sequence model | hundreds-thousands | no |

Policy lever outside the model: when the score is undecided, the agent asks or probes.

Aggregator: `S_t = decay * S_{t-1} + clip(evidence_t, -cap, cap)`. With decay 1 and no cap
this is Wald's sequential probability ratio test. Decay forgets old turns (handles a
mid-call handoff); the cap stops one turn deciding. Three outcomes: AI, human, undecided.

## Dataset approach

- Seeds: self-declared calls (phrase rules), plus the known confirmed calls.
- Rank the archive with cheap label-free scores, pre-screen the top with an LLM, send to labelers.
- Label batch shares: ~65% top-ranked, ~20% random among model-flagged, ~15% uniform random.
  The random share gives prevalence and shows what the filters miss.
- Balance the training set, not the evaluation set. Keep an evaluation set at real prevalence.
- Stratify on variety (agent type, declared or not, call reason, period), not only volume.
- Hard negatives (humans reading from notes, interpreters, formal speakers) are worth more
  than random humans.
- Synthetic positives are parked: generated text skips speech synthesis and the transcriber
  and has no timing, so a model learns the generator. Robotic-voice mining is parked with audio.
- The confirmed set is biased toward AI calls that were easy to notice.

## What the feasibility demo must show

| Claim | Evidence |
|---|---|
| The two groups look different | Feature distributions, confirmed AI vs random calls |
| It works without the giveaway | Same with declaration phrases masked |
| The score converges during a call | Score-by-turn traces |
| It does not cry wolf | False-alarm rate and flag precision on a random batch |
| It decides early enough | Median turns to decision |

Pitch scope: version 1 catches declared and non-stealthy AI callers; the miss rate on
stealthy ones is not yet measured. With rare positives, a 1% false-alarm rate at 0.1%
prevalence means about 9 in 10 flags are wrong, so always pair false-alarm rate with flag
precision.

## Parked

Audio (listening to one confirmed AI call, the synthetic voice was obvious; this is the fallback if text and timing fall short), synthetic data, the hard tier, active probing, drift monitoring, test calls to
calibrate the transcriber, production engineering.
