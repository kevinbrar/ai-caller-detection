# Approaches: what each tests and how to read the result

The AUC cut-offs are rules of thumb, not established thresholds: roughly, above 0.75 with
declarations masked is real signal and below 0.6 is none. Always judge on calls with the
declaration masked, and against random comparison calls.

## Signals (EDA: `eda_separation.csv`)

| # | Approach | Code | Hypothesis | Positive result means | Negative result means | Extend when | Discard when |
|---|---|---|---|---|---|---|---|
| 1 | Declaration phrases | `phrases.py` | Some AI callers say they are AI | Free positives to seed everything else | Honest agents are rare on this line | Labelers confirm most hits; grow patterns from real hits | Most hits are humans ("calling on behalf of my mom") |
| 2 | Response timing | `gap_ms`, `overlap`, `words_per_sec` | A pipeline adds a steady delay and never talks over the agent | Strongest production feature; needs no text | Timestamps too coarse, or agents already tuned | Gap spread separates; then model gap against agent turn length | Human gaps look implausible (timestamps unusable) |
| 3 | Disfluency | `filled_pause_rate`, `edit_term_rate`, `discourse_marker_rate`, `restart_rate`, `response_only` | Live speech has repairs; generated speech does not | Cheap, interpretable evidence per turn | The transcriber deletes fillers, or agents insert them | Restarts separate even if fillers do not; then a trained disfluency tagger | Human calls show near-zero rates (transcriber strips them) |
| 4 | Register | `b_*`, `mean_word_len` | AI turns read like writing: nouns, passives, few contractions | Confirms the core "written style" bet | AI output is already conversational | Several features agree in direction; then fit one spoken-written score | Separation vanishes once turn length is controlled |
| 5 | Syntax | `dep_distance`, `subord_rate`, `fragment`, `dangling_end`, `function_word_rate`, `pron_ratio` | AI gives full, nested sentences; humans give fragments | Structure adds to register | It only measures length, or the parser fails on speech | It survives a length control | It tracks `n_tokens` one for one |
| 6 | Vocabulary variety | `mattr` | AI reuses fewer or more words; direction unknown | A slow call-level signal | Calls are too short to measure | Signal on calls over 50 caller words | Most calls are under 50 words |
| 7 | Sameness | every `*_std` | AI turns all look alike; humans drift | Call-level evidence that is hard to fake | Humans are also steady on short calls | Spread separates better than averages; then compare consecutive turns | Spread adds nothing over averages |

## Models (out of fold by call: `metrics.json`, trace plots)

| # | Approach | Code | Hypothesis | Positive result means | Negative result means | Extend when | Discard when |
|---|---|---|---|---|---|---|---|
| 8 | Learned word and tag sequences | `model.ngram_trace`, `ngram_top_weights.csv` | The data shows openers and phrasing habits nobody guessed | New features; top weights are readable | Style is not in short sequences | Top weights are style, not topic; then character sequences or a small encoder | Top weights are call topics or one vendor's script |
| 9 | Per-turn trees + decayed sum | `model.per_turn_trace` | Each turn carries weak evidence that adds up | The production shape works | Evidence is only visible across turns | Calls decide within about 5 turns at a low false-alarm rate; then tune decay and thresholds | Most calls stay undecided |
| 10 | Prefix model on running statistics | `model.prefix_trace` | The call so far is more telling than any turn | Sameness and averages matter | No gain over 9 | It beats 9 on false alarms; then feed 9's scores into it | It matches 9: keep 9, it is simpler |
| 11 | Label-free ranking | `mine.rank_calls` | AI calls sit at the extreme of the hypothesised directions | Mining finds positives without labels | The hypotheses or directions are wrong | Top-ranked calls are AI far above the random rate; then positive-unlabeled training | Top-ranked yield equals the random sample |

## Reading across them

- 2 and 4 both hold with declarations masked: the non-stealthy tier is as easy as hoped.
- Only 1 holds: text plus timing catches honest agents only.
- A negative in 3 or 6 is most likely a transcriber or call-length artifact; check the
  human rates first.
