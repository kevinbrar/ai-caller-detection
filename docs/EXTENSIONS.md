# Where to go next

Add these only after the simple version of the same path has shown signal.

| If this shows signal | Try next |
|---|---|
| Declaration phrases | More patterns from real hits; agent-side cues ("are you a real person"); LLM pre-screen as a labeling function |
| Response gaps | Gap as a function of the agent turn's length and whether it was a question; per-call gap distribution shape; gap after an interruption |
| Low overlap | Backchannels ("mm-hm" during agent turns), barge-in recovery |
| Sameness (`*_std`) | Similarity of consecutive caller turns in POS-tag sequence; repeated openers |
| Disfluency lexicon | A trained disfluency tagger (see RESEARCH.md) for restarts that are not exact repeats |
| Register (`b_*`) | The other ~70 biberplus tags; one fitted spoken-written score; more TextDescriptives components |
| Clause linking, fragments | Length-controlled versions (residual after regressing on `n_tokens`) |
| N-gram model | Character n-grams; feed its turn score into the tree models |
| Reference | Vague nouns ("thing", "stuff"), demonstratives, full noun-phrase repetition across turns |
| Answer shape (needs agent text) | Reply type to yes/no questions; word overlap with the agent's previous turn |
| Per-turn + accumulator | Calibrate turn probabilities; fit decay, cap and thresholds on held-out calls; thresholds from target error rates (SPRT); CUSUM for mid-call handoff |
| Prefix model | Feed per-turn model scores into it; monotonic constraints on hypothesised directions |
| Isolation forest ranking | Model fit on human calls only; positive-unlabeled two-step training; weak supervision over several rules |
| Trees plateau, 1k+ positives | A small CPU text encoder (watch for topic leakage) |
| 5k positives | Small recurrent or transformer model over the turn sequence |
| Text-only plateaus | Audio: lightweight spectral anti-spoofing; prosody steadiness |
| Many undecided calls | Policy: the agent asks or probes when the score is undecided |

Evaluation upgrades: bootstrap confidence intervals by call; hold out whole AI vendors or
time periods; reweight score-band samples to true shares; track human hard negatives
(reading from notes, interpreters) as their own slice.
