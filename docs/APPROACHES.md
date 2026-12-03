# Approaches

The eleven basic approaches in this rig: what each one tests, the theory behind it, the
tool it uses, its limits, how to read its result, how to extend it, and how an LLM or
other ML technique could speed up data gathering for it (the "flywheel").

Layout:
- **Part A** is the summary: one row per approach.
- **Part B** is one section per approach, all with the same headings.

Everything here is hypothesis until the data confirms it. The rig was written without
seeing the data. The flywheel sections are proposals, not code in this repo; build one
only after the basic version of that approach has shown signal.

Shared terms
- *AUC*: chance that a random AI call scores higher than a random human call on a feature.
  0.5 = no separation. Rules of thumb used here, not established thresholds: above 0.75
  with declarations masked is real signal, below 0.6 is none.
- *Masked*: declaration phrases removed from the text before other features are computed.
- *Cheap LLM*: small model through the bulk endpoint, run on thousands of items.
  *Expensive LLM*: strongest available model, run on tens to hundreds of items.
- LLM output is never a label. It orders what humans review.

# Part A. Summary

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

# Part B. One section per approach

## 1. Declaration phrases

**What it is.** Pattern matching on caller turns for statements such as "I am an AI
assistant calling on behalf of". Code: `acd/phrases.py`.

**Hypothesis.** Some share of AI callers announce themselves, because many vendors and
some laws require disclosure.

**Theory**

| Idea | What it says | Consequence here |
|---|---|---|
| High-precision rule | A rule can be nearly always right when it fires while firing rarely. Precision and recall are separate | Use it to collect positives, never to conclude a call is human |
| Labeling function (weak supervision) | A rule is a noisy labeler with its own accuracy and coverage; several can be combined | This is the first; the LLM pre-screen is the second |
| Base rate | False hits = archive size x false-hit rate | On millions of calls a 0.1% false-hit rate can outnumber true hits; measure precision |
| Selection bias | Positives found by a rule are not a random sample of positives | The seed set is all honest agents; whether models carry over to quiet ones is the masked test |
| Label leakage | If the feature that made the label is visible in training, the model learns only that | Matched phrases are removed before other features are computed |

Measuring: precision = read a random 100 hits (95 correct gives a plausible range of about
89-98%). Recall cannot be read from hits; partial checks are how many confirmed calls fire
and how many AI calls in the uniform-random sample did not fire.

**Tools**

| Option | Trade-off |
|---|---|
| Regex | Every variant spelled out; hard to read and extend |
| **spaCy token Matcher (used)** | A pattern is a row of word slots, so variants combine on their own. Tokenizer only, fast over an archive |
| Fuzzy matching (rapidfuzz) | Catches transcriber misspellings; more false hits |
| Embedding similarity, LLM | Catches paraphrases; slower, less transparent. See the flywheel |

Two tiers: STRONG (states it is AI) and WEAK ("on behalf of", "my client"; humans say
these too, so it is only a mining hint).

**Limitations**
- Written blind: transcriber spellings of "AI" ("a i", "A.I.") are guessed.
- Reported speech ("the robot told me") is not handled. Negation is ("I am not a robot").
- "This is an automated system" said about the agent's side counts as a declaration.
- Redaction may delete words inside a phrase.
- Trivially evaded; its value is seeding, not defence.
- Recall stays roughly unknown until the random sample is labeled.

**Reading the result.** Many confirmed hits: Task 1 has its seeds. Few hits: honest agents
are rare; seed from timing-based mining instead. Mostly human hits: keep the strong tier only.

**Extensions.** Patterns grown from real hits; agent-side cues ("are you a real person",
needs agent text); fuzzy matching if misses are spelling.

**Flywheel**

| Step | Tool | Cost | What it does |
|---|---|---|---|
| 1. Seed | Matcher + confirmed calls | Free | Starting list of approved declaring turns |
| 2. Search | Sentence embeddings, nearest neighbours | Cheap, no LLM | Embed approved turns and the first 3-5 caller turns of every call; pull the most similar turns the matcher missed |
| 3. Judge | Cheap LLM | Low: step-2 candidates only | "Is the speaker saying that they themselves are an AI or automated system? yes / no / unsure, and quote the words." |
| 4. Generalise | Expensive LLM | Tiny | Groups confirmed new phrases and proposes Matcher patterns; reads the full call for "unsure" |
| 5. Approve | Human | Minutes per round | Accepted patterns go into `phrases.py` and the approved list |
| 6. Repeat | | | Stop when a round adds almost no new phrasings |

- Search before LLM because declarations are rare; embeddings cut the archive to a few
  thousand candidates. First turns only, because agents declare early (check on confirmed calls).
- The judge covers the matcher's weak spots: negation, reported speech, talk about the phone menu.
- The matcher stays the end product: free, instant, readable.
- Non-LLM alternative for step 2: word sequences far more frequent in the opening turns
  of confirmed calls than in random calls. Surfaces reused vendor scripts.
- Track per round: new phrasings, judge agreement with a human on 50, calls added.
- Limits: it only widens the honest tier. Each round searches near what is known; an
  expensive LLM can write 50 varied declarations as extra search queries (never as training
  data). Every new phrase must also be masked. Open-source embeddings
  (sentence-transformers) pull in PyTorch, about 2 GB; an embeddings endpoint is lighter.

## 2. Response timing

**What it is.** `gap_ms` (silence between the agent finishing and the caller starting),
`overlap` (caller starts before the agent ends), `words_per_sec`, and the spread of each
across the call. Code: `features.turn_features`.

**Hypothesis.** A transcribe-generate-speak pipeline adds a processing delay before every
reply, with little variation, and does not talk over the agent. Humans answer fast, slow
and on top of the agent.

**Theory**

| Idea | What it says | Consequence here |
|---|---|---|
| Turn-taking (conversation analysis) | Human gaps between turns centre near 200 ms with a long tail and frequent overlap; people start planning before the other finishes | A floor of several hundred ms with no overlaps is not human-like |
| Mean versus spread | A process with fixed latency has low variance; humans have a skewed, wide distribution | `gap_ms_std` and the overlap rate may separate better than the mean gap |
| Robust statistics | Gap distributions are skewed with outliers (holds, lookups) | Prefer medians and percentile spreads to mean and standard deviation when extending |
| Conditional timing | Human gap depends on question difficulty; pipeline delay depends on reply length | Gap as a function of the agent's turn is a later, sharper feature |
| Measurement error | Features are only as good as the turn timestamps | Check human gaps look plausible before believing anything |

**Tools.** pandas only. No library is needed or better: the raw material is two timestamps.
Voice-activity detectors and aligners would need audio, which is out of scope.

**Limitations**
- Assumes the row before a caller turn is the agent turn it answers. Split turns,
  consecutive caller rows or missing agent rows break it.
- Timestamps come from the speech-to-text black box; its segmentation may add jitter or
  merge overlaps away.
- Human delays also happen: looking up an account number, hold, speakerphone, interpreters.
- Voice-agent builders are working to remove exactly this gap, so the signal should weaken.
- Needs several turns; spread is undefined on one.

**Reading the result.** Separates when masked: strongest production feature, needs no text.
Does not: timestamps too coarse or agents already tuned. Human gaps implausible (no
negatives, clumps at round numbers): timestamps unusable, fix or drop.

**Extensions.** Median and inter-quartile range; gap regressed on agent turn length and
whether it was a question; gap after an interruption; within-turn pauses if word-level
timestamps exist.

**Flywheel.** LLMs add almost nothing to the feature itself: it is arithmetic on
timestamps, and LLMs are poor at reading numbers. What helps:
- **Filter, then LLM.** Rank the archive by low gap spread and zero overlaps (free), then
  send only the top slice to the cheap LLM pre-screen. Timing becomes the cheap first stage
  that makes the LLM affordable, and it finds agents that never declare.
- **Clustering (no LLM).** Cluster calls on their gap distribution. A tight cluster of
  near-identical delays suggests one vendor's pipeline; label a few calls per cluster and
  propagate the review priority, not the label.
- **Human-only density model.** Fit the gap distribution on random calls; rank by how
  unlikely a call's gaps are under it.
- **Expensive LLM, small use.** Explain the false positives in a sample (hold, lookup,
  interpreter) so those situations can be excluded by rule.

## 3. Disfluency

**What it is.** Rates per word of filled pauses ("um"), editing terms ("I mean", "sorry"),
discourse markers ("you know", turn-initial "well"), restarts (immediate repeats of 1-3
words), and whether a turn is only a response token ("yeah", "okay"). Code:
`acd/lexicons.py`, `features.style_features`.

**Hypothesis.** Speech composed live shows its planning: hesitations and self-repairs. Text
generated then spoken does not, unless added on purpose.

**Theory**

| Idea | What it says | Consequence here |
|---|---|---|
| Repair structure (Shriberg; Switchboard scheme) | A disfluency has a part to be replaced, an optional editing term, and the repair: "it was [uh] it was" | Categories get separate rates; restarts are structural, fillers lexical |
| Base rate in speech | Roughly 5-6 disfluencies per 100 words in spontaneous conversation | Humans should be clearly above zero. If not, the transcriber strips them |
| Rates on short turns | A rate over 3 words is mostly noise; many turns have a count of zero | Read call-level means; trees handle the zeros |
| Ambiguity | "like", "so", "well" are usually ordinary words | Single-word markers count only at turn start or after another marker |

**Tools**

| Option | Trade-off |
|---|---|
| Hand list of a few words | What the first version had; a toy |
| **Switchboard categories as a lexicon + spaCy PhraseMatcher (used)** | Standard taxonomy, one rate per category, transparent, no model |
| deep-disfluency | Incremental tagger, but Python 2.7 era |
| Joint disfluency parser, disfluency-constituency-parser | Accurate on Switchboard; need a BERT checkpoint download. The upgrade path |

**Limitations**
- The transcriber may delete or normalise fillers. This is the first thing to check.
- Only exact-repeat restarts are caught; "i want to, i need to" is missed.
- Voice agents can insert fillers; inserted ones may be oddly regular (see sameness).
- Redaction placeholders can look like repeats.
- Fluent humans (reading notes, professionals) score low.

**Reading the result.** Separates: cheap, readable per-turn evidence. Human rates near
zero: transcriber strips them, drop the lexical rates and keep restarts. Restarts separate
but fillers do not: move to a trained tagger.

**Extensions.** Trained disfluency tagger; position of fillers (humans: clause starts);
variety of fillers per call; transcriber spellings added to the lexicon.

**Flywheel**
- **Lexicon growth (cheap LLM).** Sample human turns, ask "list every hesitation, filler
  or self-correction in this turn, quoted". Count what comes back; add frequent items and
  the transcriber's spellings to `lexicons.py`. Same loop as approach 1, for a word list.
- **Silver tags (expensive LLM, small).** Tag restarts and repairs in a few thousand
  turns, then either check the lexicon's recall against them or train a small tagger on
  them. This reaches repairs the exact-repeat rule cannot.
- **Mining.** Long calls with zero disfluencies across many words are candidates; the
  rate is free to compute over the archive.
- **Where LLMs do not help.** Judging "is this human" from fillers alone; an LLM will
  over-trust them, and they are the easiest mark to fake.

## 4. Register (spoken versus written style)

**What it is.** Per-word rates of the features Biber (1988) found to separate
conversation from planned, informational text: on the "involved" side private verbs
("think", "know"), contractions, that-deletion, first and second person, hedges,
emphatics, "it", present tense; on the "informational" side nouns, prepositions,
adjectives, nominalisations, passives, longer words. Columns `b_*`, `mean_word_len`.
Code: `features.biber_counts` via `biberplus`.

**Hypothesis.** A language model's turns sit toward the written, informational pole even
when spoken aloud. This is the core "written style" bet.

**Theory**

| Idea | What it says | Consequence here |
|---|---|---|
| Multidimensional analysis (Biber) | Co-occurring grammatical features form dimensions; Dimension 1 runs from face-to-face talk to official documents | We use its feature list, validated across many corpora, instead of guessing |
| Many weak features | Each rate is noisy on a short turn; the direction they share is the signal | Judge the family, not one column |
| Multiple comparisons | 28 features x mean and spread = 56 tests; some will look good by chance | With few positives, trust agreement in direction, not single p-values |
| Confound with length and topic | Long turns have more nouns; billing calls have different nouns | Check against `n_tokens` and call reason |

**Tools**

| Option | Trade-off |
|---|---|
| **biberplus (used)** | Implements Biber's tags plus extras on spaCy; about 4 ms per turn on CPU; MIT |
| LFTK | 200+ generic readability and count features; not aimed at speech versus writing |
| pystylometry | Authorship-oriented |
| Hand-picked POS ratios | What the first version had |

Only Dimension 1 features (plus nominalisations and passives) are switched on. The other
~70 tags are available from the same call.

**Limitations**
- The tagger is rule-based over a parser trained on written text; unpunctuated, lowercase
  transcripts will mis-tag some items.
- biberplus does not count "'s" as a contraction.
- Formal humans and people reading notes look "written".
- Voice agents prompted to be casual move toward the involved pole.
- Rates are not length-controlled.

**Reading the result.** Several features agree in direction when masked: the written-style
bet holds. Separation disappears within turn-length bins: it was length. No separation:
agents already sound conversational; rely on timing and sameness.

**Extensions.** One fitted spoken-written score (logistic regression on the `b_*` rates,
or Biber's own dimension scores via biberplus); remaining tags; length-residualised rates.

**Flywheel**
- **Style judge (cheap LLM).** Rate each caller turn 1-5 from "spontaneous speech" to
  "written text read aloud", ignoring topic. Use the per-call average as one more ranking
  column for mining. It sees style cues the tags miss.
- **Distil (ML).** Train a small model on the `b_*` features to predict that rating. If it
  fits, the LLM's judgement is now a free CPU score over the whole archive; if it does not,
  the residual shows what the features are missing.
- **Feature discovery (expensive LLM).** Give it 50 confirmed AI turns and 50 human turns
  (masked) and ask what differs in wording. Each answer is a hypothesis to turn into a
  countable feature and test, not a finding.
- **Caution.** LLM style ratings are biased toward calling fluent or non-native speakers
  "written". Check the rating on known humans before ranking with it.

## 5. Syntax

**What it is.** `dep_distance` (mean distance in words between a word and its grammatical
head), `subord_rate` (subordinate clauses), `cconj_rate` ("and/but" chaining), `fragment`
(no finite verb), `dangling_end` (turn ends on "the", "to", "and"), `function_word_rate`,
`pron_ratio`, `n_tokens`. Code: `features.style_features`, `textdescriptives`.

**Hypothesis.** AI turns are complete, nested sentences that restate their nouns. Human
turns are fragments, trail off, chain clauses with "and", and lean on pronouns.

**Theory**

| Idea | What it says | Consequence here |
|---|---|---|
| Dependency distance (Liu; Gibson) | Longer head-dependent distances mean more held in memory; speech keeps them short | A higher mean suggests planned text |
| Fragments and ellipsis | Conversation is full of non-sentence turns ("yeah the one on main") | `fragment` and `response_only` should be common in humans |
| Function words (stylometry) | Closed-class words are frequent, topic-free and hard to control consciously | Their rate is a style marker; their sequences are used in approach 8 |
| Length confound | Almost every syntax measure grows with turn length | Any result must survive a length control |
| Parser domain shift | Parsers trained on written text degrade on speech | Treat parse features as noisy; prefer tag-based ones when they agree |

**Tools**

| Option | Trade-off |
|---|---|
| **TextDescriptives (used, dependency distance)** | Maintained spaCy component; more metrics can be switched on by name |
| **spaCy tags and parse (used, the rest)** | Closed-class tags need no word list |
| TAASSC | Richest syntactic-complexity set, but not on pip |
| Stanza, UDPipe | Comparable accuracy, much slower on CPU |

**Limitations**
- Parser noise on unpunctuated transcripts; sentence boundaries are unreliable.
- The transcriber's turn segmentation decides what a "fragment" is.
- Length drives most of these.
- Redaction placeholders distort tags.

**Reading the result.** Survives length bins: structure adds to register. Tracks `n_tokens`
one for one: keep `n_tokens`, drop the rest. `fragment` separates but parse features do
not: parser is too noisy here; stay tag-based.

**Extensions.** Residuals after regressing on `n_tokens`; clauses per turn; a parser
trained on conversational data; vague nouns ("thing", "stuff").

**Flywheel**
- **Mostly no LLM.** These are deterministic counts; an LLM computing them is slower and
  less reliable than a parser.
- **Parser audit (expensive LLM, tiny).** On 100 turns, have it judge whether the parser's
  "fragment" and clause calls are right. Tells you whether to trust the family at all.
- **Length-matched review (no LLM).** When building review batches, pair each candidate
  with human calls of similar turn lengths, so labelers and models do not learn "long = AI".
- **Hard negatives (cheap LLM).** Find humans who read from notes or speak formally ("does
  this caller sound like they are reading?"); label a batch as negatives. They are worth
  more than random humans for this family.

## 6. Vocabulary variety

**What it is.** `mattr`: moving-average type-token ratio (share of distinct words in each
50-word window, averaged) over all of the caller's words so far. Code:
`features._running_mattr`, `lexical-diversity`.

**Hypothesis.** Direction unknown. AI may be more varied (wide vocabulary, no repeats) or
less (re-using the same polite frames). Included because it was in the original gut list.

**Theory**

| Idea | What it says | Consequence here |
|---|---|---|
| Type-token ratio falls with length | More words, more repeats | Plain TTR compares lengths, not speakers |
| Length-robust measures (MATTR, MTLD, HD-D) | Fixed windows or thresholds remove most of the length effect | MATTR chosen; stable from about 50 words |
| Minimum sample | Below the window size there is no estimate | The feature is empty early in a call and on short calls |
| Call-level, slow | It needs accumulated text | It cannot contribute to the first turns of a decision |

**Tools**

| Option | Trade-off |
|---|---|
| **lexical-diversity (used)** | Takes a token list, returns MATTR, MTLD, HD-D; no errors on short input |
| lexicalrichness | Same measures; raises on short text; takes raw strings |
| Hand-rolled TTR | Length-dependent |

**Limitations**
- Many calls have fewer than 50 caller words, so coverage may be low.
- Topic and redaction placeholders affect it (a caller spelling an address).
- Sign is a guess; the tree models do not need it, but the mining score does.

**Reading the result.** Separates on calls over 50 words: a slow, call-level signal for
long calls. Mostly empty: discard. Separates in the unexpected direction: flip the sign in
`features.SIGN`.

**Extensions.** MTLD and HD-D; smaller window; variety of openers rather than of all words.

**Flywheel**
- **LLMs do not apply to the measure.** It is a count.
- **Post-call mining only.** Useful as one column when ranking long calls; no role in
  early turns.
- **Related LLM use (cheap).** Ask whether the caller repeats the same sentence frames
  across turns. That targets the "less varied" version of the hypothesis directly and
  overlaps with sameness (approach 7); do it there, not here.

## 7. Sameness

**What it is.** The spread (`*_std`) of every per-turn feature across the caller's turns
so far. Code: `features.running_features`.

**Hypothesis.** A voice agent produces each turn by the same process, so its turns
resemble each other in delay, length and style. Humans drift: a short "yeah", then a long
ramble, then an interruption.

**Theory**

| Idea | What it says | Consequence here |
|---|---|---|
| Within-speaker variance | Variation inside one speaker is itself a trait | Low spread on many features at once is the mark |
| Estimating a spread | A standard deviation from 3 values is very noisy | Needs turns; weak early, stronger late |
| Mean-variance coupling | Rates near zero have small spread automatically | An AI with zero fillers has zero filler spread: not new information. Compare spread with the mean |
| Hard to fake | Adding fillers is one prompt; making every statistic vary like a human is not | The strongest candidate against lightly disguised agents |
| Change points | A human-to-AI handoff mid-call changes the spread | Decay in the accumulator, or CUSUM, handles it |

**Tools.** pandas expanding statistics. No library needed. Later: similarity between
consecutive turns.

**Limitations**
- Short calls give no estimate.
- Scripted humans (collections, verification) are also steady.
- Agent-driven calls (yes/no questions) make everyone look steady.
- Spread and mean are correlated for rate features.

**Reading the result.** Spread separates beyond what means explain: keep, and it argues for
the prefix model (10). Adds nothing over means: drop the `_std` columns from mining.

**Extensions.** Coefficient of variation; similarity of consecutive turns' tag sequences;
repeated openers; spread of the per-turn model score.

**Flywheel**
- **Template detection (ML, no LLM).** Embed or tag-sequence caller turns; within a call,
  near-duplicate turn shapes are sameness; across calls, near-duplicate opening turns
  reveal one agent calling many times. Clusters of calls with the same script are the
  cheapest way to get many positives from one label.
- **Cluster, label a few, review the rest first.** For each cluster, send 3-5 calls to
  labelers; if they are AI, move the whole cluster to the front of the review queue.
- **Cheap LLM.** "Across this caller's turns, does the style stay unusually uniform?" as a
  second opinion on top-ranked calls. Whole-call input, so use it on the shortlist only.
- **Expensive LLM, small.** Name what is repeated in a cluster (a sign-off, a sentence
  frame) so it can become a pattern.
- **Caution.** Cross-call clusters find high-volume vendors; do not let one vendor dominate
  the positive set. Cap calls per cluster.

## 8. Learned word and tag sequences

**What it is.** Each caller turn is rewritten with function words kept and every other
word replaced by its part-of-speech tag, with `<s>` and `</s>` at the ends
("<s> i would VB to VB a NN </s>"). A logistic regression on 1-3-grams of that sequence
scores each turn; scores are accumulated. Code: `features.style_seq`,
`model.ngram_trace`, `model.top_ngrams`.

**Hypothesis.** There are phrasing habits, openers and endings that separate the groups
and that nobody guessed in advance.

**Theory**

| Idea | What it says | Consequence here |
|---|---|---|
| Stylometry | Function-word and tag n-grams identify authors and, in recent work, LLM text | The standard topic-free representation |
| Topic masking | Replacing content words stops the model learning what the call is about | Without it the model learns "billing" not "AI" |
| Sparse linear models | Thousands of features, few positives: overfits | `min_df`, regularisation, and out-of-fold scoring by call are essential |
| Interpretability | Linear weights can be read | `ngram_top_weights.csv` is an EDA output, not only a model |
| Shortcut learning | The model takes the easiest cue: one vendor's script | Hold out by vendor or time when possible |

**Tools**

| Option | Trade-off |
|---|---|
| **scikit-learn TF-IDF + logistic regression (used)** | Simple, fast, readable weights |
| Hand list of openers | What the first version had |
| Character n-grams | Captures transcriber spellings too; less readable |
| Small text encoder | Stronger; needs more data; learns topic unless masked |

**Limitations**
- With 20-30 positive calls it will overfit; treat early results as a list of ideas.
- Declaration remnants not caught by the matcher leak in; check the top weights for them.
- Tag errors on speech add noise.
- A turn-level model; it cannot see sameness.

**Reading the result.** Top weights are style (openers such as "<s> certainly", full
clauses): new features, and promote good ones into explicit features. Top weights are
topic or one script: it found a shortcut; tighten masking or hold out that vendor.

**Extensions.** Character n-grams; feed its turn score into the tree models; small CPU
encoder once there are 1k+ positives.

**Flywheel**
- **Weights to patterns (expensive LLM, tiny).** Give it the top-weighted sequences with
  example turns; ask which are declarations in disguise, which are topic, which are style.
  Declarations go to approach 1's matcher; style ones become named features.
- **Active search (ML).** Score the archive with the current model, review the top, add
  labels, refit. This is the flywheel in its plainest form; keep the uniform-random
  stratum so it does not only find more of the same.
- **Silver labels for pretraining (cheap LLM).** LLM pre-screen verdicts on thousands of
  calls can train a first n-gram model to rank with. Evaluate only on human labels.
- **Caution.** Training on LLM verdicts teaches the model the LLM's biases. Use for
  ranking, then replace with human labels as they arrive.

## 9. Per-turn trees plus decayed sum

**What it is.** Gradient-boosted trees score each caller turn from its features. The
probability becomes log-odds, clipped to +-cap, and added to a running score that decays:
`S_t = decay * S_{t-1} + clip(evidence_t)`. A call is flagged when the score crosses a
threshold after at least `min_turns`. Code: `model.per_turn_trace`, `acd/aggregate.py`.

**Hypothesis.** Each turn carries weak evidence, and weak evidence adds up to a confident
decision within a few turns.

**Theory**

| Idea | What it says | Consequence here |
|---|---|---|
| Sequential probability ratio test (Wald) | Sum log-likelihood ratios; stop at thresholds set by target error rates; fewest observations on average | With decay 1 and no cap, this is that test |
| Decay | Forgets old evidence; bounds the score at cap / (1 - decay) | With decay 0.9 and cap 2 the ceiling is 20; thresholds must sit below it |
| Cap | Limits one turn's influence | "No single turn decides" |
| Correlated turns | Turns in a call are not independent, so summed evidence is overconfident | Thresholds must be tuned on held-out calls, not derived from the formula |
| Calibration | Tree probabilities are not true probabilities, especially with class weighting | Calibrate before reading the score as odds |
| Base rate | Training is balanced; production is not | Report flag precision at real prevalence |
| CUSUM | Same sum, floored at zero | Detects a handoff mid-call |

**Tools.** scikit-learn `HistGradientBoostingClassifier` (handles missing values, no
scaling), `StratifiedGroupKFold` by call. LightGBM or XGBoost are drop-in alternatives
with no expected gain at this size.

**Limitations**
- Decay, cap, thresholds and `min_turns` are placeholders.
- Per-turn features cannot see sameness.
- Short turns ("yeah") carry almost no evidence either way.
- Turn labels are inherited from the call; some turns of an AI call look human.
- Few positives: out-of-fold numbers have wide error bars.

**Reading the result.** Decides within about 5 turns at a low false-alarm rate: the
production shape works. Many undecided: evidence per turn is too weak; rely on 10 or
lower thresholds knowingly. High false alarms: look at which humans (hard negatives).

**Extensions.** Probability calibration; thresholds from target error rates checked on
held-out calls; fit decay and cap; CUSUM; monotonic constraints.

**Flywheel**
- **Active search.** Score the archive, review the top, retrain. The core loop of Task 1.
- **Uncertainty band (cheap LLM).** Calls whose final score ends between the thresholds
  are where a label teaches most. Send those to the LLM pre-screen to order them for
  humans.
- **Disagreement mining.** Calls where the model and the LLM pre-screen disagree are the
  most informative to label: either a model blind spot or an LLM error.
- **False-positive review (expensive LLM, small).** For flagged calls that labelers marked
  human, ask what kind of caller it was (interpreter, reading, professional). Builds the
  hard-negative slices.
- **Positive-unlabeled training (ML).** Treat random calls as unlabeled rather than
  human; trust the ranking, not the probability.
- **Caution.** The loop finds more of what it already finds. Keep the uniform-random
  stratum and track yield per stratum.

## 10. Prefix model on running statistics

**What it is.** One tree model scores the call at every caller turn from the running mean
and spread of all features over turns so far. Its log-odds is the score at that turn. Code:
`model.prefix_trace`.

**Hypothesis.** The call so far is more telling than any single turn, because sameness and
averages only exist across turns.

**Theory**

| Idea | What it says | Consequence here |
|---|---|---|
| Early classification of time series | Train on prefixes; trade accuracy against earliness | The same model serves every turn |
| Implicit aggregation | Averages replace the explicit sum | No decay: old turns never fade, so a mid-call handoff is diluted |
| Prefix imbalance | Long calls contribute more rows | Folds are by call; consider weighting by 1 / call length |
| Unstable early statistics | Mean of 1 turn, spread of 2 | `min_turns` guards the decision; early scores swing |
| Non-independence | Consecutive prefixes of a call are nearly identical rows | Never split by row |

**Tools.** Same trees and folds as approach 9.

**Limitations**
- Harder to explain a single decision than a sum of turn scores.
- No forgetting.
- 80+ inputs with few positives: overfits sooner than 9.
- Scores can jump between turns; nothing smooths them.

**Reading the result.** Beats 9 on false alarms or undecided share: sameness matters; keep
both. Matches 9: keep 9, it is simpler and more controllable.

**Extensions.** Feed 9's turn scores in as features; exponentially weighted running
statistics (decay inside the features); smooth the output with the same accumulator.

**Flywheel**
- **Post-call ranker.** The last-turn score is the best single ranking of whole calls for
  mining; use it in place of the hypothesis score once labels exist.
- **Shares the loops of 9** (active search, uncertainty band, disagreement mining).
- **Whole-call LLM read (cheap LLM).** The pre-screen sees the whole call, as this model
  does, so their disagreement is a like-for-like comparison.
- **Explanation (expensive LLM, small).** For top-scored calls, give it the feature values
  and the transcript and ask whether the transcript supports them; catches cases where a
  data problem (timestamps, redaction) drives the score.
- **No special LLM role beyond that.**

## 11. Label-free ranking

**What it is.** Two scores needing no labels. `hypothesis_score`: average percentile rank
of each feature in its hypothesised AI direction, plus low spread. `oddness`: isolation
forest on call features. Code: `mine.rank_calls`. `mine.label_batch` then draws about 65%
top-ranked, 20% random among model-flagged, 15% uniform random.

**Hypothesis.** AI calls sit at the extreme of the hypothesised directions, so sorting by
them puts AI calls near the top without any labels.

**Theory**

| Idea | What it says | Consequence here |
|---|---|---|
| Rank aggregation | Averaging percentile ranks is scale-free and robust | Each feature gets an equal vote, so wrong or redundant features dilute it |
| Anomaly detection | Isolation forest scores how easily a point is separated | Unusual is not AI: also bad audio, wrong numbers, very short calls |
| Positive-unlabeled learning | Unlabeled is not negative; under random labeling a classifier's score is proportional to the true probability | Our seeds are not random, so trust the ranking only |
| Active search versus active learning | With rare positives, label what is most likely positive first | The 65% stratum |
| Stratified sampling | Estimates need known sampling probabilities | The uniform-random stratum gives prevalence; weight strata back to their true shares |
| Precision at k | Share of the top k that is AI | The yield number to track per round |

**Tools.** pandas ranks; scikit-learn `IsolationForest`. Alternatives when labels exist:
PU methods (Elkan-Noto, nnPU, two-step), weak supervision (Snorkel-style label models).

**Limitations**
- Equal weights across about 40 features and their spreads.
- Signs are guesses; a wrong sign pushes AI calls down.
- Short calls are excluded.
- The feedback loop: only what ranks high gets labeled.
- Prevalence from a few hundred random calls has a wide range when AI is rare.

**Reading the result.** Top-ranked yield far above the random sample's: mining works
without labels. Equal to random: hypotheses or signs are wrong; reweight from the EDA.
Oddness finds junk: drop it or filter data-quality problems first.

**Extensions.** Weights from EDA separation; PU two-step training; a model fit on human
calls only; a label model over rules, LLM verdict and scores.

**Flywheel**
- **The cascade (the main cost lever).** Free scores over the whole archive, cheap LLM
  pre-screen (`prompts/02_llm_prescreen.md`) on the top few thousand, expensive LLM on
  the cheap model's "unsure", humans on what survives. Each stage cuts volume about 10x.
- **Combine labelers (weak supervision).** Declaration hit, hypothesis score, oddness,
  LLM verdict, cluster membership: a label model weighs them by how they agree, giving one
  better ranking than any alone.
- **Budget split.** Every round, keep the uniform-random share. It is the only source of
  prevalence, of misses, and of proof the flywheel is not circling one vendor.
- **Yield tracking.** Per round and per stratum: reviewed, confirmed AI, share. Shift
  budget toward the stratum with the best yield, never below about 10% random.
- **Diversity (ML).** Cluster the top-ranked calls and sample across clusters, so 500
  labels cover many agent types rather than one.
- **Caution.** An LLM pre-screen that is wrong in a consistent way removes the same kind
  of AI call every round. Send a small random slice of its "human" verdicts to labelers.

# Cross-cutting notes

- **What LLMs are for in Task 1:** ordering review queues, growing word lists and
  patterns, explaining errors, proposing features. Not labels, not the production model.
- **What stays human:** the label, and approval of every pattern added.
- **What makes a flywheel honest:** the uniform-random stratum, yield per stratum per
  round, a cap per cluster or vendor, and evaluation on human labels only.
- **Order to build flywheels:** 11's cascade first (it serves every approach), then 1's
  phrase loop, then 7's script clusters. The rest only where the EDA shows signal.
