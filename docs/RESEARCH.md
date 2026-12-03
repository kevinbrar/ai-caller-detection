# Research notes

From about ten searches reading abstracts and vendor pages in late 2026, plus background
knowledge. Not a systematic review. Items without a link are reading pointers to verify.

## State of the field

| Layer | Closeness to our case | State |
|---|---|---|
| AI callers in contact centers, vendors | Same problem, audio-first | Early products; no published accuracy for transcript-side methods |
| AI callers, academic | Same problem, audio probes | First workshop-level papers |
| Transcript + timing only | Exactly our case | Nothing found in public |
| Human vs LLM spoken transcripts | Adjacent | Active, mixed results, no reliable detector |
| Turn-taking timing of voice agents | Adjacent; written to make agents sound human | Well measured; their goal is to close the gap we exploit |
| Sequential decisions, rare-positive mining | Generic tools | Mature |

So: no recipe to copy, our own EDA is worth more than more reading, and the timing signal
is real today but is what voice-agent builders are working to remove.

## Links

Industry
- ASAPP, detecting AI voice agents: https://www.asapp.com/blog/how-asapp-detects-ai-voice-agents
- Pindrop BotStopper: https://www.pindrop.com/botstopper
- Pindrop launch note: https://www.pindrop.com/company-news/pindrop-launches-pindrop-botstopper-technology-to-detect-ai-voice-agents-for-the-enterprise

AI-caller detection and spoken-text detection
- HEARD (audible distortion probes): https://dl.acm.org/doi/10.1145/3843205.3845629
- Human vs LLM spoken conversations: https://pmc.ncbi.nlm.nih.gov/articles/PMC12401190/
- HANSEN spoken-text benchmark: https://doi.org/10.48550/arxiv.2310.16746
- Transcript-only fake-speech features: https://www.mdpi.com/2076-3417/16/9/4176
- Spoken disfluency detection: https://arxiv.org/abs/2409.10177

Timing
- Human/AI turn-taking timing: https://arxiv.org/abs/2610.08683
- Voice-agent timing: https://www.semdial.org/anthology/Z25-Barthel_semdial_3315.pdf

Sequential decisions
- SPRT-TANDEM (correlated observations, learned likelihoods): https://arxiv.org/abs/2006.05587
- Early detection with learned stopping: https://aclanthology.org/N19-1163.pdf

Rare-positive mining
- Positive-unlabeled learning, two-step: https://lirias.kuleuven.be/handle/20.500.12942/729228
- Labeling functions (weak supervision): https://snorkel.ai/blog/snorkel-labeling-functions-use-cases/
- Similarity search for rare concepts: https://snorkel.ai/blog/data-selection-for-data-centric-ai-coative-ai-ceo/

## Theory in brief

**Sequential testing (Wald, 1945).** Sum per-turn log-likelihood ratios and stop at an
upper or lower threshold. Thresholds follow from target error rates:
`A ~ log((1-beta)/alpha)`, `B ~ log(beta/(1-alpha))`. Time to decide is roughly threshold
divided by average evidence per turn. A low prior (rare AI) pushes the AI threshold away.
Turns are correlated and likelihoods are learned, so naive sums are overconfident. CUSUM
(Page, 1954) floors the sum at zero to detect a change mid-call. The neighbouring field is
early time-series classification.

**Rare-positive mining.** Positive-unlabeled learning (Elkan and Noto, 2008; Kiryo et al.,
2017) assumes positives were labeled at random; ours were not, so trust rankings, not
probabilities. Early on, label what is most likely positive (active search), not what the
model is least sure of (active learning picks negatives when positives are rare). Anomaly
detection finds unusual, which is not the same as AI. Estimate prevalence and recall only
from a random sample; measure precision in the top k sent to labelers; the feedback loop
(finding only more of what was already found) is the main risk.

**Audio anti-spoofing (parked).** Benchmarks: ASVspoof since 2015. Classic: spectral
features (LFCC, CQCC) into a small network, CPU friendly. Current: raw-waveform networks
(RawNet2, AASIST) or a pretrained speech encoder with a small head. Metric: equal error
rate. Weak on unseen synthesis engines and on narrowband compressed phone audio. Prosody
and rhythm features overlap with our timing features.

## Tool choices for the features

Each feature family uses an established tool or scheme. All install with pip, no admin
rights. Compared on robustness, extensibility and ease of use; timings measured on CPU.

| Area | Compared | Chosen | Why |
|---|---|---|---|
| Speech-versus-writing style | biberplus, LFTK (200+ generic features), pystylometry | **biberplus** | Implements Biber (1988), the standard feature set for separating spoken from written language. About 4 ms per turn. We use the Dimension 1 features; the other ~70 tags are one line away in `features.biber_counts` |
| Disfluency | deep-disfluency (Python 2.7), joint disfluency parser and disfluency-constituency-parser (need a BERT checkpoint), lexicon | **Switchboard annotation scheme as a lexicon** | Standard taxonomy (filled pause, editing term, discourse marker, restart) with one rate each. The neural taggers are the upgrade path if lexicon rates show signal |
| Syntax | TextDescriptives, LFTK, TAASSC (not on pip), hand-rolled | **TextDescriptives** | Maintained; dependency distance in one pipeline step. More of its components (readability, POS proportions, coherence) can be switched on by name |
| Vocabulary variety | lexical-diversity, lexicalrichness | **lexical-diversity, MATTR** | Plain type-token ratio falls with length; MATTR is stable from about 50 words, so it runs over the caller's words so far. lexicalrichness raises on short text |
| Function words | NLTK, scikit-learn and spaCy stop lists; POS tags | **Closed-class POS tags for rates; spaCy's 326-word list to decide which words stay as words in `style_seq`** | Tags need no list. scikit-learn documents problems with its own list; NLTK's needs a separate download |
| Openers, endings, phrasing | Hand list; learned n-grams | **Learned: n-grams over function words + POS tags with turn-boundary markers, logistic regression** | Replaces a guessed opener list with what the data shows; readable weights |
| Declaration phrases | Regex, fuzzy matching, spaCy Matcher | **spaCy Matcher** | Patterns are lists of word slots, so variants combine and extend easily |
| Tagger and parser | spaCy, Stanza, UDPipe | **spaCy `en_core_web_sm`** | Roughly 10x faster on CPU by spaCy's published benchmarks; biberplus and TextDescriptives run on it. Trained on written text, so treat parse features on transcripts with care |

References
- biberplus: https://github.com/davidjurgens/biberplus
- Biber, D. (1988). Variation across Speech and Writing. Cambridge University Press.
- Switchboard disfluency stylebook (Meteer et al. 1995): https://staff.fnwi.uva.nl/r.fernandezrovira/teaching/DM-materials/DFL-book.pdf
- TextDescriptives: https://hlasse.github.io/TextDescriptives/
- lexical-diversity: https://github.com/kristopherkyle/lexical_diversity
- lexicalrichness: https://lexicalrichness.readthedocs.io/en/stable/
- LFTK: https://github.com/brucewlee/lftk
- Stylometric n-grams separating human and LLM text: https://arxiv.org/html/2405.14057
- Disfluency parser (upgrade path): https://github.com/pariajm/joint-disfluency-detector-and-parser
