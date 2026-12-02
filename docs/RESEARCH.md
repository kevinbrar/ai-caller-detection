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
