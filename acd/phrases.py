"""Path 1: the caller says it is an AI. Also masks those phrases so that models
trained on self-declared calls learn timing and style, not the giveaway.

Uses spaCy's token Matcher rather than regex: a pattern is a list of word slots, so
variants ("i am" / "i'm" / "this is", optional modifiers) combine without being spelled
out, and the tokenizer already splits "i'm" and strips punctuation. Tokenizer only, so
it is fast enough to run over the whole archive.

Two tiers:
- STRONG: the caller states it is an AI. `declares()` is true only for these.
- WEAK: proxy wording a human may also use ("calling on behalf of"). Counted by
  `proxy_cues()` as a mining hint and masked, but never treated as a declaration.
Grow both from real hits; delete patterns that fire on humans.

Known risks: "this is an automated system" said about the agent's side matches STRONG;
reported speech ("the robot told me") is not handled; transcriber spellings of "AI" are
guessed.
"""
import spacy
from spacy.matcher import Matcher

_nlp = spacy.blank("en")

SUBJ = {"LOWER": {"IN": ["i", "this"]}}
BE = {"LOWER": {"IN": ["am", "'m", "’m", "m", "is", "'s", "’s", "are", "'re", "’re"]}}
DET = {"LOWER": {"IN": ["a", "an", "the", "your", "his", "her", "their"]}, "OP": "?"}
NEG = ["not", "n't", "no", "never"]
MOD = {"IS_ALPHA": True, "LOWER": {"NOT_IN": NEG}, "OP": "{0,2}"}   # "i am not a robot" must not match
AI = {"LOWER": {"IN": ["ai", "a.i.", "a.i", "artificial", "automated", "virtual", "digital", "robotic",
                       "bot", "robot", "chatbot", "voicebot", "computer", "machine"]}}
ROLE = {"LOWER": {"IN": ["assistant", "agent", "system", "caller", "model", "program", "service",
                         "representative", "helper", "concierge", "intelligence", "voice", "bot"]}}
ACT = {"LOWER": {"IN": ["calling", "acting", "speaking", "phoning", "contacting", "reaching", "authorized",
                        "authorised", "here"]}}
HUMAN = {"LOWER": {"IN": ["human", "person", "people"]}}

STRONG = [
    [SUBJ, BE, DET, MOD, AI, {**ROLE, "OP": "{0,2}"}],                                # i am an ai (voice assistant)
    [{"LOWER": {"IN": ["speaking", "talking", "chatting"]}}, {"LOWER": {"IN": ["with", "to"]}}, DET, MOD, AI, {**ROLE, "OP": "{0,2}"}],
    [SUBJ, BE, DET, MOD, {"LOWER": "a"}, {"LOWER": "i"}, ROLE],       # transcribed as "a i assistant"
    [{"LOWER": "im"}, DET, MOD, AI, {**ROLE, "OP": "{0,2}"}],                          # "im an ai"
    [{"LOWER": "as"}, {"LOWER": "an"}, AI, {**ROLE, "OP": "{0,2}"}],                   # as an ai
    [AI, ROLE, {"IS_ALPHA": True, "OP": "?"}, ACT],                                # ai assistant (named x) calling
    [{"LOWER": {"IN": ["language", "ai"]}}, {"LOWER": "model"}],
    [{"LOWER": {"IN": ["powered", "generated", "operated"]}}, {"LOWER": "by"}, DET, AI],
    [{"LOWER": {"IN": ["i", "this"]}}, BE, {"LOWER": {"IN": ["not", "n't"]}}, DET, MOD, HUMAN],   # i am not a real person
    [{"LOWER": {"IN": ["not", "n't"]}}, DET, {"LOWER": {"IN": ["real", "live", "actual"]}}, HUMAN],
]
WEAK = [
    [ACT, {"LOWER": "out", "OP": "?"}, {"LOWER": "on"}, {"LOWER": "behalf"}, {"LOWER": "of"}],
    [{"LOWER": "on"}, {"LOWER": "behalf"}, {"LOWER": "of"}, DET, {"LOWER": {"IN": ["client", "customer", "user", "member"]}}],
    [ROLE, {"LOWER": {"IN": ["for", "of", "to"]}}, {"LOWER": {"IN": ["mr", "mr.", "mrs", "mrs.", "ms", "ms.", "miss", "my"]}}],
    [{"LOWER": "my"}, {"LOWER": {"IN": ["client", "user", "principal"]}}],
    [{"LOWER": {"IN": ["authorized", "authorised"]}}, {"LOWER": "to"}, {"LOWER": {"IN": ["act", "speak", "call"]}}],
]

_m = Matcher(_nlp.vocab)
_m.add("STRONG", STRONG)
_m.add("WEAK", WEAK)


def _hits(text):
    doc = _nlp(str(text))
    return doc, [(_nlp.vocab.strings[i], s, e) for i, s, e in _m(doc)]


def declares(text):
    return any(k == "STRONG" for k, _, _ in _hits(text)[1])


def proxy_cues(text):
    return any(k == "WEAK" for k, _, _ in _hits(text)[1])


def mask(text):
    """Remove every matched span, strong or weak."""
    doc, hits = _hits(text)
    drop = {i for _, s, e in hits for i in range(s, e)}
    return "".join(t.text_with_ws for t in doc if t.i not in drop).strip()
