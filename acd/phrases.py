"""Path 1: the caller says it is an AI. Also masks those phrases so that models
trained on self-declared calls learn timing and style, not the giveaway."""
import re

# Starter list. Grow it from real transcripts; keep patterns specific to the caller
# describing itself (humans also say "is this a robot?").
DECLARATION_PATTERNS = [
    r"\b(i am|i'm|this is) (an? )?(ai|a i|artificial intelligence|automated|virtual|digital)( \w+)? (assistant|agent|system|caller)\b",
    r"\b(i am|i'm) an? (ai|a i|bot|robot)\b",
    r"\b(ai|a i|automated|virtual|digital) assistant (calling|acting|speaking) (on behalf of|for)\b",
    r"\b(calling|acting|speaking) on behalf of\b",
    r"\bassistant (for|of|to) (mr|mrs|ms|miss|my (client|user|customer))\b",
    r"\bi am not a (human|person|real person)\b",
]
_RE = re.compile("|".join(f"(?:{p})" for p in DECLARATION_PATTERNS), re.IGNORECASE)


def declares(text):
    return bool(_RE.search(text))


def mask(text):
    return _RE.sub(" ", text)
