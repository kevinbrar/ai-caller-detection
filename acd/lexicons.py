"""Word lists for spoken-language features, organised by the Switchboard disfluency
annotation scheme (Meteer et al. 1995, "Dysfluency Annotation Stylebook for the
Switchboard Corpus"), the standard taxonomy for conversational speech:

  {F} filled pause      no content: "uh", "um"
  {E} editing term      flags a self-correction: "I mean", "sorry"
  {D} discourse marker  "you know", "well", "like"
  restart               the speaker backs up and repeats or replaces words (features.py)

RESPONSE_TOKENS are not disfluencies in that scheme (the stylebook excludes "uh-huh"
from fillers); they are short acknowledgements, kept apart because a turn made only of
them is a hallmark of live conversation.

How the speech-to-text system spells or drops these is unknown. Check real transcripts
and add its spellings here.
"""
FILLED_PAUSES = {"uh", "um", "er", "ah", "eh", "hm", "hmm", "mm", "erm", "uhm", "umm", "uhh", "ahh",
                 "huh", "oh", "ooh", "oops", "whoops", "ugh", "aw", "aww"}

EDIT_TERMS = ["i mean", "sorry", "excuse me", "pardon me", "no wait", "wait no", "oh wait", "hold on",
              "hang on", "let me think", "let me see", "let's see", "i'm sorry", "or rather", "well no",
              "scratch that", "what's it called", "how do you say", "what do you call it"]

DISCOURSE_MARKERS = ["you know", "you see", "i guess", "i think", "i suppose", "kind of", "sort of",
                     "kinda", "sorta", "or something", "or whatever", "and stuff", "and everything",
                     "and all that", "like i said", "to be honest", "basically", "actually", "anyway",
                     "anyways", "anyhow", "well", "so", "like", "right", "okay so", "now", "see", "look", "listen"]
# Single-word markers only count where they cannot be doing ordinary grammatical work:
# at the start of the turn or right after another filler/marker. "like" and "so" mid-clause
# are mostly a verb, preposition or conjunction.
BOUNDARY_ONLY = {"well", "so", "like", "right", "now", "see", "look", "listen", "actually", "basically"}

RESPONSE_TOKENS = {"yeah", "yes", "yep", "yup", "yea", "ya", "no", "nope", "nah", "okay", "ok", "k", "kay",
                   "alright", "right", "sure", "correct", "exactly", "mhm", "mm-hmm", "mmhmm", "mm", "hmm",
                   "uh-huh", "uh", "huh", "hm", "oh", "ah", "um", "great", "good", "fine", "cool", "gotcha",
                   "thanks", "thank", "you", "please", "hello", "hi", "hey", "bye", "goodbye", "sorry", "what", "pardon"}
