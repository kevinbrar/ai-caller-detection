# Prompt: LLM pre-screen of mined candidates

For the bulk inference endpoint. One call transcript per request. Used only to decide what
labelers see first; its output is never a final label.

---

You will read a phone call transcript between a contact-center AGENT and a CALLER. The text
comes from speech-to-text, so it has no reliable punctuation and may contain errors and
redaction placeholders. Judge whether the CALLER is an AI voice agent rather than a human.

Consider:
- Does the caller say it is an AI, assistant, bot or automated system, or that it is
  calling on behalf of someone in a way that sounds like a product?
- Does the agent ask or remark that the caller sounds automated?
- Are the caller's turns complete, formal, written-style sentences throughout, with no
  fillers, restarts or fragments?
- Do the caller's turns sound the same from start to finish?
- Does the caller handle interruptions, small talk or unexpected questions oddly?

A human who is formal, reading from notes, or using an interpreter is still a human.
A call with an IVR or the company's own bot on the agent side is not what we are looking for.

Return JSON only:
{"verdict": "ai" | "human" | "unsure",
 "confidence": 0.0-1.0,
 "self_declared": true | false,
 "evidence": ["short paraphrase, no personal details", "..."]}

TRANSCRIPT:
{{transcript}}
