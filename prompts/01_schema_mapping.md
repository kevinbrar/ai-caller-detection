# Prompt: map the real schema

Use with the pilot agent, which has data access.

---

Inspect the turn-level call table. Known columns: `AgentRecordingSessionID` (call ID) and
`RedactedText` (turn text). Find and report, with evidence from a few sample rows that you
describe without quoting customer content:

1. Is it one row per turn? If not, what is a row?
2. Which column says who is speaking, and which value marks the caller?
3. Which columns give turn start and end? Units? Same clock for both speakers?
4. How do overlaps, silences and very short turns appear?
5. Are there placeholders for redacted content? List the forms.
6. Any caller-number, call-reason, queue, date or duration columns useful for stratifying?
7. Anything that already hints at automated callers (flags, dispositions, agent notes)?

Then edit `acd/columns.py` so `load_turns` returns `call_id, turn_idx, is_caller, text,
start_ms, end_ms`. If the table lacks end times or speaker labels, say so and adapt
`acd/features.py` rather than inventing values. Run `python run_suite.py --turns <sample>`
on a few thousand calls and report the printed counts plus anything that looks wrong.
Do not commit data or outputs.
