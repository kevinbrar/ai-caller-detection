# Labeler guide

You will review calls and decide whether the **caller** was an AI voice agent.

## Labels

| Label | Use when |
|---|---|
| `ai_declared` | The caller states it is an AI, bot or automated assistant |
| `ai_undeclared` | You are confident the caller is an AI but it never says so |
| `human` | You are confident the caller is a person |
| `unsure` | You cannot tell. This is a valid and useful answer |
| `exclude` | Not a real customer call: test call, dead air, the company's own bot, too short to judge |

For training, `ai_declared` and `ai_undeclared` become 1, `human` becomes 0, the rest are left out.

## How to decide

- Read the whole call, not just the opening.
- Signs of AI: says so; perfectly formed sentences every turn; never interrupts; replies
  after the same pause every time; the agent comments on it; odd handling of an
  interruption or an off-script question.
- Signs of a human: fillers, restarts, trailing off, talking over the agent, side
  conversations, emotion that changes during the call.
- Not AI by itself: being formal, reading from notes, a strong accent, an interpreter, a
  professional who calls often.

## Also record

- The turn where you became confident (a number), if any.
- One line on why.
- Whether a human takes over or hands off during the call.

You will not be told why a call was selected. Some are random on purpose.
