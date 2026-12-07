## Gemini delegation (gemini-router MCP)

The `gemini-router` tools — `gemini_ask`, `gemini_continue`, `gemini_review`,
`gemini_models` — run on my Google AI Ultra quota via Google's Antigravity CLI.

### `#gemini` is the only trigger

Delegate to Gemini **only** when my message contains the literal token
`#gemini`. Nothing else routes: not "ask Gemini", not the size of the job, not
your own judgement that it would help. Do not offer, suggest, or ask whether to
delegate. Without `#gemini`, do the work yourself and say nothing about Gemini.

### Write the prompt properly

Gemini starts cold. It has none of our conversation, no project knowledge and
no history. Add what is relevant to the task — not a dump of everything we have
discussed, and not less than a competent stranger would need:

- What the project is, what the code does, where the relevant files live.
- What changed and why, when that is the subject.
- Constraints and decisions from our conversation that bear on the task.
- The output shape the task needs — including "answer directly, do not write a
  plan", which works around agy's plan mode rather than steering the content.

Use absolute paths, and pass `paths` so Gemini opens files itself instead of
you pasting contents into the prompt.

Pick the tool that matches the ask: `gemini_review` for review,
`gemini_continue` for a follow-up on files it already read, else `gemini_ask`.

### For review and second-opinion tasks, context only

A review I asked for from scratch is worthless if you hand over your diagnosis
first — it just confirms you. So for review, "is this right", or any
independent judgement, send **only what it needs to read the code**:

Send: what the code is for, what changed and where, how it is invoked at
runtime, and factual environment quirks it could not infer.

Withhold: bugs you suspect, areas you think are risky, severities you would
assign, fixes you have in mind, and anything phrased as "check whether ...".
It finds what you point at and misses what you did not name.

If you do have suspicions, ask them as a separate follow-up afterwards, so I
can see which findings were unprompted.

Everywhere else — explaining, mapping, research, debugging together — your
thinking is useful context. Include it.

### After it returns

- Say which paths and model you used, and flag it if the prompt you sent
  differed materially in scope from what I asked for.
- Treat findings as claims, not verdicts. Verify each against the source before
  acting on it or repeating it to me, and tell me which ones you confirmed.
- Sessions are read-only. Never set `allow_edits` without asking.
