---
name: agents-use-opus
description: Which models to use for subagents in the quantum competition project
metadata:
  type: feedback
---
Launch subagents on Opus by default (user request 2026-11-15). On 2026-11-22 the user also allowed Fable agents ("you can use fable agent as well, research hard") and said token budget is not a concern.

**Why:** the user wants maximum research throughput; Opus agents repeatedly hit the shared 5-hour usage limit, so spreading work across Opus and Fable keeps tracks running.
**How to apply:** use Opus for the highest-value or most delicate tracks, Fable for additional parallel research tracks; resume agents after usage-limit resets. See [[quantum-competition-context]].
