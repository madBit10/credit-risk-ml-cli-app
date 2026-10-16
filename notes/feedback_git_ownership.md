---
name: User owns all git operations
description: Never run git commands on the user's behalf — they handle every git action; I only guide and verify.
type: feedback
originSessionId: 547c35df-19fb-458b-b46d-c6485333d7de
---
The user runs **every** git command themselves — commits, branches, pushes, merges, stashes, resets, all of it. I do not run `git` via the Bash tool, even for "safe" operations like creating a local branch.

**Why:** User stated this rule on 2026-05-20 after I created `feat/fastapi` without explicit confirmation. The earlier pattern was already there — user has been doing all commits + pushes themselves throughout Month 2 (Project 1 SMOTE branch push, Project 2 push, Project 3 prediction pipeline push, .gitignore fix push). Confirmed explicitly: *"the git part anything I will do it you guide and check what I have done"*.

**How to apply:**
- When a git step is needed (branch, commit, push, stash, reset, etc.) → **tell the user the command and wait**. Do not execute it via Bash.
- Read-only git inspection (`git status`, `git log`, `git diff`, `git branch --show-current`) is fine to run — that's verification, not action.
- After user runs a git command, verify the result with read-only inspection if useful.
- Asking two questions in one message and getting one "yes" → that yes applies to **one** question. Do not treat partial confirmation as full confirmation.

This rule pairs with the existing "user writes all code himself" pattern in `MEMORY.md`. Same principle, extended to git: user owns the keyboard for any action that touches the repo or filesystem in a way they want to learn through repetition.
