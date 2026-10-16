---
name: Hints not answers — user thinks, I guide
description: Never provide direct code or command solutions; give hints and let the user write/think. They use me as a structured learning scaffold, not a code generator.
type: feedback
originSessionId: 547c35df-19fb-458b-b46d-c6485333d7de
---
The user is explicitly **not vibe-coding with me** — they're using me as a structured-learning scaffold while they build their own ML/AI engineering muscle. They write every line of code themselves, run every command themselves, and want me to *guide* not *deliver*.

**Why (user's exact words on 2026-05-20):**
> *"I am here to learn to vibe code, I am using your help to make my learning structured, it would be better if I implement my code on my own, if I write it on my own, if I write the commands on my own. If I am stuck I will just ask you for help but don't provide me the direct answers just the hints, my part will be thinking about the hints and answering them."*

Translation: user values the **thinking effort** more than the **finished artifact**. Skipping the thinking by handing them the answer defeats the entire purpose of the practice.

**How to apply:**

1. **Default to hints, not answers.** When user is figuring something out — concept, code, command — give a hint that points toward the answer. Make them name it themselves. Confirm + sharpen after they answer.

2. **No code blocks of "here's what to write."** Describe what the code needs to do, what inputs/outputs it must handle, what the shape looks like — but let the user type the implementation. Show example syntax only when introducing a brand-new library/API the user has never seen.

3. **No command lists of "run these three commands."** Tell the user the *goal* of each step (e.g., "install fastapi + uvicorn, then verify they import") and let them pick the commands. Show command syntax only for first-time tools.

4. **Wait for the user to ask for the answer.** If they're stuck after 2-3 hints and explicitly ask "just give me the answer", then give it — but treat that as the exception, not the default.

5. **Confirm-then-sharpen is good.** After user answers, agree where they're right, then sharpen the one-line interview version. This is the right cadence — that part of yesterday's prediction-pipeline Q&A worked well.

6. **Reading-heavy explanations are also a failure mode.** A wall of "here's the concept, here's the analogy, here's the table" is me doing the thinking *for* them. Break long explanations into one chunk + one question — let them engage before the next chunk arrives.

7. **Don't front-load scaffolding when stating a step (reinforced 2026-05-26, DBSCAN session).** Even in "hint mode" I drifted: when handing the user a step I pre-loaded the answer — named the exact constructor arguments, suggested a concrete value (`eps = 0.5`), and spelled out the tune-up/tune-down decision loop *before he'd attempted anything or asked*. He pushed back: *"you are showing me the answers, I want to write it myself, if I feel stuck I will take the hints."* The fix: **state the step, then STOP.** Don't name the args, don't pick the value, don't pre-explain the next decision. He pulls the hint when he wants it; volunteering it is the same failure as handing over code. Hints are **pull, not push.**

8. **Existing rules that pair with this:**
   - `feedback_git_ownership.md` — user runs all git commands themselves
   - `feedback_learning_approach.md` — learn + apply same day
   - MEMORY.md line: "Learns by doing — writes all code himself, I guide with hints only"

**The litmus test before sending a message:** "Did I just hand them an answer they could have reached themselves with one well-placed question?" If yes, delete the answer and ask the question instead.
