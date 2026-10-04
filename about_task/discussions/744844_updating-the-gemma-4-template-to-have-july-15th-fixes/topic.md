Topic #744844: Updating the Gemma 4 template to have July 15th fixes
  Author: Amanie El-Hajj
  Posted: 2026-10-01 06:52:10.496000
  Votes: 1  Comments: 2

The competition model (gemma-4-31b-it-qat-w4a16-ct, version 2, files dated 2026-06-05) ships the
original chat_template.jinja. On 2026-07-15, Google replaced it in the same HF repo (google/gemma-4-31B-it-qat-w4a16-ct, commit 88c0905) with the canonical Gemma 4 template.

Google reports better tool-calling reliability with the refresh.

Submissions can't change the template: the harness starts vLLM without --chat-template and the generation config has no template field. Loops and malformed tool calls are a large share of failures for every agent here, so this would help all teams equally.

Would the organizers consider serving the updated template (or passing --chat-template) for scoring?

Weights are unchanged; it is a single-file swap.

Comments:
├─ Zacchaeus (2026-10-02 22:48:54.397000) [+0]
│  The July canonical template still has a turn-boundary bug for OpenAI-format messages where the assistant returns visible text together with tool calls.
│  
│  I reproduced this with commit 88c090599fb794...
  ├─ Amanie El-Hajj (2026-10-03 05:57:46.450000) [+0]
  │  Some errors are still expected with a 31B model, but at least an update will resolve the bigger ones that are already readily fixed.
