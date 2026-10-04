Topic #745028:  undeclared tool ends the task and discards the patch
  Author: Oleksii Zhukov
  Posted: 2026-10-01 20:37:47.668000
  Votes: 3  Comments: 4

Hi @ryanholbrook 

Currently when the model calls a tool that the submission does not declare, ADK's _get_tool raises ValueError("Tool '...' not found ...") (google/adk/flows/llm_flows/functions.py, google-adk 1.36.1). So the error propagates, the session ends through the except Exception path and the task scores 0 even if the agent had already made a correct edit.

The task message advertises tools regardless of what the submission declares: it always lists the read_file limits, and on tasks with graph data it recommends search_similar_code, get_code_neighbors and get_code_subgraph "for fast, targeted navigation". A submission that leaves those out, for example to save context, will still face the same issue since harness advertises tools to model and tested negative prompts won't stop it completely.

Also hallucinated tool name hits the same error, and quantized models invent tool names more often: one study I found measured AWQ 4-bit Gemma 4 31B inventing tool names about 2.5 times as often as full precision arXiv 2607.27275. 

One possible fix I propose is to return the error to the model as a tool result, which ADK supports through an on_tool_error_callback in the harness's plugin list, so the agent can correct itself. 

Also possible to build the task message's tool sections from the tools the submission actually declares in agent.yaml.

Would you consider either for the scorer?

Comments:
├─ Ryan Holbrook (2026-10-01 20:52:57.740000) [+1]
│  Yes, let me look into it and I'll implement something.
  ├─ [deleted] (2026-10-01 21:28:15.373000) [+0]
  │  [deleted]
├─ Whisper Last (2026-10-03 01:43:10.610000) [+0]
│  Hi @ryanholbrook, a quick follow-up: is a fix for this live on the scorer yet? The public wheelhouse is still the 09-30 build (adk_submission 0.2.12), so we can't tell from it. A data point in case...
├─ Joseph Arthur Koo (2026-10-02 01:59:25.510000) [+0]
│  A second trigger for the same failure class, seen in local runs of a skills-based submission with the official wheels (google-adk 1.36.1; swegemma 0.2.7 and adk-submission 0.2.12 from wheelhouse v2...
