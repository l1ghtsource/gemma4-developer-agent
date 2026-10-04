Topic #744272: Tool results reach the model double-JSON-encoded: a line of code with quotes turns into a wall of backslashes
  Author: Whisper Last
  Posted: 2026-09-29 07:18:38.207000
  Votes: 6  Comments: 6

While reading our local traces (official swegemma 0.2.7 + adk-submission 0.2.11 + the wheelhouse vLLM 0.19.1), we noticed that every tool result reaches the model JSON-encoded twice. For code with quotes or backslashes it becomes hard to read. Here is one real read_file result, tabulate.py lines 140-170.

The file:

LATEX_ESCAPE_RULES = {r"&amp;": r"\&amp;", r"%": r"\%", r"$": r"\$", r"#": r"\#",
                      r"_": r"\_", r"^": r"\^{}", r"{": r"\{", r"}": r"\}",
                      r"~": r"\textasciitilde{}", "\\": r"\textbackslash{}",
                      r"&lt;": r"\ensuremath{&lt;}", r"&gt;": r"\ensuremath{&gt;}"}


What Gemma 4 actually sees in the tool message (same four lines):

LATEX_ESCAPE_RULES = {r\\\"&amp;\\\": r\\\"\\\\&amp;\\\", r\\\"%\\\": r\\\"\\\\%\\\", r\\\"$\\\": r\\\"\\\\$\\\", r\\\"#\\\": r\\\"\\\\#\\\",\\n                      r\\\"_\\\": r\\\"\\\\_\\\", r\\\"^\\\": r\\\"\\\\^{}\\\", r\\\"{\\\": r\\\"\\\\{\\\", r\\\"}\\\": r\\\"\\\\}\\\",\\n                      r\\\"~\\\": r\\\"\\\\textasciitilde{}\\\", \\\"\\\\\\\\\\\": r\\\"\\\\textbackslash{}\\\",\\n                      r\\\"&lt;\\\": r\\\"\\\\ensuremath{&lt;}\\\", r\\\"&gt;\\\": r\\\"\\\\ensuremath{&gt;}\\\"}


Each " in the file becomes \\\", each backslash becomes \\\\, and each newline becomes \\n.

Where it comes from. 



The swegemma tools return a JSON string ({"status": "ok", "content": "..."}). Because the return value is not a dict, ADK wraps it as {"result": &lt;that string&gt;} (Gemini function responses must be dicts): that is the first level. - LiteLLM then has to serialize the dict into the OpenAI content string, since OpenAI tool messages are strings: that is the second level. The Gemma 4 chat template finally puts the string verbatim into &lt;|tool_response&gt;response:read_file{value:&lt;|"|&gt;...&lt;|"|&gt;}&lt;tool_response|&gt;.


Why it matters.



edit_file requires old_string to match the file byte for byte, but the model only ever sees the escaped form. In our runs it regularly copies escapes into old_string and gets old_string not found. For example, in arrow/locales.py it wrote "\u064a\u0648\u0645" instead of the Arabic characters, twice in a row.

It costs extra tokens on every step, and on the 4xL4 scorer every step is precious.


A typical failure, and how often it happens. more_itertools/more.py, the model wants to edit chunked():



The file has: """Break *iterable* into lists of length *n*:

read_file showed it (inside the tool message) as: \\\"\\\"\\\"Break *iterable* into lists of length *n*:\\n\\n

The model un-escaped one level, not two, and sent old_string starting with: \"\"\"Break *iterable* ...

Result: Failed to replace: old_string not found. Ensure you're not escaping content incorrectly .... It sent the identical call again 43 s later and got the same error. The same task's edit to more.pyi (a line without quotes) went through on the first try.


Across our local runs, 62 of 299 edit_file calls failed with old_string not found. For 39 of them (in 18 different tasks) the cause is provably the escaping: un-escaping the model's old_string gives text that is present verbatim in what the model had just read. Python docstrings (""") are the most common trigger; the Arabic-locale case above is another.

Possible fixes (organizer side; submissions can't touch this layer):



Cheapest: have the swegemma tools return a dict instead of a JSON string. ADK then passes it through without the {"result": ...} wrapper, and the model sees a single level of escaping (\n instead of \\n).

Cleanest: also let the dict reach the chat template as a mapping (e.g. parse JSON tool content back into a dict before templating in vLLM). Gemma 4's format_tool_response_block then renders raw text inside &lt;|"|&gt; with no escaping at all.


Each piece of this chain is reasonable on its own. But submissions have no way to touch this layer (no custom tools, no pre- or post-processing of tool output), so the only lever we have is to spend prompt and training effort teaching the model to cope with backslashes. That feels somewhat removed from what this competition sets out to measure.   @ryanholbrook I don't know whether this is a bug or a feature, or whether it should be fixed, but we're happy to share full traces if that helps.

Comments:
├─ D A M (2026-10-02 13:32:23.253000) [+1]
│  Following up for anyone tracking this: the fix is live in the 09-30 wheelhouse. Tool results now reach the model as one level of JSON, and edit_file gained a fallback that retries the match with es...
├─ D A M (2026-09-30 02:31:45.007000) [+2]
│  Thanks for addressing this. One data point that may help choose between the two fixes proposed above: we held 30 real edit contexts fixed (same system prompt, issue, analyzer answer and a read_file...
├─ Ryan Holbrook (2026-09-29 14:03:21.077000) [+0]
│  Thanks for the report. Addressing now.
  ├─ MrMadsheep (2026-10-01 07:41:15.560000) [+1]
  │  hi, what's the latest on this? this has a major influence on how training data is generated, it's important to address before people sink too much time into this competition
    ├─ Ryan Holbrook (2026-10-01 17:53:47.807000) [+0]
    │  The latest wheelhouse should have this fixed.
├─ Shengkai Su (2026-09-29 09:36:06.070000) [+0]
│  I’ve encountered the same issue. In my view, the model is weak, and the harness environment and tools are also a bit problematic. However, I suspect this might be a "feature" (or you can call it a ...
