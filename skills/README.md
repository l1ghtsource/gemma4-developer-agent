# Project skills

| Skill | Purpose |
|---|---|
| [gemma4-developer-agent/SKILL.md](gemma4-developer-agent/SKILL.md) | Main playbook: harness→prompts→tasks/teachers→training; cv_v1, experiment_v2, no early SFT |
| [kaggle-cli](kaggle-cli/SKILL.md) | Official Kaggle CLI reference |
| [nvidia-kaggle-skill](nvidia-kaggle-skill/SKILL.md) | Generic competition/kernel/discussion workflows; project decisions use the main skill |

Primary strategy: [active research](../about_task/gpt_research/deep-research-report.md).
Ready construction/curation tools: [data-tools.md](gemma4-developer-agent/data-tools.md).

The main skill has a repo-local discovery link at
`.agents/skills/gemma4-developer-agent`, pointing to the single maintained folder here.
Codex supports this discovery path and symlinked skill folders; see the
[official skill documentation](https://learn.chatgpt.com/docs/build-skills#where-codex-loads-local-skills).
Project AGENTS.md also explicitly routes competition work to the main skill.
Explicit invocation is `$gemma4-developer-agent`; if it is absent from the host's
skill list, read the canonical SKILL.md by path or refresh the host's skill discovery.
Other skill hosts need their own discovery configuration. No global install is made.

These are research-agent instructions. A Kaggle submission loads only the prompts
and deployment skills explicitly packaged/referenced by its declarative YAML.
All maintained project instructions are English.

KAGGLE_API_TOKEN belongs in ignored .env; see .env.example. Never log it.
