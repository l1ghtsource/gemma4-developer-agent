# about_task

Competition intel for [gemma-4-developer-agent](https://www.kaggle.com/competitions/gemma-4-developer-agent).

| Path | Contents |
|---|---|
| `overview.md` | Overview pages via `kaggle competitions pages … --content` |
| `data-description.md` | Dataset description page |
| `rules.md` | Rules + foundational rules |
| `discussions_index.md` / `.json` | Index of all discussion topics |
| `discussions/<id>_<slug>/` | Full topic dump (`topic.md`, `topic.json`, `messages.md`, `messages.json`) |

Refresh CLI pulls (requires `KAGGLE_API_TOKEN`):

```bash
source .venv-kaggle/bin/activate
export KAGGLE_API_TOKEN=...
kaggle competitions pages gemma-4-developer-agent list --content
kaggle competitions topics list gemma-4-developer-agent
```
