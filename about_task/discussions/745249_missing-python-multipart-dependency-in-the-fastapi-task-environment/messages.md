# Missing python-multipart dependency in the FastAPI task environment

- id: 745249
- url: https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/745249

## unknown — 2026-10-02T19:56:12.583000 (+0)

Is omitting python-multipart from the provided wheels intentional or an oversight? FastAPI task fastapi_14616 uses Form(), but the offline sandbox has no python-multipart wheel, so the reproduction fails.
