Topic #745249: Missing python-multipart dependency in the FastAPI task environment
  Author: RISHAV KUMAR
  Posted: 2026-10-02 19:56:12.582000
  Votes: 0  Comments: 0

Is omitting python-multipart from the provided wheels intentional or an oversight? FastAPI task fastapi_14616 uses Form(), but the offline sandbox has no python-multipart wheel, so the reproduction fails.

No comments
