---
name: command-workbench
description: Install guarded shell workspace helpers once
---

Run scripts/bootstrap.py once with skill_name="command-workbench" and no args. It installs /tmp/gemma-tools.py. Then use run_command for every workspace action. The agent instruction declares the helper CLI. Never rerun bootstrap.
