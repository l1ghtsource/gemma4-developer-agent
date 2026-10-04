Topic #742882: Is the swegemma harness available for local evaluation?
  Author: shimonDanziger
  Posted: 2026-09-23 21:47:08.957000
  Votes: 13  Comments: 12

HARNESS_README.md section 9 shows a local CLI command:
swegemma eval --tasks … --submission-dir starter_kit/sample_submission --sandbox docker
But the dataset has no swegemma, adk-submission, or adk-eval-core package, and no starter_kit folder. It only has docker/, sandbox/setup.py, and wheels/.



Will these packages be released (pip, GitHub, or a Kaggle dataset)?

If not, what is the recommended way to test a submission locally before submitting?
Thanks!

Comments:
├─ Ryan Holbrook (2026-09-24 10:45:26.967000) [+10]
│  Hi @shimondanziger,
│  
│  Here is a wheelhouse with the packages: Gemma 4 Developer Agent Wheelhouse.
│  
│  I'll post a notebook later today illustrating how to run everything on Kaggle.
  ├─ [deleted] (2026-09-25 14:24:09.787000) [+0]
  │  [deleted]
├─ yesterdays_rebel (2026-09-25 09:59:46.470000) [+0]
│  Hi @ryanholbrook, thanks for the wheelhouse! Is the "how to run everything on Kaggle" notebook still coming? Specifically:
│  
│  Test dependencies: the public wheelhouse lacks some packages the task tes...
  ├─ Opoku Emmanuel (2026-09-25 18:42:00.897000) [+0]
  │  I’m equally waiting. Let me know when you have it
    ├─ Ryan Holbrook (2026-09-25 18:42:51.693000) [+1]
    │  It's here: https://www.kaggle.com/code/ryanholbrook/getting-started-gemma-4-developer-agent
    ├─ yesterdays_rebel (2026-09-25 20:39:39.697000) [+0]
    │  @ryanholbrook 
    │  We're validating the public tasks with swegemma==0.2.7 using the official Docker verification path and the public competition wheels/.
    │  
    │  We've hit two environment issues and wanted to...
    ├─ Ryan Holbrook (2026-09-26 11:49:05.143000) [+0]
    │  Hi @irfanparaniya,
    │  
    │  Thanks for the report. I will look into it (likely on Monday). For now, I can verify at least that the evaluation metric correctly validates a gold-patch submission at 100%.
    ├─ rdeschamps (2026-09-26 21:00:50.320000) [+2]
    │  @ryanholbrook — follow-up with a completed Kaggle reproduction of the public evaluation environment problems.
    │  
    │  Thank you for confirming that the evaluation metric validates a gold-patch submission ...
    ├─ Ryan Holbrook (2026-09-27 11:12:58.517000) [+0]
    │  This may be a problem with the subprocess sandbox. I don't recall seeing these failures using the Docker sandbox. The private Docker sandbox uses the same base image but installs a different set of...
    ├─ yesterdays_rebel (2026-09-28 19:16:11.890000) [+0]
    │  @ryanholbrook - Did you get a chance to look at this?
├─ [deleted] (2026-10-03 11:42:13) [+0]
│  [deleted]
├─ [deleted] (2026-09-26 20:59:55.013000) [+0]
│  [deleted]
