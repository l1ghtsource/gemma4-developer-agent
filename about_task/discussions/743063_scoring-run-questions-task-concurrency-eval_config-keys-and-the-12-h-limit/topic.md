Topic #743063: Scoring-run questions: task concurrency, eval_config keys, and the 12 h limit 
  Author: htn
  Posted: 2026-09-24 19:22:17.197000
  Votes: 6  Comments: 6

Hi hosts, thanks for releasing the wheelhouse! Three questions about the scoring run that affect how we budget time per task:




Are hidden tasks evaluated sequentially or with some concurrency? If concurrent, how many tasks can run at once, and is that configurable?


Which fields of eval_config.yaml does the scorer actually read? In particular, are timeout_seconds, max_tool_calls, max_time_minutes, and max_turns all supported, and what defaults apply when the file or individual fields are omitted?


If a submission reaches the 12-hour global limit, how are unfinished tasks handled? Are they scored as failures, or does the submission itself terminate/error?

Comments:
├─ Anjali Narendra (2026-10-01 23:23:11.230000) [+1]
│  @ryanholbrook do we have control on adaptive budget like out of 12 hours, i wnat 1 task to take 8 minutes, otehr to take 4 minte. This adaptive control in our hand extremely crucial or do you have ...
├─ Ryan Holbrook (2026-09-24 19:48:21.303000) [+6]
│  Sequentially.
│  
│  The scorer reads those, and only those, four fields. The default is no limit.
│  
│  Currently, hitting the 12-hour limit will error, but I'm planning on a fix that will score unfinished t...
  ├─ Oleksii Zhukov (2026-09-28 17:05:39.793000) [+1]
  │  Hi @ryanholbrook , a follow-up on this:
  │  
  │  
  │    
  │  Currently, hitting the 12-hour limit will error, but I'm planning on a fix that will score unfinished tasks as 0.
  │  
  │  
  │  Is this fix live yet? I'd also like ...
  ├─ Gholamali Aminian (2026-09-29 12:23:27.320000) [+0]
  │  hi @ryanholbrook, do you have any update on scoring unfinished tasks as 0?
  ├─ Aditya Sreedhar (2026-09-29 12:38:23.663000) [+0]
  │  Hey @ryanholbrook 
  │  Scoring unfinished tasks as 0 and accepting the submission would be a great fix!
  │  Please do provide an update
  ├─ Varun Ambadi (2026-10-03 09:34:34.953000) [+0]
  │  The scorer reads those, and only those, four fields. The default is no limit.
  │    
  │  Currently, hitting the 12-hour limit will error, but I'm planning on a fix that will score unfinished tasks as 0. Yo...
