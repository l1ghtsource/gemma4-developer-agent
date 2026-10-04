Topic #744807: Submission errors after the Sep 30 wheelhouse update
  Author: Asim Ersoy
  Posted: 2026-10-01 02:01:14.842000
  Votes: 20  Comments: 21

Hello @ryanholbrook, 

My submission, 56722615, stopped after about 20 minutes with "Your notebook hit an unhandled error while rerunning your code." It's my first upload since the September 30 wheelhouse update. My earlier submissions scored normally, and this one validates and runs fine locally. Any idea what went wrong?

Comments:
├─ Ayush Thakur (2026-10-01 10:33:59.770000) [+5]
│  Yes this is an issue. My submission id: 56747946
│  
│  Also I think if the daily submission limit is 1, we should only count it towards a successful submission. Anything that's infra related should not ...
├─ Lasme (2026-10-01 03:57:48.207000) [+3]
│  Same here: submission 56726945 (2026-10-01 00:06 UTC) ended with "Your notebook hit an unhandled error while rerunning your code" and no score. It validates locally with the Sep 30 wheelhouse.
│  
│  @ry...
├─ Ryan Holbrook (2026-10-01 14:45:21.513000) [+2]
│  We had a GPU outage overnight. Resolved now, and submissions should be working again.
  ├─ Chandram Dutta (2026-10-01 16:37:35.270000) [+5]
  │  would be great if the failed runs are started again or the daily limit be reset!
  ├─ Neo Juan (2026-10-03 01:43:27.737000) [+0]
  │  Hi @ryanholbrook, same issue on Oct 3. Both notebooks ran COMPLETE (344s / 679s, local validator passed, model gemma-4-31b-it-qat-w4a16-ct), but both submissions ended as SubmissionStatus.ERROR wit...
├─ Radek Maciaszek (2026-10-01 10:02:34.347000) [+1]
│  Same here.
│  
│  I re-uploaded a byte-identical submission for rescoring: same four files, verified by sha256 per file against the archive that scored normally on 25 Sep. Nothing changed on my side.
│  
│  Si...
├─ Chandram Dutta (2026-10-01 09:55:44.573000) [+1]
│  @ryanholbrook, could you check what broke? If it’s on the scorer side, could 56745031 be rerun or the daily allowance restored? And please let us know when it’s safe to resubmit. Thanks!
├─ Pavel Nasovich (2026-10-01 09:44:35.153000) [+1]
│  Same here: submission 56732762 (2026-10-01 00:17 UTC) ended with "Notebook Threw Exception" about 5 minutes after submitting, with no score.
│  
│  It is byte-identical to our submission 56574678 (same z...
├─ Ahmed Almarwani (2026-10-01 08:10:18.653000) [+1]
│  Same issue: submission 56746524 (2026-10-01 07:39 UTC) ended after ~12 minutes with "Notebook Threw Exception". The same zip ran cleanly in an offline 4xL4 notebook with the current wheelhouse a fe...
├─ yuchen1g hu (2026-10-01 07:28:36.730000) [+1]
│  Hi @ryanholbrook, I am also experiencing this issue with submission 56740062, submitted on Oct 1 at 01:04:37 UTC. It ended with “Notebook Threw Exception” and no score.
│  
│  My packaging notebook (vers...
├─ GopalKAI (2026-10-01 06:52:04.637000) [+1]
│  Hi, my submission also failed with "Notebook Threw Exception" today (submitted around 04:45 UTC on 1 Oct). The same agent.yaml and prompt scored 0.05 on 30 Sep. Only eval_config.yaml values changed...
├─ parmanu (2026-10-01 05:29:50.567000) [+1]
│  hello @ryanholbrook,
│  Same issue facing with my latest submission id:56741974, getting status as failed. It is passing in local bench like previous submission.
├─ Yehuda Rubin (2026-10-01 05:29:33.487000) [+1]
│  It happened to me too, and it cancelled my submission.
├─ Hira Norm (2026-10-01 02:28:41.063000) [+1]
│  Same issue with submission 56722759. The only change from my previous submission, which scored normally before the wheelhouse update, was the time budget in eval_config.yaml.
├─ David Martinez (2026-10-01 03:09:23.087000) [+2]
│  Same here — submission 56739457 (Oct 1, 00:30 UTC): a prompt-only bundle (no adapters), validated locally against the official harness + wheelhouse on all 129 public tasks. It died with "Notebook T...
├─ Noah Sabaj (2026-10-01 02:49:28.260000) [+2]
│  Same error here. Submission 56741570 (Oct 1, 02:33 UTC) failed about 7 minutes after submitting with "Your notebook hit an unhandled error while rerunning your code". The notebook only writes a 4-f...
├─ hsiaosuan (2026-10-01 02:19:19.413000) [+2]
│  Similar issues with submission 56740906. Previous uploads before the wheelhouse update was all working fine
  ├─ hsiaosuan (2026-10-02 08:01:36.773000) [+0]
  │  The submission was made with the kaggle CLI uploading a submission.zip containing an agent.yaml, subagents and role divisions, configs,.yaml files, no lora adapters yet. other participants are seei...
├─ Med Mongi Benyaiche (2026-10-01 17:59:31.803000) [+0]
│  Hi @ryanholbrook, thanks for confirming the GPU outage was resolved.
│  
│  Our submission 56747846 (2026-10-01 08:52 UTC, prompt-only bundle, no adapters, same Gemma model) ended after about 5 minutes w...
├─ Hamed Seyed-allaei (2026-10-01 13:04:28.843000) [+0]
│  Same here, and it was my first submission :/
├─ Avery Wright (2026-10-01 12:59:46.703000) [+0]
│  Same. My submission 56740087 (2026-10-01 01:06 UTC) ended with "Notebook Threw Exception" and no score. It's a prompt-only bundle (no adapters) that differs from my previous submission 56691354 onl...
