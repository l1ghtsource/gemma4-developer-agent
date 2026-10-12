# LoRA signal check

Tasks: 161; control 51, candidate 49; gained 5, lost 7, net -2; 95% repository-cluster interval -10 to +5; decision: no_effect.

Coverage: 200 selected; done control 161, candidate 161; compared 161.

| Arm | Resolved | Timeouts | L4 s median / p90 | Tool calls median | Output tokens median | Summaries median |
|---|---:|---:|---:|---:|---:|---:|
| control | 51 | 34 | 194.1 / 368.5 | 12 | 5956 | 1 |
| candidate | 49 | 26 | 189.3 / 361.8 | 13 | 5336 | 1 |

Gained: executablebooks__myst-parser-925, github__issue-metrics-313, jupyter__jupyter_client-1060, quansight__ragna-456, sanic-org__sanic-ext-154

Lost: boto__botocore-866, microsoft__azuretre-2576, microsoft__botbuilder-python-1957, opensearch-project__opensearch-py-470, parquery__icontract-236, parquery__icontract-297, qiskit-extensions__circuit-knitting-toolbox-507
