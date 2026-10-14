# LoRA signal check

Tasks: 161; control 54, candidate 51; gained 6, lost 9, net -3; 95% repository-cluster interval -11 to +5; decision: no_effect.

Coverage: 200 selected; done control 161, candidate 161; compared 161.

| Arm | Resolved | Timeouts | L4 s median / p90 | Tool calls median | Output tokens median | Summaries median |
|---|---:|---:|---:|---:|---:|---:|
| control | 54 | 31 | 209.9 / 372.8 | 14 | 6131 | 1 |
| candidate | 51 | 27 | 191.2 / 365.1 | 12 | 5615 | 1 |

Gained: dask-contrib__dask-expr-901, github__issue-metrics-313, qiime2__qiime2-484, ross-rotordynamics__ross-371, sissbruecker__linkding-691, zalando__patroni-1991

Lost: executablebooks__myst-parser-925, hoburg__gpkit-791, jupyter__jupyter_client-1060, jupyter__qtconsole-611, opensearch-project__opensearch-py-470, qchackers__tqec-309, quansight__ragna-456, roskakori__pygount-57, sanic-org__sanic-ext-154
