# Compact traces pilot report

## Selection funnel

| Key | Value |
|---|---:|
| input | 32079 |
| not_python_pytest | 24836 |
| license | 1748 |
| unguessable_names | 386 |
| excluded_repository | 1839 |
| quality | 1228 |
| eligible | 2042 |
| selected | 300 |

## Execution funnel

| Key | Value |
|---|---:|
| accepted | 109 |
| gate_failed | 58 |
| hinted_accepted | 36 |
| hinted_not_fit | 17 |
| no_success | 75 |
| not_fit | 3 |
| pull_failed | 2 |

## Headroom

| Key | Value |
|---|---:|
| tasks | 240 |
| bounded_solve_rate | 0.371 |
| unbounded_pass_at_1 | 0.360 |
| unbounded_pass_at_k | 0.450 |
| unbounded_samples | 4 |

## Cost

| Metric | Set | Count | Median | p90 |
|---|---|---:|---:|---:|
| l4_seconds | bounded | 240 | 202.7 | 371.2 |
| l4_seconds | unbounded_solved | 346 | 159.1 | 356.6 |
| l4_seconds | accepted_before | 109 | 169.0 | 362.8 |
| l4_seconds | accepted_after | 109 | 141.0 | 279.7 |
| tool_calls | bounded | 240 | 13.0 | 30.0 |
| tool_calls | unbounded_solved | 346 | 12.0 | 29.0 |
| tool_calls | accepted_before | 109 | 12.0 | 31.0 |
| tool_calls | accepted_after | 109 | 12.0 | 29.0 |
| output_tokens | bounded | 240 | 5856.0 | 11185.0 |
| output_tokens | unbounded_solved | 346 | 4722.0 | 10658.0 |
| output_tokens | accepted_before | 109 | 5013.0 | 10920.0 |
| output_tokens | accepted_after | 109 | 3879.0 | 8021.0 |

## Compression levels

| Key | Value |
|---|---:|
| L0 | 12 |
| L1 | 10 |
| L2 | 8 |
| native | 79 |

## Compaction

| Key | Value |
|---|---:|
| accepted_compacted | 45 |
| summarization_requests | 54 |
| agent_rows | 163 |
| summary_rows | 54 |

## Examples

### aiogram__aiogram-1674 (L2)

| | L4 s | Tool calls | Turns | Output tokens |
|---|---:|---:|---:|---:|
| before | 660.2 | 27 | 29 | 20555 |
| after | 125.0 | 19 | 21 | 3136 |

Before: read_file → run_command → read_file → run_command → read_file → run_command → read_file → run_command → read_file → read_file → run_command → read_file → read_file → run_command → read_file → read_file → run_command → read_file → run_command → run_command → read_file → read_file → edit_file → edit_file → edit_file → run_command → run_command → submit_patch

After: read_file → read_file → run_command → read_file → run_command → read_file → read_file → read_file → read_file → run_command → read_file → run_command → read_file → read_file → edit_file → edit_file → edit_file → run_command → run_command → submit_patch

### pyccel__pyccel-2230 (L1)

| | L4 s | Tool calls | Turns | Output tokens |
|---|---:|---:|---:|---:|
| before | 707.6 | 94 | 96 | 20913 |
| after | 187.1 | 32 | 34 | 4929 |

Before: run_command → read_file → run_command → read_file → run_command → read_file → run_command → read_file → run_command → read_file → run_command → read_file → run_command → read_file → run_command → read_file → run_command → read_file → read_file → read_file → run_command → read_file → read_file → read_file → read_file → read_file → read_file → run_command → read_file → run_command → read_file → run_command → run_command → read_file → run_command → run_command → run_command → read_file → read_file → read_file → …

After: read_file → read_file → read_file → read_file → run_command → read_file → read_file → run_command → read_file → read_file → read_file → read_file → read_file → read_file → read_file → read_file → read_file → read_file → run_command → read_file → read_file → run_command → read_file → read_file → read_file → read_file → read_file → read_file → run_command → run_command → run_command → run_command → submit_patch

### sarugaku__requirementslib-331 (L2)

| | L4 s | Tool calls | Turns | Output tokens |
|---|---:|---:|---:|---:|
| before | 622.1 | 32 | 34 | 19122 |
| after | 148.1 | 27 | 29 | 3662 |

Before: run_command → read_file → read_file → read_file → run_command → read_file → run_command → read_file → read_file → run_command → run_command → read_file → read_file → run_command → read_file → read_file → read_file → read_file → run_command → run_command → run_command → run_command → run_command → run_command → read_file → edit_file → run_command → run_command → run_command → run_command → run_command → run_command → submit_patch

After: run_command → read_file → read_file → read_file → run_command → read_file → read_file → read_file → run_command → run_command → read_file → read_file → run_command → read_file → read_file → read_file → read_file → run_command → run_command → run_command → run_command → run_command → run_command → read_file → edit_file → run_command → run_command → submit_patch

## Scale decision

Accepted 109 of 112 tasks with any success; scale: no.

## Hinted funnel

| Key | Value |
|---|---:|
| tasks with hints | 128 |
| accepted after replay | 36 |
| leakage rejected attempts | 149 |
| tasks with a leakage rejection | 50 |

| Level | Valid hints | Skipped | Tasks resolved | Accepted | Accepted rows |
|---|---:|---:|---:|---:|---:|
| h1 | 128 | 0 | 32 | 28 | 50 |
| h2 | 128 | 0 | 36 | 3 | 7 |
| h3 | 128 | 0 | 44 | 5 | 11 |
