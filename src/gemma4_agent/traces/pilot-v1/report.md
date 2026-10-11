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
| accepted | 88 |
| gate_failed | 58 |
| no_success | 128 |
| not_fit | 24 |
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
| l4_seconds | accepted_before | 88 | 114.1 | 272.9 |
| l4_seconds | accepted_after | 88 | 88.1 | 183.4 |
| tool_calls | bounded | 240 | 13.0 | 30.0 |
| tool_calls | unbounded_solved | 346 | 12.0 | 29.0 |
| tool_calls | accepted_before | 88 | 10.0 | 17.0 |
| tool_calls | accepted_after | 88 | 10.0 | 15.0 |
| output_tokens | bounded | 240 | 5856.0 | 11185.0 |
| output_tokens | unbounded_solved | 346 | 4722.0 | 10658.0 |
| output_tokens | accepted_before | 88 | 3247.5 | 8131.0 |
| output_tokens | accepted_after | 88 | 2478.5 | 5440.0 |

## Compression levels

| Key | Value |
|---|---:|
| L0 | 4 |
| L1 | 8 |
| L2 | 16 |
| native | 60 |

## Examples

### pallets__werkzeug-2615 (L2)

| | L4 s | Tool calls | Turns | Output tokens |
|---|---:|---:|---:|---:|
| before | 417.6 | 19 | 22 | 13173 |
| after | 87.5 | 16 | 18 | 2337 |

Before: run_command → run_command → read_file → read_file → run_command → run_command → run_command → run_command → read_file → run_command → run_command → read_file → read_file → run_command → run_command → edit_file → run_command → run_command → run_command → submit_patch

After: run_command → read_file → read_file → run_command → run_command → run_command → run_command → read_file → read_file → read_file → run_command → run_command → edit_file → run_command → run_command → run_command → submit_patch

### s-knibbs__dataclasses-jsonschema-135 (L2)

| | L4 s | Tool calls | Turns | Output tokens |
|---|---:|---:|---:|---:|
| before | 358.0 | 16 | 19 | 9692 |
| after | 58.9 | 15 | 17 | 1545 |

Before: run_command → read_file → run_command → read_file → read_file → read_file → run_command → read_file → read_file → run_command → read_file → run_command → read_file → edit_file → run_command → run_command → submit_patch

After: run_command → read_file → run_command → read_file → read_file → read_file → run_command → read_file → read_file → run_command → read_file → run_command → read_file → edit_file → run_command → submit_patch

### pallets__jinja-1449 (L2)

| | L4 s | Tool calls | Turns | Output tokens |
|---|---:|---:|---:|---:|
| before | 360.9 | 16 | 19 | 11356 |
| after | 69.8 | 14 | 16 | 1741 |

Before: run_command → read_file → read_file → run_command → read_file → read_file → run_command → read_file → run_command → run_command → read_file → edit_file → edit_file → edit_file → run_command → run_command → submit_patch

After: read_file → read_file → run_command → read_file → read_file → read_file → run_command → run_command → read_file → edit_file → edit_file → edit_file → run_command → run_command → submit_patch

## Scale decision

Accepted 88 of 112 tasks with any success; scale: no.
