from gemma4_agent.evaluation.failure_analysis import decode_observation, trace_features


def test_double_encoded_error_is_detected_and_duplicate_trace_calls_are_counted_once() -> None:
    step = {
        "tool_calls": [
            {
                "tool_call_id": "1",
                "function_name": "read_file",
                "arguments": {"filepath": "a.py"},
                "extra": {"author": "localize"},
            }
        ],
        "observation": {"content": '"{\\"status\\": \\"error\\", \\"exit_code\\": 1}"'},
    }
    features = trace_features([step, step])
    assert features["tool_counts"] == {"read_file": 1}
    assert features["author_counts"] == {"localize": 1}
    assert len(features["tool_failures"]) == 1
    assert features["first_edit_action_index"] is None


def test_first_edit_and_repeated_inspection_survive_missing_observations() -> None:
    steps = [
        {"tool_calls": [{"tool_call_id": str(i), "function_name": name, "arguments": args}]}
        for i, (name, args) in enumerate(
            [
                ("get_status", {}),
                ("get_status", {}),
                ("read_file", {"filepath": "a.py", "start_line": 10}),
                ("read_file", {"filepath": "a.py", "start_line": 10}),
                ("edit_file", {"filepath": "a.py", "old_text": "old", "new_text": "new"}),
            ]
        )
    ]
    features = trace_features(steps)
    assert features["first_edit_action_index"] == 4
    assert features["repeated_actions"] == 1
    assert features["full_file_reads"] == 0
    assert decode_observation("malformed") == {}
