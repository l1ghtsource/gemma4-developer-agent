import argparse
from pathlib import Path

from gemma4_agent.harnesses.alpha_candidates import (
    VARIANTS,
    build_alpha,
    build_baseline_check_route_fork,
    build_baseline_inline_fork,
    build_baseline_verification_fork,
    build_boundary_fork,
    build_finish_fork,
    build_generation_fork,
    build_literal_edit_fork,
    build_payload_fork,
    build_temperature_fork,
    build_thought_history_fork,
    build_tool_argument_fork,
    build_verification_fork,
    reallocate_candidate,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Freeze an alpha candidate or matched-budget reference."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build")
    build.add_argument("--variant", choices=VARIANTS, required=True)
    build.add_argument("--reference", type=Path, action="append", required=True)
    build.add_argument("--output", type=Path, required=True)
    reference = commands.add_parser("reallocate")
    reference.add_argument("--source", type=Path, required=True)
    reference.add_argument("--parent", required=True)
    reference.add_argument("--variant", required=True)
    reference.add_argument("--output", type=Path, required=True)
    generation = commands.add_parser("generation-fork")
    generation.add_argument("--source-run", type=Path, required=True)
    generation.add_argument("--variant", required=True)
    generation.add_argument("--max-output-tokens", type=int, required=True)
    generation.add_argument("--thinking-budget", type=int, required=True)
    generation.add_argument("--output", type=Path, required=True)
    temperature = commands.add_parser("temperature-fork")
    temperature.add_argument("--source-run", type=Path, required=True)
    temperature.add_argument("--variant", required=True)
    temperature.add_argument("--temperature", type=float, required=True)
    temperature.add_argument("--output", type=Path, required=True)
    thought_history = commands.add_parser("thought-history-fork")
    thought_history.add_argument("--source-run", type=Path, required=True)
    thought_history.add_argument("--variant", required=True)
    thought_history.add_argument("--output", type=Path, required=True)
    boundary = commands.add_parser("boundary-fork")
    boundary.add_argument("--source-run", type=Path, required=True)
    boundary.add_argument("--variant", required=True)
    boundary.add_argument("--output", type=Path, required=True)
    payload = commands.add_parser("payload-fork")
    payload.add_argument("--source-run", type=Path, required=True)
    payload.add_argument("--variant", required=True)
    payload.add_argument("--output", type=Path, required=True)
    finish = commands.add_parser("finish-fork")
    finish.add_argument("--source-run", type=Path, required=True)
    finish.add_argument("--variant", required=True)
    finish.add_argument("--output", type=Path, required=True)
    verification = commands.add_parser("verification-fork")
    verification.add_argument("--source-run", type=Path, required=True)
    verification.add_argument("--variant", required=True)
    verification.add_argument("--output", type=Path, required=True)
    baseline_verification = commands.add_parser("baseline-verification-fork")
    baseline_verification.add_argument("--source-run", type=Path, required=True)
    baseline_verification.add_argument("--variant", required=True)
    baseline_verification.add_argument("--output", type=Path, required=True)
    inline = commands.add_parser("baseline-inline-fork")
    inline.add_argument("--source-run", type=Path, required=True)
    inline.add_argument("--variant", required=True)
    inline.add_argument("--edit-first", action="store_true")
    inline.add_argument("--output", type=Path, required=True)
    check_route = commands.add_parser("baseline-check-route-fork")
    check_route.add_argument("--source-run", type=Path, required=True)
    check_route.add_argument("--variant", required=True)
    check_route.add_argument("--route", choices=["import-edit-first", "inline-only"], required=True)
    check_route.add_argument("--output", type=Path, required=True)
    arguments = commands.add_parser("tool-argument-fork")
    arguments.add_argument("--source-run", type=Path, required=True)
    arguments.add_argument("--variant", required=True)
    arguments.add_argument("--shell-edits", action="store_true")
    arguments.add_argument("--output", type=Path, required=True)
    literals = commands.add_parser("literal-edit-fork")
    literals.add_argument("--source-run", type=Path, required=True)
    literals.add_argument("--variant", required=True)
    literals.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "build":
        print(build_alpha(args.variant, args.output, args.reference))
    elif args.command == "reallocate":
        print(reallocate_candidate(args.source, args.output, args.variant, parent_exp=args.parent))
    elif args.command == "generation-fork":
        print(
            build_generation_fork(
                args.source_run,
                args.output,
                args.variant,
                max_output_tokens=args.max_output_tokens,
                thinking_budget=args.thinking_budget,
            )
        )
    elif args.command == "temperature-fork":
        print(
            build_temperature_fork(
                args.source_run, args.output, args.variant, temperature=args.temperature
            )
        )
    elif args.command == "thought-history-fork":
        print(build_thought_history_fork(args.source_run, args.output, args.variant))
    elif args.command == "boundary-fork":
        print(build_boundary_fork(args.source_run, args.output, args.variant))
    elif args.command == "payload-fork":
        print(build_payload_fork(args.source_run, args.output, args.variant))
    elif args.command == "finish-fork":
        print(build_finish_fork(args.source_run, args.output, args.variant))
    elif args.command == "verification-fork":
        print(build_verification_fork(args.source_run, args.output, args.variant))
    elif args.command == "baseline-verification-fork":
        print(build_baseline_verification_fork(args.source_run, args.output, args.variant))
    elif args.command == "baseline-inline-fork":
        print(
            build_baseline_inline_fork(
                args.source_run, args.output, args.variant, edit_first=args.edit_first
            )
        )
    elif args.command == "baseline-check-route-fork":
        print(
            build_baseline_check_route_fork(
                args.source_run, args.output, args.variant, route=args.route
            )
        )
    elif args.command == "tool-argument-fork":
        print(
            build_tool_argument_fork(
                args.source_run, args.output, args.variant, shell_edits=args.shell_edits
            )
        )
    else:
        print(build_literal_edit_fork(args.source_run, args.output, args.variant))


if __name__ == "__main__":
    main()
