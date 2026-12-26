"""CLI entry point and terminal formatter for arch-council."""

from __future__ import annotations

import argparse
import json
import os
import sys
import textwrap
from pathlib import Path

from council import MAX_ROUNDS, DebateResult, run_debate
from llm import LLMError

WIDTH = 86


class _Palette:
    """Subtle ANSI styling that automatically turns off for pipes/NO_COLOR."""

    def __init__(self, enabled: bool) -> None:
        self.bold = "\033[1m" if enabled else ""
        self.dim = "\033[2m" if enabled else ""
        self.cyan = "\033[36m" if enabled else ""
        self.green = "\033[32m" if enabled else ""
        self.yellow = "\033[33m" if enabled else ""
        self.red = "\033[31m" if enabled else ""
        self.reset = "\033[0m" if enabled else ""


def _load_context(raw: str | None) -> str:
    if not raw:
        return ""
    # Skip filesystem checks on obvious multi-line or long inline text (Windows throws on invalid paths).
    if "\n" not in raw and len(raw) < 260:
        try:
            candidate = Path(raw)
            if candidate.is_file():
                return candidate.read_text(encoding="utf-8").strip()
        except OSError:
            pass
    return raw.strip()


def _wrap(text: str, indent: str = "    ") -> str:
    return textwrap.fill(
        text.strip(),
        width=WIDTH,
        initial_indent=indent,
        subsequent_indent=indent,
    )


def format_report(result: DebateResult, color: bool = True) -> str:
    p = _Palette(color)
    rule = "─" * WIDTH
    lines: list[str] = []

    lines.append("")
    lines.append(f"{p.bold}{p.cyan}ARCH-COUNCIL SUMMARY{p.reset}  {p.dim}({MAX_ROUNDS} rounds, no boss agent){p.reset}")
    lines.append(f"{p.dim}{rule}{p.reset}")
    lines.append(f"{p.bold}Question:{p.reset} {result.question}")
    if result.context:
        ctx_preview = result.context.replace("\n", " ")
        if len(ctx_preview) > 180:
            ctx_preview = ctx_preview[:177] + "..."
        lines.append(f"{p.bold}Context:{p.reset}  {ctx_preview}")
    lines.append(f"{p.bold}Model:{p.reset}    {result.model_info}")
    lines.append("")

    # Tally banner
    tally = result.tally
    breakdown = ", ".join(f"{label} ({count})" for label, count in tally.counts)
    if tally.is_tie:
        lines.append(
            f"{p.bold}{p.yellow}RESULT: {tally.vote_pattern} TIE — No forced winner{p.reset}"
        )
        lines.append(f"  Split: {breakdown}")
    else:
        lines.append(
            f"{p.bold}{p.green}WINNER: {tally.winner} ({tally.vote_pattern}){p.reset}"
        )
        lines.append(f"  Votes: {breakdown}")

    # Votes
    lines.append("")
    lines.append(f"{p.bold}Final Votes{p.reset}")
    lines.append(f"{p.dim}{rule}{p.reset}")
    for entry in result.round2:
        if entry.switched:
            delta = f"{p.yellow}switched from {entry.initial_position}{p.reset}"
        else:
            delta = f"{p.dim}held Round 1 stance{p.reset}"
        lines.append(f"  [{entry.tag}] {p.bold}{entry.peer}{p.reset} -> {p.bold}{entry.vote}{p.reset}  ({delta})")
        lines.append(_wrap(entry.reason, indent="         "))

    # Disagreements
    lines.append("")
    lines.append(f"{p.bold}Core Disagreements{p.reset}")
    lines.append(f"{p.dim}{rule}{p.reset}")
    for entry in result.round2:
        lines.append(
            f"  [{entry.tag}] {p.bold}{entry.peer}{p.reset} vs {p.bold}{entry.disagrees_with}{p.reset}"
        )
        lines.append(_wrap(entry.disagreement, indent="         "))

    # Round 1 self-flagged risks
    lines.append("")
    lines.append(f"{p.bold}Biggest Flagged Risks (self-critique from Round 1){p.reset}")
    lines.append(f"{p.dim}{rule}{p.reset}")
    for entry in result.round1:
        lines.append(f"  [{entry.tag}] {p.bold}{entry.peer}{p.reset} on {entry.position}:")
        lines.append(_wrap(entry.biggest_risk, indent="         "))

    lines.append("")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="arch-council",
        description=(
            "Peer-to-peer multi-agent architecture debate (3 equal engineers, "
            "2 rounds, deterministic Python vote tally)."
        ),
    )
    parser.add_argument(
        "question",
        help="Architecture decision question, e.g. \"SQLite vs Postgres for an MVP\"",
    )
    parser.add_argument(
        "--context",
        default="",
        help="Short constraints text OR path to a UTF-8 text file.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print the full debate result as JSON instead of a terminal summary.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    question = args.question.strip()
    if not question:
        print("Error: question cannot be empty.", file=sys.stderr)
        return 2

    context = _load_context(args.context)
    use_color = sys.stdout.isatty() and not os.getenv("NO_COLOR")

    # Send progress to stderr when --json is enabled so stdout stays valid JSON.
    progress_stream = sys.stderr if args.json else sys.stdout

    def show_progress(message: str) -> None:
        print(message, file=progress_stream, flush=True)

    try:
        result = run_debate(question=question, context=context, on_progress=show_progress)
    except KeyboardInterrupt:
        print("\nDebate cancelled.", file=sys.stderr)
        return 130
    except LLMError as exc:
        print(f"\nError: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(result.to_dict(), indent=2))
    else:
        print(format_report(result, color=use_color))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
