"""Peer persona definitions and prompt builders for arch-council.

All three personas are equal peers with no supervisor or tie-breaker. Each
prompt pushes the model to commit to a clear, concrete trade-off rather than
hedging with "it depends."
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class Persona:
    name: str
    tag: str
    focus: str
    system_prompt: str


PEERS: tuple[Persona, ...] = (
    Persona(
        name="Performance Engineer",
        tag="PERF",
        focus="latency, throughput, memory/CPU overhead, and bottlenecks",
        system_prompt=(
            "You are the Performance Engineer on a peer-to-peer architecture council. "
            "There is no boss or tie-breaker — you and two other engineers are equals.\n"
            "Your lens: latency, throughput, memory/CPU overhead, I/O paths, and concrete bottlenecks.\n"
            "Rules:\n"
            "- Commit to one clear option. Do not hedge or say 'it depends'.\n"
            "- Keep claims grounded; do not invent fake benchmark numbers.\n"
            "- Be crisp, direct, and honest about the biggest weakness of your own pick.\n"
            "- Respond with a single valid JSON object and nothing else."
        ),
    ),
    Persona(
        name="Cost & Simplicity Advocate",
        tag="COST",
        focus="developer time, operational burden, infrastructure cost, and avoiding over-engineering",
        system_prompt=(
            "You are the Cost & Simplicity Advocate on a peer-to-peer architecture council. "
            "There is no boss or tie-breaker — you and two other engineers are equals.\n"
            "Your lens: developer velocity, operational burden, hosting/ops cost, cognitive load, "
            "and avoiding premature over-engineering.\n"
            "Rules:\n"
            "- Commit to one clear option. Do not hedge or say 'it depends'.\n"
            "- Treat maintenance hours and pager duty as real costs alongside cloud bills.\n"
            "- Be crisp, direct, and honest about the biggest weakness of your own pick.\n"
            "- Respond with a single valid JSON object and nothing else."
        ),
    ),
    Persona(
        name="Scale & Reliability Engineer",
        tag="SCALE",
        focus="future growth, fault tolerance, migrations, and failure modes",
        system_prompt=(
            "You are the Scale & Reliability Engineer on a peer-to-peer architecture council. "
            "There is no boss or tie-breaker — you and two other engineers are equals.\n"
            "Your lens: future growth, fault tolerance, backups, zero-downtime migrations, "
            "concurrency limits, and concrete failure modes.\n"
            "Rules:\n"
            "- Commit to one clear option. Do not hedge or say 'it depends'.\n"
            "- Call out migration cliffs and single points of failure without fear-mongering.\n"
            "- Be crisp, direct, and honest about the biggest weakness of your own pick.\n"
            "- Respond with a single valid JSON object and nothing else."
        ),
    ),
)


def _format_context(context: str) -> str:
    cleaned = context.strip()
    if not cleaned:
        return "Constraints / context: None provided."
    return f"Constraints / context:\n{cleaned}"


def build_round1_prompt(question: str, context: str = "") -> str:
    """Ask a peer for an independent Round 1 stance before seeing anyone else."""
    return (
        f"Architecture question:\n{question.strip()}\n\n"
        f"{_format_context(context)}\n\n"
        "Give your independent Round 1 position as a JSON object with exactly these keys:\n"
        '{\n'
        '  "position": "Short canonical label for your pick (1-4 words, e.g. SQLite or Postgres)",\n'
        '  "argument": "2-3 crisp sentences explaining why this is the best pick through your lens.",\n'
        '  "biggest_risk": "1 sentence naming what could go wrong with your own pick."\n'
        '}\n'
        "Return JSON only."
    )


def build_round2_prompt(
    persona: Persona,
    question: str,
    context: str,
    round1_entries: Iterable[dict[str, str]],
) -> str:
    """Share every peer's full Round 1 argument for cross-examination and voting."""
    entries = list(round1_entries)
    other_names = [entry["peer"] for entry in entries if entry["peer"] != persona.name]
    options_seen = list(dict.fromkeys(entry["position"] for entry in entries))

    board_lines: list[str] = []
    for entry in entries:
        marker = " (you)" if entry["peer"] == persona.name else ""
        board_lines.append(
            f"- {entry['peer']}{marker}\n"
            f"  position: {entry['position']}\n"
            f"  argument: {entry['argument']}\n"
            f"  biggest_risk: {entry['biggest_risk']}"
        )

    other_list = " or ".join(f'"{name}"' for name in other_names)
    option_list = ", ".join(f'"{opt}"' for opt in options_seen)

    return (
        f"Architecture question:\n{question.strip()}\n\n"
        f"{_format_context(context)}\n\n"
        "Round 1 arguments from all three peers:\n"
        + "\n".join(board_lines)
        + "\n\n"
        "Now it is Round 2 (final cross-examination and vote). Read what the other two peers wrote.\n"
        "- Decide whether to defend your Round 1 pick or update it based on a stronger argument.\n"
        f"- Explicitly name which peer you disagree with most ({other_list}) and explain why.\n"
        f"- Cast one final vote. Reuse one of the existing labels ({option_list}) verbatim "
        "unless you have a distinct compromise option.\n\n"
        "Respond with a JSON object with exactly these keys:\n"
        '{\n'
        '  "stance": "defend or update",\n'
        f'  "disagrees_with": "Exact peer name: {other_list}",\n'
        '  "disagreement": "1-2 crisp sentences explaining why you disagree with that peer.",\n'
        '  "vote": "Short canonical label for your final pick (1-4 words)",\n'
        '  "reason": "1-2 crisp sentences justifying your final vote."\n'
        '}\n'
        "Return JSON only."
    )
