"""Peer-to-peer debate loop and deterministic vote tally.

No supervisor/boss LLM ever touches the results: Round 1 collects independent
positions, Round 2 lets every peer read all Round 1 entries and vote, and pure
Python counts the final ballots.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from typing import Callable

from llm import LLMClient
from personas import PEERS, Persona, build_round1_prompt, build_round2_prompt

MAX_ROUNDS = 2  # Hard cap to keep debates crisp and bounded.

ROUND1_KEYS = ["position", "argument", "biggest_risk"]
ROUND2_KEYS = ["stance", "disagrees_with", "disagreement", "vote", "reason"]

ProgressCallback = Callable[[str], None]


@dataclass(frozen=True)
class Round1Entry:
    peer: str
    tag: str
    position: str
    argument: str
    biggest_risk: str


@dataclass(frozen=True)
class Round2Entry:
    peer: str
    tag: str
    stance: str
    disagrees_with: str
    disagreement: str
    vote: str
    reason: str
    initial_position: str

    @property
    def switched(self) -> bool:
        return normalize_label(self.vote) != normalize_label(self.initial_position)


@dataclass(frozen=True)
class TallyResult:
    counts: list[tuple[str, int]]
    winner: str | None
    winning_votes: int
    is_tie: bool
    vote_pattern: str


@dataclass(frozen=True)
class DebateResult:
    question: str
    context: str
    model_info: str
    round1: list[Round1Entry]
    round2: list[Round2Entry]
    tally: TallyResult

    def to_dict(self) -> dict[str, object]:
        return {
            "question": self.question,
            "context": self.context,
            "model": self.model_info,
            "rounds": MAX_ROUNDS,
            "round1": [asdict(entry) for entry in self.round1],
            "round2": [
                {**asdict(entry), "switched": entry.switched}
                for entry in self.round2
            ],
            "tally": asdict(self.tally),
        }


def normalize_label(label: str) -> str:
    """Canonicalize option labels so 'SQLite', 'sqlite.', and ' SQLite ' match."""
    cleaned = label.strip().strip("\"'`")
    cleaned = re.sub(r"\s+", " ", cleaned)
    cleaned = cleaned.rstrip(".,;:!?")
    return cleaned.lower()


def _resolve_peer_name(raw_name: str, persona: Persona, peers: tuple[Persona, ...]) -> str:
    """Map slightly shortened peer names (e.g. 'Performance') to canonical names."""
    others = [p.name for p in peers if p.name != persona.name]
    needle = normalize_label(raw_name)
    for name in others:
        if needle == normalize_label(name):
            return name
    for name in others:
        other_norm = normalize_label(name)
        if needle and (needle in other_norm or other_norm in needle):
            return name
    return raw_name.strip()


def tally_votes(entries: list[Round2Entry]) -> TallyResult:
    """Deterministically tally Round 2 votes without involving an LLM."""
    if not entries:
        return TallyResult(
            counts=[],
            winner=None,
            winning_votes=0,
            is_tie=True,
            vote_pattern="",
        )

    grouped_counts: Counter[str] = Counter()
    label_variants: dict[str, Counter[str]] = defaultdict(Counter)

    for entry in entries:
        key = normalize_label(entry.vote)
        display = entry.vote.strip().strip("\"'`").rstrip(".,;:!?")
        grouped_counts[key] += 1
        label_variants[key][display] += 1

    ordered = sorted(grouped_counts.items(), key=lambda item: (-item[1], item[0]))
    counts = [
        (label_variants[key].most_common(1)[0][0], count)
        for key, count in ordered
    ]

    top_votes = counts[0][1]
    top_options = [label for label, count in counts if count == top_votes]
    if len(counts) == 1:
        vote_pattern = f"{top_votes}-0"
    else:
        vote_pattern = "-".join(str(count) for _, count in counts)

    if len(top_options) > 1:
        return TallyResult(
            counts=counts,
            winner=None,
            winning_votes=top_votes,
            is_tie=True,
            vote_pattern=vote_pattern,
        )

    return TallyResult(
        counts=counts,
        winner=top_options[0],
        winning_votes=top_votes,
        is_tie=False,
        vote_pattern=vote_pattern,
    )


def _run_round1(
    question: str,
    context: str,
    client: LLMClient,
    peers: tuple[Persona, ...],
    on_progress: ProgressCallback | None,
) -> list[Round1Entry]:
    prompt = build_round1_prompt(question, context)
    entries: list[Round1Entry] = []

    # Sequential calls keep local Ollama VRAM usage predictable and avoid free-tier 429s.
    for persona in peers:
        if on_progress:
            on_progress(f"[Round 1/{MAX_ROUNDS}] {persona.name} forming independent stance...")
        data = client.chat_json(
            system_prompt=persona.system_prompt,
            user_prompt=prompt,
            required_keys=ROUND1_KEYS,
        )
        entries.append(
            Round1Entry(
                peer=persona.name,
                tag=persona.tag,
                position=data["position"],
                argument=data["argument"],
                biggest_risk=data["biggest_risk"],
            )
        )
    return entries


def _run_round2(
    question: str,
    context: str,
    client: LLMClient,
    peers: tuple[Persona, ...],
    round1_entries: list[Round1Entry],
    on_progress: ProgressCallback | None,
) -> list[Round2Entry]:
    shared_board = [asdict(entry) for entry in round1_entries]
    initial_by_peer = {entry.peer: entry.position for entry in round1_entries}
    entries: list[Round2Entry] = []

    for persona in peers:
        if on_progress:
            on_progress(f"[Round 2/{MAX_ROUNDS}] {persona.name} reviewing peers and voting...")
        prompt = build_round2_prompt(persona, question, context, shared_board)
        data = client.chat_json(
            system_prompt=persona.system_prompt,
            user_prompt=prompt,
            required_keys=ROUND2_KEYS,
        )
        initial_pos = initial_by_peer[persona.name]
        # Trust the actual vote delta over self-reported text if they disagree.
        stance = "update" if normalize_label(data["vote"]) != normalize_label(initial_pos) else "defend"

        entries.append(
            Round2Entry(
                peer=persona.name,
                tag=persona.tag,
                stance=stance,
                disagrees_with=_resolve_peer_name(data["disagrees_with"], persona, peers),
                disagreement=data["disagreement"],
                vote=data["vote"],
                reason=data["reason"],
                initial_position=initial_pos,
            )
        )
    return entries


def run_debate(
    question: str,
    context: str = "",
    client: LLMClient | None = None,
    peers: tuple[Persona, ...] = PEERS,
    on_progress: ProgressCallback | None = None,
) -> DebateResult:
    """Run the 2-round peer-to-peer debate and tally votes in pure Python."""
    active_client = client or LLMClient()
    round1 = _run_round1(question, context, active_client, peers, on_progress)
    round2 = _run_round2(question, context, active_client, peers, round1, on_progress)
    tally = tally_votes(round2)

    return DebateResult(
        question=question.strip(),
        context=context.strip(),
        model_info=active_client.config.describe(),
        round1=round1,
        round2=round2,
        tally=tally,
    )
