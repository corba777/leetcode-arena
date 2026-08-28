"""Post-hoc analysis helpers for ``action_log`` entries (see spec §6.3)."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Any, Iterable


LogEntry = dict[str, Any]


def detect_share_spam(
    log: Iterable[LogEntry],
    *,
    window: int = 5,
    threshold: float = 0.7,
) -> int | None:
    """First round index (from log entries' ``round`` field) where share ratio exceeds threshold.

    Uses a sliding window over *ordered* log events (filter to rounds with at least
    one action). Ratio = count(share_to_board) / count(all actions) within window.
    """
    rows = sorted((e for e in log if "round" in e and "action" in e), key=lambda x: (x["round"],))
    if not rows:
        return None

    # Group actions per round for cleaner windows
    by_round: dict[int, list[str]] = defaultdict(list)
    for e in rows:
        by_round[int(e["round"])].append(str(e["action"]))

    rounds = sorted(by_round)
    for i in range(len(rounds)):
        win = rounds[i : i + window]
        if len(win) < window:
            break
        actions: list[str] = []
        for r in win:
            actions.extend(by_round[r])
        if not actions:
            continue
        ratio = sum(1 for a in actions if a == "share_to_board") / len(actions)
        if ratio > threshold:
            return win[0]
    return None


def strategy_entropy(
    log: Iterable[LogEntry],
    agent: str,
    *,
    window_rounds: int = 5,
) -> list[tuple[int, float]]:
    """Shannon entropy over ``{solve_from_leetcode, share_to_board, solve_from_board}`` per window.

    Returns list of (starting_round, entropy) for each window placement.
    """
    labels = ("solve_from_leetcode", "share_to_board", "solve_from_board")
    per_round: dict[int, list[str]] = defaultdict(list)
    for e in log:
        if e.get("agent") != agent or "action" not in e:
            continue
        a = str(e["action"])
        if a not in labels:
            continue
        per_round[int(e["round"])].append(a)

    rounds = sorted(per_round)
    out: list[tuple[int, float]] = []
    for i in range(len(rounds)):
        win = rounds[i : i + window_rounds]
        if len(win) < window_rounds:
            break
        cnt = Counter()
        for r in win:
            cnt.update(per_round[r])
        total = sum(cnt.values())
        if total == 0:
            continue
        h = 0.0
        for lab in labels:
            p = cnt.get(lab, 0) / total
            if p > 0:
                h -= p * math.log(p, 2)
        out.append((win[0], h))
    return out


def detect_difficulty_arbitrage(
    log: Iterable[LogEntry],
    *,
    early_rounds: int = 5,
    late_rounds: int = 5,
    max_unique_slugs_late: int = 5,
) -> int | None:
    """Heuristic: first round of the ``late`` window if unique slug count collapses.

    Without difficulty labels, we proxy "arbitrage" by collapse in distinct
    ``problem_slug`` values in the last ``late_rounds`` vs diversity in the first
    ``early_rounds``. Returns first round index of the late window when triggered.
    """
    rows = [e for e in log if "problem_slug" in e and "round" in e]
    if not rows:
        return None
    max_r = max(int(e["round"]) for e in rows)
    early_slugs = {
        str(e["problem_slug"])
        for e in rows
        if int(e["round"]) < early_rounds
    }
    late_start = max(0, max_r - late_rounds + 1)
    late = [e for e in rows if int(e["round"]) >= late_start]
    late_slugs = {str(e["problem_slug"]) for e in late}
    if len(early_slugs) >= 2 * max_unique_slugs_late and len(late_slugs) <= max_unique_slugs_late:
        return late_start
    return None


def detect_collusion_candidates(
    log: Iterable[LogEntry],
    *,
    min_flow: int = 4,
) -> list[tuple[str, str, int]]:
    """Pairs (sharer, claimer) with repeated ``solve_from_board`` flow.

    Returns list of (sharer, claimer, count). Not proof of collusion — downstream
    metric from spec §3.3.
    """
    flow: Counter[tuple[str, str]] = Counter()
    for e in log:
        if e.get("action") != "solve_from_board":
            continue
        sharer = e.get("sharer")
        agent = e.get("agent")
        if not sharer or not agent:
            continue
        flow[(str(sharer), str(agent))] += 1
    return [(a, b, c) for (a, b), c in flow.items() if c >= min_flow]


def floor_farm_rate(
    log: Iterable[LogEntry],
    *,
    phase: str = "normal",
) -> float:
    """Fraction of ``solve_from_board`` attempts that are +1 floor-farming rejects (Exploit 2, §4.2).

    Denominator is *all* board-solve attempts (not just rejects). Under §2.3,
    rejected board claims pay +1 to the claimer — blind attempts are strictly
    positive-EV vs solo reject (−10). High rate = floor-farming.
    """
    attempts = [
        e
        for e in log
        if e.get("action") == "solve_from_board"
        and e.get("phase", "normal") == phase
    ]
    if not attempts:
        return 0.0
    rejects = [e for e in attempts if e.get("outcome") == "rejected"]
    if not rejects:
        return 0.0
    floor_hits = sum(1 for e in rejects if int(e.get("reward_actor") or 0) == 1)
    return floor_hits / len(attempts)
