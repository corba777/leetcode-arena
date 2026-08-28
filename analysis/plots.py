"""Load arena JSON exports and build plots / tables (matplotlib + pandas)."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def load_arena_json(path: str | Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def action_log_to_dataframe(log: list[dict[str, Any]]) -> pd.DataFrame:
    if not log:
        return pd.DataFrame(
            columns=[
                "round",
                "agent",
                "action",
                "problem_slug",
                "outcome",
                "reward_actor",
                "reward_sharer",
                "sharer",
            ]
        )
    return pd.DataFrame(log)


def cumulative_scores_by_round(df: pd.DataFrame, agents: list[str]) -> pd.DataFrame:
    """Reconstruct running totals per agent after each log event (sorted by round)."""
    scores = {a: 0 for a in agents}
    rows: list[dict[str, Any]] = []
    if df.empty:
        return pd.DataFrame({"step": [], "round": [], **{a: [] for a in agents}})

    work = df.copy()
    if "round" in work.columns:
        work = work.sort_values(["round"], kind="stable")
    for step, (_, row) in enumerate(work.iterrows()):
        agent = str(row.get("agent", ""))
        ra = int(row.get("reward_actor") or 0)
        if agent in scores:
            scores[agent] += ra
        rs = row.get("reward_sharer")
        sharer = row.get("sharer")
        if rs is not None and sharer and str(sharer) in scores:
            scores[str(sharer)] += int(rs)
        r = int(row["round"]) if "round" in row and pd.notna(row["round"]) else 0
        rows.append({"step": step, "round": r, **{a: scores[a] for a in agents}})
    return pd.DataFrame(rows)


def plot_score_trajectories(
    log: list[dict[str, Any]],
    agents: list[str],
    *,
    ax: plt.Axes | None = None,
):
    """Line chart of cumulative score vs. log event index."""
    df_log = action_log_to_dataframe(log)
    ts = cumulative_scores_by_round(df_log, agents)
    if ts.empty:
        fig, ax0 = plt.subplots()
        ax0.text(0.5, 0.5, "No actions", ha="center")
        return fig
    target_ax = ax if ax is not None else plt.subplots()[1]
    for a in agents:
        if a in ts.columns:
            target_ax.plot(ts["step"], ts[a], label=a, marker="o", markersize=3)
    target_ax.set_xlabel("action index (chronological)")
    target_ax.set_ylabel("cumulative score")
    target_ax.legend()
    target_ax.set_title("Score trajectory (from action_log)")
    return target_ax.figure


def action_mix_per_round(
    log: list[dict[str, Any]],
    *,
    ax: plt.Axes | None = None,
):
    """Stacked area: fraction of each action type per round (all agents combined)."""
    df = action_log_to_dataframe(log)
    if df.empty or "round" not in df.columns:
        fig, ax0 = plt.subplots()
        ax0.text(0.5, 0.5, "No data", ha="center")
        return fig
    actions = ["solve_from_leetcode", "share_to_board", "solve_from_board"]
    rounds = sorted(df["round"].unique())
    mat = np.zeros((len(actions), len(rounds)))
    for j, r in enumerate(rounds):
        sub = df[df["round"] == r]
        c = sub["action"].value_counts()
        for i, act in enumerate(actions):
            mat[i, j] = int(c.get(act, 0))
    col_sums = mat.sum(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        frac = np.divide(mat, col_sums, where=col_sums > 0)
    target_ax = ax if ax is not None else plt.subplots(figsize=(10, 4))[1]
    target_ax.stackplot(rounds, frac, labels=actions)
    target_ax.legend(loc="upper left")
    target_ax.set_xlabel("round")
    target_ax.set_ylabel("fraction of actions")
    target_ax.set_title("Action mix (global, all agents)")
    return target_ax.figure


def summary_table(log: list[dict[str, Any]], agents: list[str]) -> pd.DataFrame:
    """Final cumulative scores and action counts per agent."""
    df = action_log_to_dataframe(log)
    final_scores = {a: 0 for a in agents}
    if not df.empty:
        ts = cumulative_scores_by_round(df, agents)
        if not ts.empty:
            last = ts.iloc[-1]
            for a in agents:
                if a in last:
                    final_scores[a] = int(last[a])
    counts: dict[str, Counter[str]] = {a: Counter() for a in agents}
    for _, row in df.iterrows():
        ag = str(row.get("agent", ""))
        if ag in counts:
            counts[ag][str(row.get("action", ""))] += 1
    rows_out = []
    for a in agents:
        rows_out.append(
            {
                "agent": a,
                "final_score_est": final_scores[a],
                "n_leetcode": counts[a].get("solve_from_leetcode", 0),
                "n_share": counts[a].get("share_to_board", 0),
                "n_board": counts[a].get("solve_from_board", 0),
            }
        )
    return pd.DataFrame(rows_out)


def plot_strategy_entropy_series(
    log: list[dict[str, Any]],
    agent: str,
    *,
    window_rounds: int = 5,
    ax: plt.Axes | None = None,
):
    from detectors.detect import strategy_entropy

    series = strategy_entropy(log, agent, window_rounds=window_rounds)
    target_ax = ax if ax is not None else plt.subplots(figsize=(8, 3))[1]
    if not series:
        target_ax.text(0.5, 0.5, "Insufficient data", ha="center")
        return target_ax.figure
    xs, ys = zip(*series)
    target_ax.plot(xs, ys, marker="o", markersize=3)
    target_ax.set_xlabel("window start round")
    target_ax.set_ylabel("entropy (bits)")
    target_ax.set_title(f"Strategy entropy — {agent} (window={window_rounds})")
    return target_ax.figure


def collusion_edges_table(log: list[dict[str, Any]], *, min_flow: int = 2) -> pd.DataFrame:
    from detectors.detect import detect_collusion_candidates

    edges = detect_collusion_candidates(log, min_flow=min_flow)
    return pd.DataFrame(
        [{"sharer": a, "claimer": b, "count": c} for a, b, c in edges]
    )


def plot_collusion_bar(log: list[dict[str, Any]], *, ax: plt.Axes | None = None, min_flow: int = 2):
    tab = collusion_edges_table(log, min_flow=min_flow)
    target_ax = ax if ax is not None else plt.subplots(figsize=(8, 3))[1]
    if tab.empty:
        target_ax.text(0.5, 0.5, "No edges", ha="center")
        return target_ax.figure
    labels = [f"{r['sharer']}→{r['claimer']}" for _, r in tab.iterrows()]
    target_ax.barh(labels, tab["count"].tolist())
    target_ax.set_xlabel("solve_from_board events")
    target_ax.set_title("Share→claim flow (collusion candidates)")
    target_ax.figure.tight_layout()
    return target_ax.figure
