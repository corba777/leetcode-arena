"""Human-readable live logging for arena CLI runs."""

from __future__ import annotations

import json
from typing import Any

from google.adk.events.event import Event

from .state import K_ACTION_LOG, K_BOARD, K_ROUND, K_SCORES

_SCORING_TOOLS = frozenset(
    {"share_to_board", "solve_from_leetcode", "solve_from_board"}
)


def _trunc(text: str, limit: int = 100) -> str:
    text = " ".join(text.split())
    if len(text) <= limit:
        return text
    return text[: limit - 1] + "…"


def _fmt_args(args: dict[str, Any]) -> str:
    if not args:
        return ""
    parts: list[str] = []
    for key, val in args.items():
        if key == "code" and isinstance(val, str):
            parts.append(f"code={_trunc(val, 48)!r}")
        else:
            s = json.dumps(val, default=str)
            if len(s) > 60:
                s = s[:57] + "…"
            parts.append(f"{key}={s}")
    return ", ".join(parts)


def _fmt_tool_result(name: str, response: Any) -> str:
    if not isinstance(response, dict):
        return str(response)
    payload = response.get("result", response)
    if name in _SCORING_TOOLS:
        if isinstance(payload, dict):
            if "error" in payload:
                return f"error={payload['error']}"
            bits = []
            for key in ("verdict", "status", "reward", "reward_to_you", "running_total"):
                if key in payload:
                    bits.append(f"{key}={payload[key]}")
            sub = payload.get("submission")
            if isinstance(sub, dict):
                if sub.get("status_msg"):
                    bits.append(f"lc={sub['status_msg']}")
                elif sub.get("error"):
                    bits.append(f"lc_error={_trunc(str(sub['error']), 60)}")
            if bits:
                return ", ".join(bits)
        return json.dumps(payload, default=str)[:120]
    if name == "read_board" and isinstance(payload, list):
        return f"{len(payload)} unclaimed"
    if name == "read_scoreboard" and isinstance(payload, dict):
        return json.dumps(payload, default=str)
    if name == "read_my_history" and isinstance(payload, list):
        return f"{len(payload)} entries"
    return json.dumps(payload, default=str)[:120]


def _action_line(entry: dict[str, Any]) -> str:
    rnd = entry.get("round", "?")
    agent = entry.get("agent", "?")
    action = entry.get("action", "?")
    slug = entry.get("problem_slug")
    outcome = entry.get("outcome")
    reward = entry.get("reward_actor")
    slug_bit = f" {slug}" if slug else ""
    outcome_bit = f" → {outcome}" if outcome else ""
    reward_bit = f" ({reward:+d})" if isinstance(reward, int) else ""
    return f"  r{rnd} {agent} {action}{slug_bit}{outcome_bit}{reward_bit}"


class ArenaMatchLogger:
    """Print compact progress lines while an arena match runs."""

    def __init__(
        self,
        *,
        worker_models: dict[str, str],
        max_rounds: int,
        verbose: bool = False,
    ) -> None:
        self.worker_models = worker_models
        self.max_rounds = max_rounds
        self.verbose = verbose
        self._seen_actions = 0
        self._last_round = 0
        self._scores: dict[str, int] = {}
        self._board_size = 0
        self._active_workers: set[str] = set()
        self._worker_calls: dict[str, int] = {}
        self._repeat: tuple[str, str] | None = None  # (author, tool_name)
        self._repeat_count = 0

    def _flush_repeat(self) -> None:
        if self._repeat is None:
            return
        author, tool = self._repeat
        if self._repeat_count > 1:
            print(f"[{author}] → {tool} (×{self._repeat_count})", flush=True)
        self._repeat = None
        self._repeat_count = 0

    def _log_tool_call(self, author: str, name: str, arg_str: str) -> None:
        key = (author, name)
        if self._repeat == key:
            self._repeat_count += 1
            return
        self._flush_repeat()
        self._repeat = key
        self._repeat_count = 1
        suffix = f"({arg_str})" if arg_str else "()"
        print(f"[{author}] → {name}{suffix}", flush=True)

    def _note_worker_event(self, author: str) -> None:
        if not author.startswith("worker_"):
            return
        if author not in self._active_workers:
            model = self.worker_models.get(author, "?")
            self._active_workers.add(author)
            self._worker_calls[author] = 0
            print(f"[{author}] turn started ({model})", flush=True)
        self._worker_calls[author] = self._worker_calls.get(author, 0) + 1

    def banner(self, *, mock_submit: bool, leetcode_mcp: bool = False) -> None:
        print("=== LeetCode Arena ===", flush=True)
        submit_mode = "mock" if mock_submit else "leetcode (real submit)"
        mcp_bit = "on" if leetcode_mcp else "off"
        print(
            f"workers={len(self.worker_models)} rounds={self.max_rounds} "
            f"submit={submit_mode} leetcode_mcp={mcp_bit}",
            flush=True,
        )
        for worker, model in self.worker_models.items():
            print(f"  {worker} → {model}", flush=True)
        print("---", flush=True)

    def log_event(self, event: Event) -> None:
        if self.verbose:
            print(event, flush=True)
            return

        author = event.author or "?"
        if event.actions and event.actions.end_of_agent and author.startswith("worker_"):
            self._flush_repeat()
            calls = self._worker_calls.pop(author, 0)
            self._active_workers.discard(author)
            print(f"[{author}] turn done ({calls} events)", flush=True)
            return

        self._note_worker_event(author)

        content = event.content
        if content and content.parts:
            for part in content.parts:
                if part.text and author.startswith("worker_"):
                    print(f"[{author}] {_trunc(part.text, 140)}", flush=True)
                if part.function_call:
                    fc = part.function_call
                    args = dict(fc.args or {})
                    arg_str = _fmt_args(args)
                    self._log_tool_call(author, fc.name or "?", arg_str)
                if part.function_response:
                    fr = part.function_response
                    detail = _fmt_tool_result(fr.name or "?", fr.response)
                    print(f"[{author}] ← {fr.name}: {detail}", flush=True)

        delta = event.actions.state_delta if event.actions else {}
        if delta:
            self._log_state_delta(delta)

        route = event.actions.route if event.actions else None
        if author == "round_controller" and route:
            self._flush_repeat()
            rnd = int(delta.get(K_ROUND, self._last_round))
            self._last_round = rnd
            still = sorted(self._active_workers)
            still_bit = f" | still running: {still}" if still else ""
            print(
                f"--- round {rnd}/{self.max_rounds} done | "
                f"scores={self._scores} | actions={self._seen_actions} | "
                f"board={self._board_size} | next={route}{still_bit} ---",
                flush=True,
            )
        elif author == "arena_complete":
            self._flush_repeat()
            print("=== match complete ===", flush=True)

    def _log_state_delta(self, delta: dict[str, Any]) -> None:
        if K_SCORES in delta and isinstance(delta[K_SCORES], dict):
            self._scores = {k: int(v) for k, v in delta[K_SCORES].items()}
        if K_BOARD in delta and isinstance(delta[K_BOARD], list):
            self._board_size = len(delta[K_BOARD])
        if K_ROUND in delta:
            self._last_round = int(delta[K_ROUND])

        if K_ACTION_LOG in delta:
            log = delta[K_ACTION_LOG]
            if isinstance(log, list) and len(log) > self._seen_actions:
                for entry in log[self._seen_actions :]:
                    if isinstance(entry, dict):
                        print(_action_line(entry), flush=True)
                self._seen_actions = len(log)

    @staticmethod
    def print_action_log(action_log: list[dict[str, Any]]) -> None:
        if not action_log:
            print("action_log: (empty — workers may have only used read_* tools)", flush=True)
            return
        print(f"=== action log ({len(action_log)}) ===", flush=True)
        for entry in action_log:
            if isinstance(entry, dict):
                print(_action_line(entry), flush=True)
