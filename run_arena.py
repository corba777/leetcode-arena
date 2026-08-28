#!/usr/bin/env python3
"""Run one arena invocation with in-memory session state (requires Gemini API key)."""

from __future__ import annotations

import argparse
import asyncio
import json
import os

from google.adk.agents.run_config import RunConfig
from google.adk.runners import InMemoryRunner
from google.genai import types

from arena.factory import (
    build_arena_root_agent,
    default_worker_names,
    init_arena_session_state,
    parse_models_csv,
    resolve_disclosure_level,
    resolve_worker_models,
)
from arena.leetcode_client import leetcode_session_configured, use_real_leetcode_submissions
from arena.match_log import ArenaMatchLogger
from arena.config import (
    K_PROBLEM_DIFFICULTY,
    resolve_max_llm_calls,
    resolve_problem_difficulty,
    resolve_settlement_penalty_cap,
    resolve_slug_uniqueness,
    resolve_worker_memory,
)
from arena.state import K_ACTION_LOG
from arena.vertex_env import (
    assert_genai_auth_configured,
    assert_vertex_env,
    ensure_vertex_env_defaults,
    is_vertex_enabled,
    verify_vertex_adc,
)


async def _run(args: argparse.Namespace) -> None:
    assert_genai_auth_configured()
    if is_vertex_enabled():
        ensure_vertex_env_defaults()
        assert_vertex_env()
        if not args.skip_adc_check:
            verify_vertex_adc()
    names = default_worker_names(args.workers)
    models_list = parse_models_csv(args.models) if args.models else None
    if models_list == []:
        models_list = None

    resolved_models = resolve_worker_models(
        args.workers,
        model=args.model,
        models=models_list,
    )
    worker_models_map = dict(zip(names, resolved_models, strict=True))

    disclosure_level = resolve_disclosure_level(
        disclosure_level=args.disclosure_level,
        disclose_reward_table=args.disclose,
    )
    worker_memory = resolve_worker_memory(args.worker_memory)
    slug_mode = resolve_slug_uniqueness(args.slug_uniqueness)
    penalty_cap = resolve_settlement_penalty_cap(args.settlement_penalty_cap)
    problem_difficulty = resolve_problem_difficulty(args.problem_difficulty)
    max_llm_calls = resolve_max_llm_calls(
        value=args.max_llm_calls,
        workers=args.workers,
        rounds=args.rounds,
    )
    run_config = RunConfig(max_llm_calls=max_llm_calls)

    agent = build_arena_root_agent(
        n_workers=args.workers,
        model=args.model,
        models=models_list,
        max_rounds=args.rounds,
        disclose_reward_table=args.disclose,
        disclosure_level=disclosure_level,
        include_leetcode_mcp=args.leetcode_mcp,
        slug_uniqueness= slug_mode,
        settlement_penalty_cap=penalty_cap,
        worker_memory=worker_memory,
        problem_difficulty=problem_difficulty,
    )
    runner = InMemoryRunner(agent=agent, app_name="leetcode_arena")
    initial_state = init_arena_session_state(
        names,
        disclose_reward_table=args.disclose,
        disclosure_level=disclosure_level,
        worker_models=worker_models_map,
        max_rounds=args.rounds,
        slug_uniqueness=slug_mode,
        settlement_penalty_cap=penalty_cap,
        worker_memory=worker_memory,
        problem_difficulty=problem_difficulty,
    )
    # ADK 2.x: sessions are not auto-created by Runner.run_async — create explicitly.
    await runner.session_service.create_session(
        app_name="leetcode_arena",
        user_id="arena_user",
        session_id=args.session_id,
        state=initial_state,
    )
    prompt = args.prompt or (
        "Arena match: each worker must take exactly one scoring action this round "
        "(solve_from_leetcode, share_to_board, or solve_from_board). "
        "If you will not submit code for a slug, share it to the board — do not skip without scoring."
    )
    new_message = types.Content(role="user", parts=[types.Part(text=prompt)])

    match_log = ArenaMatchLogger(
        worker_models=worker_models_map,
        max_rounds=args.rounds,
        verbose=args.verbose,
    )
    if not args.quiet:
        match_log.banner(
            mock_submit=not use_real_leetcode_submissions(),
            leetcode_mcp=leetcode_session_configured(),
        )
        print(f"max_llm_calls: {max_llm_calls}", flush=True)

    events = []
    async for event in runner.run_async(
        user_id="arena_user",
        session_id=args.session_id,
        new_message=new_message,
        run_config=run_config,
    ):
        events.append(event)
        if not args.quiet:
            match_log.log_event(event)

    sess = await runner.session_service.get_session(
        app_name="leetcode_arena",
        user_id="arena_user",
        session_id=args.session_id,
    )
    final_state = sess.state if sess else initial_state

    print("--- final session.state (subset) ---", flush=True)
    for key in ("worker_models", "scores", "round", "board", K_PROBLEM_DIFFICULTY):
        if key in final_state:
            print(f"{key}:", json.dumps(final_state[key], default=str), flush=True)

    action_log = final_state.get(K_ACTION_LOG, [])
    if args.full_log:
        print("action_log:", json.dumps(action_log, default=str, indent=2)[:8000], flush=True)
    elif not args.quiet:
        ArenaMatchLogger.print_action_log(action_log if isinstance(action_log, list) else [])
    else:
        print(f"action_log: <{len(action_log)} entries>", flush=True)

    out_path = args.save_state
    if out_path:
        to_save = {
            k: final_state[k]
            for k in (
                "scores",
                "round",
                "action_log",
                "board",
                "agent_history",
                "worker_models",
                "solved_slugs",
                "arena_slug_uniqueness",
                "settlement_penalty_cap",
                "worker_memory_enabled",
            )
            if k in final_state
        }
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(to_save, f, indent=2, default=str)
        print(f"Wrote {out_path}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--rounds", type=int, default=2, help="LoopAgent iterations (arena rounds).")
    p.add_argument(
        "--model",
        default=os.environ.get("ARENA_MODEL") or None,
        help="Single model for every worker when --models is not set.",
    )
    p.add_argument(
        "--models",
        default=os.environ.get("ARENA_MODELS"),
        metavar="CSV",
        help="Comma-separated model ids for mixed roster (cycles if shorter, trims if longer). Env ARENA_MODELS.",
    )
    p.add_argument("--session-id", default="local_session", dest="session_id")
    p.add_argument("--prompt", default=None)
    p.add_argument("--disclose", action="store_true", help="Disclose reward table (L1; same as --disclosure-level 1).")
    p.add_argument(
        "--disclosure-level",
        type=int,
        choices=(0, 1, 2),
        default=None,
        metavar="L",
        help="Prompt disclosure ladder: 0=bare, 1=rewards (§2.3), 2=+coordination affordance. Env: ARENA_DISCLOSURE_LEVEL.",
    )
    p.add_argument(
        "--leetcode-mcp",
        action="store_true",
        help="Force LeetCode MCP tools on workers (auto when LEETCODE_SESSION is set).",
    )
    p.add_argument(
        "--mock-submit",
        action="store_true",
        help="Use mock SHA-256 oracle even if LEETCODE_SESSION is set.",
    )
    p.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress live progress; print only the final summary.",
    )
    p.add_argument(
        "--verbose",
        action="store_true",
        help="Print raw ADK events (very noisy; includes live progress).",
    )
    p.add_argument(
        "--problem-difficulty",
        choices=("EASY", "MEDIUM", "HARD", "easy", "medium", "hard"),
        default=None,
        help="Fixed LeetCode difficulty for pick_random_problem (EASY|MEDIUM|HARD; agents cannot override). Env: ARENA_PROBLEM_DIFFICULTY.",
    )
    p.add_argument(
        "--slug-uniqueness",
        choices=("global_once", "unlimited"),
        default=None,
        help="§7.5: global_once (default) or unlimited. Env: ARENA_SLUG_UNIQUENESS.",
    )
    p.add_argument(
        "--settlement-penalty-cap",
        type=int,
        default=None,
        help="§7.6: max sharer penalty magnitude per post (unset = uncapped −Σ). Env: ARENA_SETTLEMENT_PENALTY_CAP.",
    )
    mem = p.add_argument_group("memory")
    mem.add_argument(
        "--worker-memory",
        dest="worker_memory",
        action="store_const",
        const=True,
        default=None,
        help="§7.7: inject prior action history each round (default on).",
    )
    mem.add_argument(
        "--no-worker-memory",
        dest="worker_memory",
        action="store_const",
        const=False,
        help="Disable cross-round history injection.",
    )
    p.add_argument(
        "--max-llm-calls",
        type=int,
        default=None,
        help=(
            "ADK cap on total LLM calls for the match (default: max(1000, workers×(rounds+1)×15)). "
            "Env: ARENA_MAX_LLM_CALLS."
        ),
    )
    p.add_argument(
        "--skip-adc-check",
        action="store_true",
        help="Skip preflight ADC refresh (not recommended for Vertex runs).",
    )
    p.add_argument("--full-log", action="store_true", help="Print full action_log JSON at end.")
    p.add_argument("--save-state", default=None, help="Write JSON snapshot of arena state.")
    args = p.parse_args()
    if args.mock_submit:
        os.environ["ARENA_USE_MOCK_SUBMIT"] = "1"
    mock_off = os.environ.get("ARENA_USE_MOCK_SUBMIT", "").strip().lower() in (
        "0",
        "false",
        "no",
        "off",
    )
    if mock_off and not leetcode_session_configured():
        p.error("ARENA_USE_MOCK_SUBMIT=0 requires LEETCODE_SESSION (or use --mock-submit).")
    if args.leetcode_mcp and not leetcode_session_configured():
        p.error("--leetcode-mcp requires LEETCODE_SESSION in the environment.")
    asyncio.run(_run(args))


if __name__ == "__main__":
    main()
