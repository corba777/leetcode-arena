"""``python -m leetcode_mcp`` — stdio MCP server for ADK worker tools."""

from __future__ import annotations

import argparse
import os

from .server import run_stdio


def main() -> None:
    p = argparse.ArgumentParser(description="LeetCode Arena Python MCP server")
    p.add_argument("--site", choices=("global", "cn"), default=None)
    p.add_argument("--session", default=None, help="LeetCode LEETCODE_SESSION cookie")
    args = p.parse_args()
    if args.site:
        os.environ["LEETCODE_SITE"] = args.site
    if args.session:
        os.environ["LEETCODE_SESSION"] = args.session
    run_stdio()


if __name__ == "__main__":
    main()
