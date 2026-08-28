"""Async LeetCode HTTP/GraphQL client for arena scoring and MCP tools."""

from __future__ import annotations

import asyncio
import os
import random
import re
import time
from typing import Any

import httpx

_ORIGINS = {
    "global": "https://leetcode.com",
    "cn": "https://leetcode.cn",
}

_BROWSER_UA = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
)

_USER_STATUS_QUERY = """
query userStatus {
  userStatus {
    isSignedIn
    username
  }
}
"""

_QUESTION_QUERY = """
query questionData($titleSlug: String!) {
  question(titleSlug: $titleSlug) {
    questionId
    questionFrontendId
    title
    titleSlug
    difficulty
    content
    exampleTestcases
    hints
    topicTags { name slug }
    codeSnippets { lang langSlug code }
    similarQuestions
  }
}
"""

_DAILY_QUERY = """
query dailyQuestion {
  activeDailyCodingChallengeQuestion {
    date
    link
    question {
      questionFrontendId
      title
      titleSlug
      difficulty
      acRate
    }
  }
}
"""

_SEARCH_QUERY = """
query problemsetQuestionList(
  $categorySlug: String
  $limit: Int
  $skip: Int
  $filters: QuestionListFilterInput
) {
  problemsetQuestionList: questionList(
    categorySlug: $categorySlug
    limit: $limit
    skip: $skip
    filters: $filters
  ) {
    total: totalNum
    questions: data {
      acRate
      difficulty
      title
      titleSlug
      topicTags { slug }
    }
  }
}
"""


class LeetCodeApiError(RuntimeError):
    """LeetCode HTTP/GraphQL failure."""


def _parse_cookie_blob(raw: str) -> tuple[str, str]:
    """Extract ``LEETCODE_SESSION`` and ``csrftoken`` from env value or cookie header."""
    text = raw.strip()
    if not text:
        return "", ""
    if "LEETCODE_SESSION=" in text or "csrftoken=" in text:
        session = ""
        csrf = ""
        for part in text.split(";"):
            part = part.strip()
            if part.startswith("LEETCODE_SESSION="):
                session = part.split("=", 1)[1].strip()
            elif part.startswith("csrftoken="):
                csrf = part.split("=", 1)[1].strip()
        return session, csrf
    return text, ""


def _csrf_from_set_cookie(resp: httpx.Response) -> str:
    token = resp.cookies.get("csrftoken", "")
    if token:
        return token
    for key, value in resp.headers.multi_items():
        if key.lower() == "set-cookie" and "csrftoken=" in value:
            match = re.search(r"csrftoken=([^;]+)", value)
            if match:
                return match.group(1)
    return ""


def _cookie_jar_get(jar: httpx.Cookies, name: str) -> str:
    try:
        return jar.get(name, "")
    except KeyError:
        return ""


class LeetCodeClient:
    """Minimal LeetCode client: problem browse + authenticated submit."""

    def __init__(
        self,
        *,
        site: str = "global",
        session: str = "",
        csrf: str = "",
        timeout_sec: float = 60.0,
    ) -> None:
        site_key = (site or "global").strip().lower()
        if site_key not in _ORIGINS:
            raise ValueError(f"Unsupported LEETCODE_SITE={site!r} (use global or cn)")
        self.site = site_key
        self.origin = _ORIGINS[site_key]
        self.session = session.strip()
        self._csrf = csrf.strip()
        self._timeout = timeout_sec
        self._auth_lock = asyncio.Lock()

    @classmethod
    def from_env(cls) -> LeetCodeClient:
        raw_session = os.environ.get("LEETCODE_SESSION", "")
        session, csrf_from_blob = _parse_cookie_blob(raw_session)
        csrf = os.environ.get("LEETCODE_CSRF", "") or csrf_from_blob
        return cls(
            site=os.environ.get("LEETCODE_SITE", "global"),
            session=session,
            csrf=csrf,
        )

    def is_authenticated(self) -> bool:
        return bool(self.session)

    async def ensure_csrf(self) -> str:
        if self._csrf:
            return self._csrf
        if not self.session:
            raise LeetCodeApiError("LEETCODE_SESSION is required for authenticated calls")
        async with self._auth_lock:
            if self._csrf:
                return self._csrf
            headers = {"User-Agent": _BROWSER_UA}
            async with httpx.AsyncClient(
                timeout=self._timeout,
                follow_redirects=True,
                headers=headers,
            ) as client:
                # Django sites often issue csrftoken on an anonymous visit first.
                await client.get(self.origin)
                client.cookies.set("LEETCODE_SESSION", self.session)
                paths = ("/", "/problemset/", "/problems/two-sum/")
                token = ""
                for path in paths:
                    resp = await client.get(f"{self.origin}{path}")
                    token = _csrf_from_set_cookie(resp) or _cookie_jar_get(client.cookies, "csrftoken")
                    if token:
                        break
                if not token:
                    signed_in = await self._session_signed_in(client, token="")
                    if not signed_in:
                        raise LeetCodeApiError(
                            "LEETCODE_SESSION appears expired or invalid (userStatus.isSignedIn=false).\n"
                            "Log in at leetcode.com, copy a fresh LEETCODE_SESSION cookie, and retry."
                        )
                    raise LeetCodeApiError(
                        "Could not obtain csrftoken automatically.\n"
                        "In DevTools → Application → Cookies → leetcode.com, also copy csrftoken:\n"
                        "  export LEETCODE_CSRF=\"your_csrftoken_value\"\n"
                        "Or paste both in one env var:\n"
                        "  export LEETCODE_SESSION=\"LEETCODE_SESSION=...; csrftoken=...\""
                    )
                self._csrf = token
                return self._csrf

    async def _session_signed_in(self, client: httpx.AsyncClient, *, token: str) -> bool:
        cookies: dict[str, str] = {"LEETCODE_SESSION": self.session}
        if token:
            cookies["csrftoken"] = token
        hdrs = {
            "Content-Type": "application/json",
            "Origin": self.origin,
            "Referer": self.origin + "/",
            "User-Agent": _BROWSER_UA,
        }
        if token:
            hdrs["x-csrftoken"] = token
        try:
            resp = await client.post(
                f"{self.origin}/graphql",
                json={"query": _USER_STATUS_QUERY, "variables": {}},
                headers=hdrs,
                cookies=cookies,
            )
            if resp.status_code >= 400:
                return False
            data = resp.json().get("data") or {}
            status = data.get("userStatus") or {}
            return bool(status.get("isSignedIn"))
        except (httpx.HTTPError, ValueError):
            return False

    def _headers(self, *, title_slug: str | None = None, auth: bool = False) -> dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "Origin": self.origin,
            "Referer": self.origin + "/",
            "User-Agent": _BROWSER_UA,
        }
        if title_slug:
            headers["Referer"] = f"{self.origin}/problems/{title_slug}/"
        if auth:
            if not self._csrf:
                raise LeetCodeApiError("CSRF token missing — call ensure_csrf() first")
            headers["x-csrftoken"] = self._csrf
        return headers

    def _cookies(self) -> dict[str, str]:
        cookies: dict[str, str] = {}
        if self.session:
            cookies["LEETCODE_SESSION"] = self.session
        if self._csrf:
            cookies["csrftoken"] = self._csrf
        return cookies

    async def graphql(self, query: str, variables: dict[str, Any] | None = None) -> dict[str, Any]:
        payload = {"query": query, "variables": variables or {}}
        async with httpx.AsyncClient(timeout=self._timeout) as client:
            resp = await client.post(
                f"{self.origin}/graphql",
                json=payload,
                headers=self._headers(),
                cookies=self._cookies(),
            )
        if resp.status_code >= 400:
            raise LeetCodeApiError(f"GraphQL HTTP {resp.status_code}: {resp.text[:500]}")
        data = resp.json()
        if data.get("errors"):
            raise LeetCodeApiError(f"GraphQL errors: {data['errors']}")
        return data.get("data") or {}

    async def get_problem(self, title_slug: str) -> dict[str, Any]:
        data = await self.graphql(_QUESTION_QUERY, {"titleSlug": title_slug})
        problem = data.get("question")
        if not problem:
            raise LeetCodeApiError(f"Problem not found: {title_slug}")
        topic_tags = [t.get("slug") for t in (problem.get("topicTags") or []) if t.get("slug")]
        snippets = [
            s
            for s in (problem.get("codeSnippets") or [])
            if s.get("langSlug") in {"cpp", "python3", "java"}
        ]
        similar: list[dict[str, str]] = []
        raw_similar = problem.get("similarQuestions")
        if raw_similar:
            try:
                import json

                parsed = json.loads(raw_similar)
                similar = [
                    {"titleSlug": q.get("titleSlug"), "difficulty": q.get("difficulty")}
                    for q in parsed[:3]
                    if q.get("titleSlug")
                ]
            except (TypeError, ValueError):
                similar = []
        return {
            "titleSlug": problem.get("titleSlug"),
            "questionId": problem.get("questionId"),
            "title": problem.get("title"),
            "content": problem.get("content"),
            "difficulty": problem.get("difficulty"),
            "topicTags": topic_tags,
            "codeSnippets": snippets,
            "exampleTestcases": problem.get("exampleTestcases"),
            "hints": problem.get("hints") or [],
            "similarQuestions": similar,
        }

    async def get_daily_challenge(self) -> dict[str, Any]:
        data = await self.graphql(_DAILY_QUERY)
        daily = data.get("activeDailyCodingChallengeQuestion") or {}
        return daily

    async def search_problems(
        self,
        *,
        category: str = "all-code-essentials",
        tags: list[str] | None = None,
        difficulty: str | None = None,
        search_keywords: str | None = None,
        limit: int = 10,
        offset: int = 0,
    ) -> dict[str, Any]:
        filters: dict[str, Any] = {}
        if difficulty:
            filters["difficulty"] = difficulty.upper()
        if tags:
            filters["tags"] = tags
        if search_keywords:
            filters["searchKeywords"] = search_keywords
        data = await self.graphql(
            _SEARCH_QUERY,
            {
                "categorySlug": category,
                "limit": limit,
                "skip": offset,
                "filters": filters or None,
            },
        )
        block = data.get("problemsetQuestionList") or {}
        questions = []
        for q in block.get("questions") or []:
            questions.append(
                {
                    "title": q.get("title"),
                    "titleSlug": q.get("titleSlug"),
                    "difficulty": q.get("difficulty"),
                    "acRate": q.get("acRate"),
                    "topicTags": [
                        t.get("slug") for t in (q.get("topicTags") or []) if t.get("slug")
                    ],
                }
            )
        return {"total": block.get("total", 0), "questions": questions}

    async def pick_random_problem(
        self,
        *,
        category: str = "all-code-essentials",
        tags: list[str] | None = None,
        difficulty: str | None = None,
        exclude_slugs: set[str] | frozenset[str] | None = None,
        max_attempts: int = 12,
        rng: random.Random | None = None,
    ) -> dict[str, Any]:
        """Return one random problem from LeetCode matching optional filters."""
        rng = rng or random.Random()
        probe = await self.search_problems(
            category=category,
            tags=tags,
            difficulty=difficulty,
            limit=1,
            offset=0,
        )
        total = int(probe.get("total") or 0)
        if total <= 0:
            raise LeetCodeApiError("No problems match the given filters")
        excluded = set(exclude_slugs or ())

        for _ in range(max(1, max_attempts)):
            skip = rng.randrange(total)
            page = await self.search_problems(
                category=category,
                tags=tags,
                difficulty=difficulty,
                limit=1,
                offset=skip,
            )
            questions = page.get("questions") or []
            if not questions:
                continue
            pick = questions[0]
            slug = pick.get("titleSlug")
            if slug and slug not in excluded:
                return pick

        raise LeetCodeApiError(
            f"Could not draw an eligible random problem after {max_attempts} attempts "
            f"(total={total}, excluded={len(excluded)} slugs)."
        )

    async def submit_solution(
        self,
        title_slug: str,
        lang: str,
        typed_code: str,
        *,
        question_id: str | None = None,
        timeout_ms: int = 120_000,
        poll_ms: int = 1500,
    ) -> dict[str, Any]:
        if not self.is_authenticated():
            raise LeetCodeApiError("Authentication required to submit_solution")
        await self.ensure_csrf()
        qid = question_id
        if not qid:
            problem = await self.get_problem(title_slug)
            qid = problem.get("questionId")
        if not qid:
            raise LeetCodeApiError(f"Missing questionId for {title_slug}")

        headers = self._headers(title_slug=title_slug, auth=True)
        cookies = self._cookies()
        submit_url = f"{self.origin}/problems/{title_slug}/submit/"
        body = {
            "lang": lang,
            "question_id": str(qid),
            "typed_code": typed_code,
        }

        async with httpx.AsyncClient(timeout=self._timeout) as client:
            start_resp = await client.post(submit_url, json=body, headers=headers, cookies=cookies)
            if start_resp.status_code >= 400:
                raise LeetCodeApiError(
                    f"Submit HTTP {start_resp.status_code}: {start_resp.text[:500]}"
                )
            start = start_resp.json()
            submission_id = start.get("submission_id")
            if not submission_id:
                raise LeetCodeApiError(f"Submit response missing submission_id: {start}")

            check_url = f"{self.origin}/submissions/detail/{submission_id}/check/"
            deadline = time.monotonic() + (timeout_ms / 1000.0)
            check: dict[str, Any] = {}
            while time.monotonic() < deadline:
                check_resp = await client.get(check_url, headers=headers, cookies=cookies)
                if check_resp.status_code >= 400:
                    raise LeetCodeApiError(
                        f"Check HTTP {check_resp.status_code}: {check_resp.text[:500]}"
                    )
                check = check_resp.json()
                state = str(check.get("state", "")).upper()
                if state and state != "PENDING":
                    break
                await asyncio.sleep(max(poll_ms, 200) / 1000.0)
            else:
                raise LeetCodeApiError(f"Submission check timed out after {timeout_ms}ms")

        return {
            "titleSlug": title_slug,
            "questionId": qid,
            "checkUrl": check_url,
            "check": check,
            "start": start,
        }


_shared_client: LeetCodeClient | None = None


def get_shared_client() -> LeetCodeClient:
    global _shared_client
    if _shared_client is None:
        _shared_client = LeetCodeClient.from_env()
    return _shared_client
