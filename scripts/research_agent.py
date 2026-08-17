#!/usr/bin/env python3
"""
research_agent.py — researches the 100 apps using ONLY Composio.

Zero Anthropic API spend. The reasoning step runs on Groq's free tier
(no credit card, generous rate limits), called *through* Composio's own
COMPOSIO_SEARCH toolkit — so the entire pipeline is driven by one
COMPOSIO_API_KEY and nothing else. This is deliberately "Composio's own
SDK" end to end, per the brief.

Pipeline per app (deterministic, not model-driven — see note below):
  1. COMPOSIO_SEARCH_DUCK_DUCK_GO  — search "<app> API OAuth2 developer docs"
  2. pick the best candidate URL with a simple domain heuristic
     (developer.* / docs.* / api.* / official github.com — prefer these
     over aggregators and SEO content, exactly like the brief asks)
  3. COMPOSIO_SEARCH_FETCH_URL_CONTENT — actually read that page
  4. COMPOSIO_SEARCH_GROQ_CHAT — extract the structured JSON verdict from
     what was actually fetched, grounded in real text, not memory

Why steps 1-2 are scripted rather than left to a model's judgement: it's
cheaper, deterministic, and easier to audit ("why did it pick this URL"
has a one-line answer instead of being buried in a model's tool-call
reasoning) for a pipeline over 100 near-identical apps. The one place a
model's judgement genuinely earns its keep — reading a messy docs page
and extracting a structured, opinionated verdict — is exactly where step
4 uses one.

Schema introspection instead of guessing:
  I don't have verified parameter names for the three Composio tools
  above from documentation alone. Rather than hardcode guesses that could
  silently produce wrong calls, this script fetches each tool's real input
  schema from Composio at startup (composio.tools.get — free, no LLM
  involved) and maps logical arguments onto it. Run with --inspect-tools
  to print the three schemas and confirm they look sane before spending
  any real Groq calls.

Resumability: output is checkpointed to --out after every app (atomic
write). Rerun the same command to resume; already-checkpointed ids are
skipped.

Usage:
  pip install -r requirements.txt
  export COMPOSIO_API_KEY=...        # composio.dev — free tier is enough

  python scripts/research_agent.py --inspect-tools      # sanity check, no cost
  python scripts/research_agent.py --apps data/apps_seed.json --out data/apps_full.json --limit 3   # smoke test
  python scripts/research_agent.py --apps data/apps_seed.json --out data/apps_full.json             # full run
"""

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from composio import Composio

SEARCH_TOOL = "COMPOSIO_SEARCH_DUCK_DUCK_GO"
FETCH_TOOL = "COMPOSIO_SEARCH_FETCH_URL_CONTENT"
CHAT_TOOL = "COMPOSIO_SEARCH_GROQ_CHAT"
GROQ_MODEL = "openai/gpt-oss-120b"  # llama-3.3-70b-versatile was decommissioned by Groq
# (deprecated June 17, 2026, fully removed by Aug 2026). This is Groq's
# recommended replacement: https://console.groq.com/docs/deprecations

MAX_SEARCH_RESULTS_CONSIDERED = 5
FETCH_CHAR_LIMIT = 6000          # keep the extraction prompt small/cheap
REQUIRED_FIELDS = ["auth", "self_serve", "notes", "api", "mcp", "verdict", "evidence"]

# Prefer primary developer/docs sources over aggregators and SEO content,
# exactly as the brief asks. Lower index = stronger preference.
PREFERRED_DOMAIN_HINTS = ["developer.", "developers.", "docs.", "api.", "github.com"]
DEPRIORITIZED_DOMAIN_HINTS = [
    "medium.com", "reddit.com", "quora.com", "youtube.com", "pinterest.",
    "wikipedia.org", "g2.com", "capterra.com", "trustradius.com",
]

SYSTEM_PROMPT = """You are auditing SaaS apps for AI-agent-toolkit readiness — \
the same kind of assessment done before building an integration.

You will be given the app's name and the text of a page fetched from what \
should be its official developer/API documentation. Read it and extract a \
verdict. If the fetched text is clearly NOT official docs (e.g. it's a \
marketing homepage, a 404, or an unrelated page), say so honestly rather \
than guessing.

Return ONLY a JSON object (no markdown fences, no prose before or after) \
with exactly this schema:

{
  "auth": "<short auth method string, e.g. 'OAuth2', 'API key', 'OAuth2 / API token'>",
  "self_serve": "<'self-serve' | 'gated' | a short qualifier if mixed, e.g. 'self-serve (sandbox)'>",
  "notes": "<one short sentence: the single most important caveat a builder needs>",
  "api": "<API surface: protocol(s) + how extensive/documented it is>",
  "mcp": "<'official' | 'community only' | 'none' | 'none yet' — whether an MCP server exists for this app; say 'unknown' if the fetched page gives no signal>",
  "verdict": "<'ready' | 'ready (<qualifier>)' | 'partial - <specific blocker>' | 'blocked - <specific blocker>'>",
  "evidence": "<the domain of the page you were given, e.g. 'developer.salesforce.com'>",
  "confidence": "<'high' if the fetched page was clearly official docs and answered the question, 'low' if the page was ambiguous, off-topic, or thin>"
}

Be specific in "verdict" about WHAT blocks it. Keep "notes" to one sentence. \
If the page didn't actually answer whether auth/self-serve is possible, say \
so in "notes" and set confidence to "low" rather than inventing an answer."""


class SchemaError(ValueError):
    pass


class ToolSchemaCache:
    """Fetches and caches each Composio tool's real input schema so we can
    map logical arguments onto whatever the actual field names are, instead
    of hardcoding guesses."""

    def __init__(self, composio: Composio, user_id: str):
        self.composio = composio
        self.user_id = user_id
        self._cache: dict[str, dict[str, Any]] = {}

    def get(self, slug: str) -> dict[str, Any]:
        if slug not in self._cache:
            tools = self.composio.tools.get(user_id=self.user_id, tools=[slug])
            if not tools:
                raise SchemaError(f"Composio returned no tool for slug {slug!r} — check it's the right slug")
            self._cache[slug] = tools[0]
        return self._cache[slug]

    def input_field_names(self, slug: str) -> list[str]:
        tool = self.get(slug)
        # Schema shape varies by SDK version/provider format. Current
        # composio (0.19.x) returns OpenAI-function-style tools:
        # {"type": "function", "function": {"parameters": {"properties": {...}}}}
        # Fall back to a few other shapes defensively, since we're
        # intentionally not hardcoding one specific version's format.
        schema = (
            tool.get("function", {}).get("parameters")
            or tool.get("input_schema")
            or tool.get("inputSchema")
            or tool.get("parameters")
            or {}
        )
        props = schema.get("properties", {})
        return list(props.keys())

    def print_schema(self, slug: str) -> None:
        tool = self.get(slug)
        print(f"\n=== {slug} ===")
        print(json.dumps(tool, indent=2, default=str)[:3000])


def map_arguments(field_names: list[str], logical: dict[str, str]) -> dict[str, Any]:
    """Map logical arg names (e.g. 'query', 'url') onto whatever the real
    schema calls them, trying exact match first, then common synonyms."""
    synonyms = {
        "query": ["query", "q", "search_query", "queries"],
        "url": ["url", "link", "page_url", "target_url", "urls"],
        "messages": ["messages", "chat_messages"],
        "model": ["model", "model_id", "model_name"],
    }
    out: dict[str, Any] = {}
    for logical_key, value in logical.items():
        candidates = synonyms.get(logical_key, [logical_key])
        match = next((c for c in candidates if c in field_names), None)
        if match is None:
            raise SchemaError(
                f"couldn't map logical arg '{logical_key}' onto real schema fields {field_names} "
                f"— run with --inspect-tools to see the full schema and fix the synonym list above"
            )
        # 'queries' on the search tool is often a list of query objects, not a bare string
        if match == "queries" and logical_key == "query":
            out[match] = [{"query": value}]
        # current FETCH_TOOL schema takes 'urls': [str, ...] rather than a bare 'url' string
        elif match == "urls" and logical_key == "url":
            out[match] = [value]
        else:
            out[match] = value
    return out


def domain_of(url: str) -> str:
    try:
        return urlparse(url).netloc.replace("www.", "")
    except Exception:
        return url


def rank_candidate_urls(urls: list[str]) -> list[str]:
    def score(url: str) -> tuple:
        d = domain_of(url).lower()
        preferred = min([i for i, hint in enumerate(PREFERRED_DOMAIN_HINTS) if hint in d], default=99)
        deprioritized = any(hint in d for hint in DEPRIORITIZED_DOMAIN_HINTS)
        return (deprioritized, preferred)

    return sorted(urls, key=score)


def extract_json(text: str) -> dict[str, Any]:
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.lower().startswith("json"):
            text = text[4:]
        text = text.strip()
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        raise SchemaError("no JSON object found in extraction response")
    return json.loads(text[start : end + 1])


def validate_schema(app_name: str, obj: dict[str, Any]) -> None:
    missing = [f for f in REQUIRED_FIELDS if f not in obj or not str(obj[f]).strip()]
    if missing:
        raise SchemaError(f"{app_name}: missing/empty fields {missing}")


def load_checkpoint(out_path: Path) -> dict[int, dict[str, Any]]:
    if not out_path.exists():
        return {}
    try:
        return {row["id"]: row for row in json.loads(out_path.read_text())}
    except (json.JSONDecodeError, KeyError):
        print(f"WARNING: {out_path} isn't valid checkpoint JSON — starting fresh", file=sys.stderr)
        return {}


def save_checkpoint(out_path: Path, rows_by_id: dict[int, dict[str, Any]]) -> None:
    ordered = [rows_by_id[k] for k in sorted(rows_by_id)]
    tmp = out_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(ordered, indent=2))
    tmp.replace(out_path)


class ComposioResearcher:
    def __init__(self, api_key: str, user_id: str = "toolkit-audit-runner"):
        # Current Composio versions require pinning a toolkit version for
        # manual tools.execute() calls ("latest" isn't accepted). This
        # script deliberately doesn't pin toolkit versions — it always
        # wants whatever's current — so we opt into skipping that check
        # rather than hardcoding version strings that'll go stale.
        # NOTE: passing dangerously_skip_version_check to the Composio()
        # constructor alone does NOT suppress the error on manual
        # tools.execute() calls — it has to be passed on each execute()
        # call itself (see _execute below). Kept here too in case other
        # (non-manual) SDK paths respect the constructor-level setting.
        self.composio = Composio(api_key=api_key, dangerously_skip_version_check=True)
        self.user_id = user_id
        self.schemas = ToolSchemaCache(self.composio, user_id)

    def _execute(self, slug: str, logical_args: dict[str, str]) -> dict[str, Any]:
        fields = self.schemas.input_field_names(slug)
        args = map_arguments(fields, logical_args)
        result = self.composio.tools.execute(
            slug=slug,
            user_id=self.user_id,
            arguments=args,
            dangerously_skip_version_check=True,
        )
        if isinstance(result, dict) and result.get("successful") is False:
            raise RuntimeError(f"{slug} call failed: {result.get('error')}")
        return result

    def search(self, query: str) -> list[str]:
        result = self._execute(SEARCH_TOOL, {"query": query})
        data = result.get("data", result)
        # search tools vary in exact result shape; pull anything link-shaped out
        urls: list[str] = []

        def walk(obj: Any) -> None:
            if isinstance(obj, dict):
                for k, v in obj.items():
                    if k.lower() in ("url", "link") and isinstance(v, str) and v.startswith("http"):
                        urls.append(v)
                    else:
                        walk(v)
            elif isinstance(obj, list):
                for item in obj:
                    walk(item)

        walk(data)
        seen, deduped = set(), []
        for u in urls:
            if u not in seen:
                seen.add(u)
                deduped.append(u)
        return deduped[:MAX_SEARCH_RESULTS_CONSIDERED]

    def fetch(self, url: str) -> str:
        result = self._execute(FETCH_TOOL, {"url": url})
        data = result.get("data", result)
        if isinstance(data, str):
            text = data
        elif isinstance(data, dict):
            # current FETCH_TOOL takes a list of urls and returns a
            # results-list shape (Exa-style), e.g. {"results": [{"url":..., "text":...}]}
            results = data.get("results")
            if isinstance(results, list) and results:
                match = next((r for r in results if isinstance(r, dict) and r.get("url") == url), results[0])
                text = match.get("text") or match.get("content") or json.dumps(match)
            else:
                text = data.get("content") or data.get("text") or data.get("body") or json.dumps(data)
        else:
            text = str(data)
        return text[:FETCH_CHAR_LIMIT]

    def extract_verdict(self, app_row: dict[str, Any], page_url: str, page_text: str) -> dict[str, Any]:
        user_prompt = (
            f"App: {app_row['app']}\n"
            f"Category: {app_row.get('cat', '')}\n"
            f"Known as: {app_row.get('desc', '')}\n"
            f"Fetched page: {page_url}\n\n"
            f"--- PAGE TEXT ---\n{page_text}\n--- END PAGE TEXT ---\n\n"
            "Extract the verdict now, per the schema in your instructions."
        )
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]
        result = self._execute(CHAT_TOOL, {"messages": messages, "model": GROQ_MODEL})
        data = result.get("data", result)
        # chat-completion-shaped response (OpenAI/Groq style) or a bare string
        if isinstance(data, str):
            raw_text = data
        elif isinstance(data, dict):
            raw_text = (
                data.get("content")
                or data.get("text")
                or data.get("choices", [{}])[0].get("message", {}).get("content", "")
                or json.dumps(data)
            )
        else:
            raw_text = str(data)
        return extract_json(raw_text)


def research_one(researcher: ComposioResearcher, app_row: dict[str, Any]) -> dict[str, Any]:
    app_name = app_row["app"]
    query = f"{app_name} API OAuth2 developer docs"
    urls = researcher.search(query)
    if not urls:
        # broaden once before giving up — matches what a human would do
        urls = researcher.search(f"{app_name} developer portal authentication")
    if not urls:
        raise SchemaError(f"{app_name}: search returned no candidate URLs for '{query}'")

    ranked = rank_candidate_urls(urls)
    last_error = None
    for url in ranked[:2]:  # try the best candidate, then the second-best on failure
        try:
            page_text = researcher.fetch(url)
            if len(page_text.strip()) < 200:
                last_error = SchemaError(f"fetched page too short/empty: {url}")
                continue
            verdict = researcher.extract_verdict(app_row, url, page_text)
            validate_schema(app_name, verdict)
            return {"id": app_row["id"], "cat": app_row["cat"], "app": app_name, "desc": app_row["desc"], **verdict}
        except (SchemaError, RuntimeError, json.JSONDecodeError) as e:
            last_error = e
            continue
    raise last_error or SchemaError(f"{app_name}: exhausted candidate URLs {ranked[:2]}")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--apps", default="data/apps_seed.json")
    p.add_argument("--out", default="data/apps_full.json")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--only", default=None, help="comma-separated app names to (re)run")
    p.add_argument("--errors-out", default="data/research_errors.json")
    p.add_argument("--sleep", type=float, default=1.5, help="seconds between apps (be polite to free-tier rate limits)")
    p.add_argument("--inspect-tools", action="store_true", help="print the 3 tool schemas and exit — no cost, no apps processed")
    args = p.parse_args()

    api_key = os.environ.get("COMPOSIO_API_KEY")
    if not api_key:
        print("ERROR: COMPOSIO_API_KEY not set", file=sys.stderr)
        return 1

    researcher = ComposioResearcher(api_key)

    if args.inspect_tools:
        for slug in (SEARCH_TOOL, FETCH_TOOL, CHAT_TOOL):
            researcher.schemas.print_schema(slug)
        return 0

    apps_path, out_path, errors_path = Path(args.apps), Path(args.out), Path(args.errors_out)
    seed = json.loads(apps_path.read_text())
    if args.limit:
        seed = seed[: args.limit]
    only = {s.strip().lower() for s in args.only.split(",")} if args.only else None

    rows_by_id = load_checkpoint(out_path)
    errors: list[dict[str, Any]] = json.loads(errors_path.read_text()) if errors_path.exists() else []

    def needs_run(row: dict[str, Any]) -> bool:
        if only is not None:
            return row["app"].lower() in only
        return row["id"] not in rows_by_id

    todo = [row for row in seed if needs_run(row)]
    print(f"{len(todo)} apps to research (of {len(seed)} total, {len(rows_by_id)} already checkpointed)")
    print("Running entirely on COMPOSIO_API_KEY — search + fetch + Groq chat, all via Composio.\n")

    for i, row in enumerate(todo, 1):
        print(f"[{i}/{len(todo)}] {row['app']} ...", end=" ", flush=True)
        try:
            merged = research_one(researcher, row)
        except Exception as e:  # noqa: BLE001 — one app's failure can't kill the batch
            print(f"FAILED: {e}")
            errors.append({"id": row["id"], "app": row["app"], "error": str(e), "trace": traceback.format_exc()})
            errors_path.write_text(json.dumps(errors, indent=2))
            time.sleep(args.sleep)
            continue

        rows_by_id[row["id"]] = merged
        save_checkpoint(out_path, rows_by_id)
        print(f"ok -> {merged.get('verdict')} (confidence: {merged.get('confidence', '?')})")
        time.sleep(args.sleep)

    print(f"\nDone. {len(rows_by_id)}/{len(seed)} apps in {out_path}. {len(errors)} failures logged to {errors_path}.")
    if errors:
        print("Re-run the same command to retry failed/missing apps (they were never checkpointed).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
