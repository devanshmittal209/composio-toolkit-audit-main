"""
Offline tests for research_agent.py — everything that doesn't need a live
COMPOSIO_API_KEY or network access: JSON extraction, schema validation,
checkpoint save/load/resume, URL ranking, and argument-name mapping.

    python scripts/test_research_agent.py

Run this before spending any real Groq/Composio calls — it's free and
catches the boring bugs (typos, off-by-ones, bad JSON parsing) that would
otherwise burn API calls to discover.
"""
import json
import tempfile
from pathlib import Path

from research_agent import (
    extract_json,
    validate_schema,
    load_checkpoint,
    save_checkpoint,
    domain_of,
    rank_candidate_urls,
    map_arguments,
    SchemaError,
)

passed = failed = 0


def check(label: str, cond: bool):
    global passed, failed
    if cond:
        passed += 1
        print(f"  ok   {label}")
    else:
        failed += 1
        print(f"  FAIL {label}")


print("extract_json")
check("plain JSON", extract_json('{"a": 1}') == {"a": 1})
check("markdown-fenced JSON", extract_json('```json\n{"a": 1}\n```') == {"a": 1})
check("JSON with prose around it", extract_json('Sure, here:\n{"a": 1}\nDone.') == {"a": 1})
try:
    extract_json("no json here")
    check("raises on no JSON", False)
except SchemaError:
    check("raises on no JSON", True)

print("validate_schema")
full = {
    "auth": "OAuth2", "self_serve": "self-serve", "notes": "x", "api": "REST",
    "mcp": "none", "verdict": "ready", "evidence": "docs.example.com", "confidence": "high",
}
try:
    validate_schema("Example", full)
    check("valid row passes", True)
except SchemaError:
    check("valid row passes", False)

missing = dict(full)
del missing["evidence"]
try:
    validate_schema("Example", missing)
    check("missing field raises", False)
except SchemaError:
    check("missing field raises", True)

print("checkpoint save/load")
with tempfile.TemporaryDirectory() as td:
    out = Path(td) / "apps_full.json"
    check("no file -> empty checkpoint", load_checkpoint(out) == {})
    rows = {1: {"id": 1, "app": "A"}, 2: {"id": 2, "app": "B"}}
    save_checkpoint(out, rows)
    check("round-trips", load_checkpoint(out) == rows)
    check("written as sorted JSON array", json.loads(out.read_text())[0]["id"] == 1)
    out.write_text("not valid json {{{")
    check("corrupt file -> empty checkpoint, no crash", load_checkpoint(out) == {})
    save_checkpoint(out, rows)
    resumed = load_checkpoint(out)
    resumed[3] = {"id": 3, "app": "C"}
    save_checkpoint(out, resumed)
    check("resume adds without dropping prior rows", len(load_checkpoint(out)) == 3)

print("domain_of / rank_candidate_urls")
check("domain_of strips scheme and www", domain_of("https://www.developer.salesforce.com/docs") == "developer.salesforce.com")
urls = [
    "https://medium.com/some-blog-post-about-salesforce-api",
    "https://developer.salesforce.com/docs/apis",
    "https://g2.com/products/salesforce/reviews",
    "https://reddit.com/r/salesforce/comments/xyz",
]
ranked = rank_candidate_urls(urls)
check("primary docs domain ranked first", ranked[0] == "https://developer.salesforce.com/docs/apis")
check("aggregator/SEO domains ranked after preferred", ranked.index("https://medium.com/some-blog-post-about-salesforce-api") > 0)

print("map_arguments")
check(
    "exact field name match",
    map_arguments(["query", "max_results"], {"query": "salesforce api"}) == {"query": "salesforce api"},
)
check(
    "synonym match (q -> query)",
    map_arguments(["q", "num_results"], {"query": "salesforce api"}) == {"q": "salesforce api"},
)
check(
    "queries list-wrapping for search-tool-style schema",
    map_arguments(["queries"], {"query": "salesforce api"}) == {"queries": [{"query": "salesforce api"}]},
)
try:
    map_arguments(["totally_unrelated_field"], {"query": "x"})
    check("raises when no field matches", False)
except SchemaError:
    check("raises when no field matches", True)

print(f"\n{passed} passed, {failed} failed")
raise SystemExit(1 if failed else 0)
