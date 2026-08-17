"""
Simulated end-to-end test of research_one(): a fake Composio backend that
returns canned tool responses, so the real orchestration logic (search ->
rank URLs -> fetch -> extract -> validate -> retry-on-bad-fetch) runs for
real, without needing a live COMPOSIO_API_KEY.

This is explicitly a simulation, not a live run — labeled as such. It
proves the pipeline's *shape* is correct; it can't prove Composio's real
tool schemas match what we're assuming (that's what --inspect-tools and a
real --limit 3 smoke test are for, documented in the README).

    python scripts/test_research_agent_integration.py
"""
import research_agent as ra

passed = failed = 0


def check(label: str, cond: bool):
    global passed, failed
    if cond:
        passed += 1
        print(f"  ok   {label}")
    else:
        failed += 1
        print(f"  FAIL {label}")


class FakeToolSchemaCache:
    """Fixed schemas matching our best-guess field names, so map_arguments
    resolves via exact match — this test is about orchestration, not schema
    discovery (that's exercised separately by the synonym-matching unit
    tests in test_research_agent.py)."""

    SCHEMAS = {
        ra.SEARCH_TOOL: {"query": {}},
        ra.FETCH_TOOL: {"url": {}},
        ra.CHAT_TOOL: {"messages": {}, "model": {}},
    }

    def input_field_names(self, slug):
        return list(self.SCHEMAS[slug].keys())

    def print_schema(self, slug):
        pass


class FakeComposio:
    """Canned responses keyed by tool slug + call count, simulating:
    - a search that returns a junk aggregator link first, real docs second
    - a fetch that fails (too short) on the junk link, succeeds on real docs
    - a Groq chat call that returns a valid verdict grounded in the fetched text
    """

    def __init__(self):
        self.calls = []

    def execute(self, slug, user_id, arguments):
        self.calls.append((slug, arguments))
        if slug == ra.SEARCH_TOOL:
            return {
                "data": {
                    "results": [
                        {"url": "https://medium.com/some-seo-listicle-about-the-app"},
                        # thin landing page — ranks first (developer.* domain) but has
                        # nothing useful on it, so the pipeline must fall through to docs2
                        {"url": "https://developer.example.com/"},
                        {"url": "https://developer.example.com/docs/auth"},
                    ]
                }
            }
        if slug == ra.FETCH_TOOL:
            url = arguments["url"]
            if url == "https://developer.example.com/":
                return {"data": {"content": "Welcome to Example."}}  # too short -> triggers fallback
            if "medium.com" in url:
                return {"data": {"content": "short"}}  # never reached: not in top-2 ranked
            return {
                "data": {
                    "content": (
                        "Example API uses OAuth2. Free developer sandbox available, "
                        "no credit card required. REST API, well documented, covers "
                        "most resources with predictable pagination and webhooks. "
                        "No official MCP server exists yet, though a couple of "
                        "community wrappers exist on GitHub. Rate limits are generous "
                        "on the free tier and there is no approval step to get started."
                    )
                }
            }
        if slug == ra.CHAT_TOOL:
            # simulate Groq reading the fetched text and returning a grounded verdict
            return {
                "data": {
                    "choices": [
                        {
                            "message": {
                                "content": (
                                    '{"auth": "OAuth2", "self_serve": "self-serve", '
                                    '"notes": "Free dev sandbox, no card required.", '
                                    '"api": "REST, well documented", "mcp": "none", '
                                    '"verdict": "ready", "evidence": "developer.example.com", '
                                    '"confidence": "high"}'
                                )
                            }
                        }
                    ]
                }
            }
        raise AssertionError(f"unexpected slug {slug}")


class FakeToolsNamespace:
    def __init__(self, backend: FakeComposio):
        self._backend = backend

    def execute(self, slug, user_id, arguments):
        return self._backend.execute(slug, user_id, arguments)

    def get(self, user_id, tools):
        return None  # unused; ComposioResearcher.schemas is swapped out below


class FakeComposioClient:
    """Mimics the real Composio object's shape: composio.tools.execute(...)."""

    def __init__(self, backend: FakeComposio):
        self.tools = FakeToolsNamespace(backend)


print("simulated end-to-end research_one()")
researcher = ra.ComposioResearcher.__new__(ra.ComposioResearcher)  # skip real __init__ (no API key needed)
backend = FakeComposio()
researcher.composio = FakeComposioClient(backend)
researcher.user_id = "test-user"
researcher.schemas = FakeToolSchemaCache()

row = {"id": 1, "cat": "Test", "app": "ExampleApp", "desc": "A test app"}
result = ra.research_one(researcher, row)

check("returns all required fields", all(f in result for f in ra.REQUIRED_FIELDS))
check("preserves id/cat/app/desc from input row", result["id"] == 1 and result["app"] == "ExampleApp")
check("verdict grounded in fetched text (ready)", result["verdict"] == "ready")
check("evidence points at the real docs domain, not the junk one", result["evidence"] == "developer.example.com")

search_calls = [c for c in backend.calls if c[0] == ra.SEARCH_TOOL]
fetch_calls = [c for c in backend.calls if c[0] == ra.FETCH_TOOL]
chat_calls = [c for c in backend.calls if c[0] == ra.CHAT_TOOL]
check("searched exactly once", len(search_calls) == 1)
check("fetched twice: thin ranked-first page failed short-content check, fell back to second candidate", len(fetch_calls) == 2)
check("never even tried the medium.com link — it was correctly deprioritized out of the top 2",
      all("medium.com" not in c[1]["url"] for c in fetch_calls))
check("first fetch attempt was the thin developer.example.com/ landing page",
      fetch_calls[0][1]["url"] == "https://developer.example.com/")
check("second fetch attempt was the real docs page, which succeeded",
      fetch_calls[1][1]["url"] == "https://developer.example.com/docs/auth")
check("only extracted once, from the successful fetch", len(chat_calls) == 1)

print(f"\n{passed} passed, {failed} failed")
raise SystemExit(1 if failed else 0)
