# Composio Toolkit Readiness Audit — 100 Apps

Live case-study page: `docs/index.html` (deployed via GitHub Pages from this repo).

## What this is

A research pass over the 100 apps in the brief, scoring each for agent-toolkit readiness: auth method, self-serve vs. gated access, API surface, MCP status, and a buildability verdict, backed by a cited evidence URL. Pattern analysis and an honest accuracy check are on the page.

## How the research agent works

`scripts/research_agent.py` runs using **Composio's API and search tools**. For each app it:

1. Calls `COMPOSIO_SEARCH_DUCK_DUCK_GO` (via Composio) to search for the app's official developer/auth docs.
2. Ranks the results with a simple, auditable domain heuristic — `developer.*` / `docs.*` / `api.*` / official GitHub repos are preferred; aggregators and SEO content (Medium, G2, Reddit, etc.) are deprioritized.
3. Calls `COMPOSIO_SEARCH_FETCH_URL_CONTENT` to actually fetch and read the top candidate. If the page is too thin (e.g. a bare landing page), it falls back to the next-ranked candidate.
4. Calls `COMPOSIO_SEARCH_GROQ_CHAT` through Composio to extract a structured verdict grounded in the fetched documentation, rather than relying only on general model knowledge. The model is instructed to flag low-confidence results rather than guess.

Steps 1–3 are scripted rather than left entirely to a model's judgement — deterministic, cheap, and auditable. Step 4 is where model judgement is used to interpret documentation and produce the structured research record.

Output is checkpointed to `data/apps_full.json` after every app, so the run is resumable. Failures are logged separately to `data/research_errors.json`.

### Where a human was needed

- Judgment calls on borderline access models and buildability verdicts.
- Reviewing ambiguous or low-confidence results.
- The final accuracy verification pass — a genuine hand cross-check against the cited documentation, not a second AI pass grading the first.
- Identifying cases where the agent's evidence was stale, incomplete, or too broad for the conclusion it made.

## Running it

```bash
pip install -r requirements.txt
export COMPOSIO_API_KEY=...

# sanity check the Composio tool schemas
python scripts/research_agent.py --inspect-tools

# smoke test
python scripts/research_agent.py --apps data/apps_seed.json --out /tmp/smoke_test.json --limit 3

# full run (resumable)
python scripts/research_agent.py --apps data/apps_seed.json --out data/apps_full.json