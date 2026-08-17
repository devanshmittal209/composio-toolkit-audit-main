"""
Reads data/apps_full.json and prints the pattern-analysis numbers needed
for the case-study page: auth method breakdown, self-serve vs gated split,
verdict breakdown overall and per category, and the most common blockers
(pulled from the 'notes' field of blocked/partial apps).

This does NOT write to the page automatically -- it prints numbers so you
can sanity-check them yourself and then transcribe the real ones into
docs/index.html (the headline-grid stats, the pattern-grid bars, and the
category module counts, which are already computed live in JS from
data.js -- this script is mainly for the prose/bar-chart sections that
are hand-written HTML, not JS-rendered).

Run from the repo root:
    python scripts/compute_patterns.py
"""
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "data" / "apps_full.json"


def verdict_class(v: str) -> str:
    v = v.lower()
    if v.startswith("ready"):
        return "ready"
    if v.startswith("partial"):
        return "partial"
    return "blocked"


def main():
    rows = json.loads(SRC.read_text())
    n = len(rows)
    print(f"Total apps: {n}\n")

    print("=== Auth method breakdown ===")
    auth_counts = Counter(r["auth"] for r in rows)
    for auth, ct in auth_counts.most_common():
        print(f"  {auth:20s} {ct:3d}  ({ct/n:.0%})")

    print("\n=== Self-serve vs gated ===")
    ss_counts = Counter(r["self_serve"] for r in rows)
    for k, ct in ss_counts.most_common():
        print(f"  {k:20s} {ct:3d}  ({ct/n:.0%})")

    print("\n=== Verdict breakdown (overall) ===")
    verdict_counts = Counter(verdict_class(r["verdict"]) for r in rows)
    for v in ["ready", "partial", "blocked"]:
        ct = verdict_counts.get(v, 0)
        print(f"  {v:10s} {ct:3d}  ({ct/n:.0%})")

    print("\n=== Verdict breakdown by category ===")
    cats = sorted(set(r["cat"] for r in rows))
    for cat in cats:
        cat_rows = [r for r in rows if r["cat"] == cat]
        ready = sum(1 for r in cat_rows if verdict_class(r["verdict"]) == "ready")
        print(f"  {cat:30s} {ready}/{len(cat_rows)} ready")

    print("\n=== Categories that are 100% ready (easy-win clusters) ===")
    for cat in cats:
        cat_rows = [r for r in rows if r["cat"] == cat]
        if all(verdict_class(r["verdict"]) == "ready" for r in cat_rows):
            print(f"  {cat} ({len(cat_rows)} apps)")

    print("\n=== Categories that are majority blocked/partial (needs-outreach clusters) ===")
    for cat in cats:
        cat_rows = [r for r in rows if r["cat"] == cat]
        not_ready = sum(1 for r in cat_rows if verdict_class(r["verdict"]) != "ready")
        if not_ready > len(cat_rows) / 2:
            print(f"  {cat}: {not_ready}/{len(cat_rows)} not ready")

    print("\n=== Blocked/partial apps -- eyeball these 'notes' for common blocker language ===")
    print("    (no auto-clustering here on purpose -- read them yourself, don't let")
    print("    a script invent the 'most common blocker' finding for you)")
    for r in rows:
        if verdict_class(r["verdict"]) != "ready":
            print(f"  [{r['cat']}] {r['app']}: {r['notes']}")


if __name__ == "__main__":
    main()
