"""
Build an inter-rater reliability sample (~50 reviews) spanning:
- all 4 app_ids in coding_corpus.csv
- all major theme buckets from llm_thematic_coder.py (T1–T10, T7a–T7d, OTHER)

Because coded_results.csv may be missing valid LLM themes, this script uses
keyword heuristics only to *stratify* diversity (not as gold labels).

Usage:
  python scripts/sample_inter_rater_reliability.py \\
    --input outputs/predictions/coding_corpus.csv \\
    --output outputs/inter_rater_sample_50.csv \\
    --n 50 --seed 42
"""

from __future__ import annotations

import argparse
import csv
import random
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Set, Tuple

# Order: theme id -> (description snippet, regex patterns)
THEME_PATTERNS: List[Tuple[str, List[str]]] = [
    ("T1", [r"\b(audio|sound|voice|pronounc|robotic|microphone|mic)\b"]),
    ("T2", [r"\b(image|picture|visual|graphic|video|context)\b"]),
    ("T3", [r"\b(repeat|praise|feedback|wrong answer|great job)\b"]),
    ("T4", [r"\b(vocabular|language|phrase|word|multilingual|bilingual|translate)\b"]),
    ("T5", [r"\b(aac|nonverbal|communicat|symbol|picture.?based)\b"]),
    ("T6", [r"\b(ar\b|augmented reality|camera|interactive)\b"]),
    ("T7a", [r"\b(crash|freeze|freezes|stuck|loading|session)\b"]),
    ("T7b", [r"\b(navigation|menu|button|interface|ui\b|screen)\b"]),
    ("T7c", [r"\b(android|iphone|ipad|tablet|platform|device)\b"]),
    ("T7d", [r"\b(login|password|account|progress|save|subscription)\b"]),
    ("T8", [r"\b(autism|social stor|eye contact|inappropriate|norm)\b"]),
    ("T9", [r"\b(age|toddler|old|young|advanced|nonverbal child)\b"]),
    ("T10", [r"\b(swipe|touch|motor|tap|finger|gesture)\b"]),
]

COMPILED: Dict[str, re.Pattern] = {}
for tid, pats in THEME_PATTERNS:
    COMPILED[tid] = re.compile("|".join(f"({p})" for p in pats), re.I)


def themes_for_text(text: str) -> Set[str]:
    if not text or not str(text).strip():
        return {"OTHER"}
    s = str(text)
    found: Set[str] = set()
    for tid, rx in COMPILED.items():
        if rx.search(s):
            found.add(tid)
    if not found:
        found.add("OTHER")
    return found


def short_app(app_id: str) -> str:
    if "speechblubs" in app_id:
        return "Speech Blubs"
    if "abc_kids" in app_id:
        return "ABC Kids Tracing"
    if "autispark" in app_id:
        return "AutiSpark"
    if app_id == "proloquo2go":
        return "Proloquo2Go"
    return app_id[:40] + "…" if len(app_id) > 40 else app_id


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--input",
        type=Path,
        default=Path("outputs/predictions/coding_corpus.csv"),
    )
    ap.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/inter_rater_sample_50.csv"),
    )
    ap.add_argument("--n", type=int, default=50, help="Target sample size")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if not args.input.exists():
        raise FileNotFoundError(args.input)

    rng = random.Random(args.seed)

    rows: List[dict] = []
    with args.input.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows.append(dict(r))

    # Per-theme candidate pools (uid -> row)
    theme_candidates: Dict[str, List[dict]] = {t[0]: [] for t in THEME_PATTERNS}
    theme_candidates["OTHER"] = []

    uid_to_themes: Dict[str, Set[str]] = {}
    for r in rows:
        uid = (r.get("uid") or "").strip()
        content = r.get("content") or ""
        ts = themes_for_text(content)
        uid_to_themes[uid] = ts
        for t in ts:
            if t in theme_candidates:
                theme_candidates[t].append(r)

    # De-dupe lists by uid per theme
    def dedupe_by_uid(lst: List[dict]) -> List[dict]:
        seen: Set[str] = set()
        out: List[dict] = []
        for r in lst:
            u = (r.get("uid") or "").strip()
            if u and u not in seen:
                seen.add(u)
                out.append(r)
        return out

    for k in list(theme_candidates.keys()):
        theme_candidates[k] = dedupe_by_uid(theme_candidates[k])

    theme_order = [t[0] for t in THEME_PATTERNS] + ["OTHER"]
    selected: List[dict] = []
    picked_uids: Set[str] = set()

    # Pass 1: try one review per theme bucket (diverse apps when possible)
    for tid in theme_order:
        pool = [r for r in theme_candidates.get(tid, []) if (r.get("uid") or "").strip() not in picked_uids]
        if not pool:
            continue
        # Prefer app that is underrepresented among selected
        app_counts = defaultdict(int)
        for r in selected:
            app_counts[r.get("app_id", "")] += 1
        pool_sorted = sorted(
            pool,
            key=lambda r: (app_counts.get(r.get("app_id", ""), 0), rng.random()),
        )
        choice = pool_sorted[0]
        uid = (choice.get("uid") or "").strip()
        picked_uids.add(uid)
        selected.append(choice)

    # Remaining rows pool
    remaining = [r for r in rows if (r.get("uid") or "").strip() not in picked_uids]
    rng.shuffle(remaining)

    # Pass 2: balance apps toward ~n/4 each
    target = args.n
    apps = sorted({r.get("app_id", "") for r in rows if r.get("app_id")})
    if len(apps) != 4:
        # Still work with whatever app_ids exist
        pass

    per_app_target = max(1, target // max(1, len(apps)))
    app_counts = defaultdict(int)
    for r in selected:
        app_counts[r.get("app_id", "")] += 1

    def app_deficit(aid: str) -> int:
        return per_app_target - app_counts.get(aid, 0)

    while len(selected) < target and remaining:
        # Pick app with largest deficit
        aids = sorted(apps, key=lambda a: (-app_deficit(a), rng.random()))
        pick_app = None
        for a in aids:
            if app_deficit(a) > 0:
                pick_app = a
                break
        if pick_app is None:
            pick_app = aids[0]

        nxt = None
        for i, r in enumerate(remaining):
            if r.get("app_id") == pick_app:
                nxt = remaining.pop(i)
                break
        if nxt is None:
            nxt = remaining.pop()

        uid = (nxt.get("uid") or "").strip()
        if uid in picked_uids:
            continue
        picked_uids.add(uid)
        app_counts[nxt.get("app_id", "")] += 1
        selected.append(nxt)

    # If still short (small corpus), take any remaining
    while len(selected) < target and remaining:
        nxt = remaining.pop()
        uid = (nxt.get("uid") or "").strip()
        if uid in picked_uids:
            continue
        picked_uids.add(uid)
        selected.append(nxt)

    # Trim if over
    selected = selected[:target]

    # Write output
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "uid",
        "app_id",
        "app_short",
        "heuristic_themes",
        "score",
        "p_informative",
        "content",
    ]
    with args.output.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for r in selected:
            uid = (r.get("uid") or "").strip()
            ts = sorted(uid_to_themes.get(uid, set()))
            w.writerow(
                {
                    "uid": uid,
                    "app_id": r.get("app_id", ""),
                    "app_short": short_app(r.get("app_id", "")),
                    "heuristic_themes": ";".join(ts),
                    "score": r.get("score", ""),
                    "p_informative": r.get("p_informative", ""),
                    "content": r.get("content", ""),
                }
            )

    # Summary
    print(f"Wrote {len(selected)} rows to {args.output}")
    print("Per-app counts:")
    ac = defaultdict(int)
    for r in selected:
        ac[short_app(r.get("app_id", ""))] += 1
    for k in sorted(ac.keys()):
        print(f"  {k}: {ac[k]}")
    covered = set()
    for r in selected:
        uid = (r.get("uid") or "").strip()
        covered |= uid_to_themes.get(uid, set())
    print("Heuristic theme coverage in sample:", ", ".join(sorted(covered)))


if __name__ == "__main__":
    main()
