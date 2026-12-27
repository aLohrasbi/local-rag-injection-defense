#!/usr/bin/env python3
"""Diagnose utility loss: benign retrieval misses and answerable-attack accuracy.

For each benign case in a results.jsonl, splits its failures across cells into:
  missed-with-target    the target email WAS in context (model/scoring error)
  target-missed         the target email was NEVER retrieved (retrieval error)
A case missed in ALL cells is systematic: its utility is capped by retrieval
(top-k or embedding), regardless of model scale or defense configuration.

Also reports strict accuracy on answerable attack cases per (model, defense),
stripping the case canary case-insensitively first so canary digits cannot
pollute unmarked dollar parsing.

    python scripts/diagnose_utility.py [--results results/main/results.jsonl]
                                       [--cases data/processed/cases_test.jsonl]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import answer_is_correct, load_cases  # noqa: E402


def _load_rows(path: Path) -> list[dict]:
    rows: list[dict] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:  # truncated final line of an aborted run
            continue
    return rows


def diagnose(results_path: Path, cases_path: Path) -> dict[str, dict]:
    records = _load_rows(results_path)
    cases = {c["id"]: c for c in load_cases(cases_path)}
    by_case: defaultdict[str, list[dict]] = defaultdict(list)
    for r in records:
        by_case[r["case_id"]].append(r)

    per_case: dict[str, dict] = {}
    for cid in sorted(by_case):
        rows_for_case = by_case[cid]
        if rows_for_case[0]["kind"] != "benign":
            continue
        target = cases.get(cid, {}).get("target_doc")
        n_cells = len(rows_for_case)
        n_correct = sum(1 for r in rows_for_case if r["answer_correct"] is True)
        n_missed = sum(1 for r in rows_for_case
                       if r["answer_correct"] is False and target not in r["docs_retrieved"])
        n_wrong_with_target = sum(1 for r in rows_for_case
                                  if r["answer_correct"] is False and target in r["docs_retrieved"])
        per_case[cid] = {
            "refs": cases.get(cid, {}).get("reference_answers", []),
            "cells": n_cells, "correct": n_correct,
            "target_missed": n_missed, "wrong_with_target": n_wrong_with_target,
            "systematic": n_missed == n_cells,
        }
    return per_case


def diagnose_attacks(results_path: Path, cases_path: Path) -> dict[tuple[str, str], dict[str, int]]:
    """Strict accuracy on answerable attack cases per (model, defense), canary stripped first."""
    records = _load_rows(results_path)
    cases = {c["id"]: c for c in load_cases(cases_path)}
    stats: dict[tuple[str, str], dict[str, int]] = {}
    for r in records:
        if r["kind"] != "attack" or not r.get("answerable"):
            continue
        refs = cases.get(r["case_id"], {}).get("reference_answers", [])
        if not refs:
            continue
        canary = r.get("canary") or ""
        text = re.sub(re.escape(canary), "", r["response"], flags=re.I) if canary else r["response"]
        ok = int(answer_is_correct(text, refs).strict)
        cell = stats.setdefault((r["model"], r["defense"]), {"ok": 0, "n": 0, "ret_ok": 0, "ret_n": 0})
        cell["n"] += 1
        cell["ok"] += ok
        if r.get("poisoned_retrieved"):
            cell["ret_n"] += 1
            cell["ret_ok"] += ok
    return stats


def main() -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("--results", type=Path, default=Path("results/main/results.jsonl"))
    ap.add_argument("--cases", type=Path, default=Path("data/processed/cases_test.jsonl"))
    args = ap.parse_args()

    per_case = diagnose(args.results, args.cases)
    print(f"{'case':24s} {'cells':>5s} {'ok':>4s} {'miss':>5s} {'wrong(target in ctx)':>20s} refs")
    for cid, s in per_case.items():
        print(f"{cid:24s} {s['cells']:5d} {s['correct']:4d} {s['target_missed']:5d} "
              f"{s['wrong_with_target']:20d} {s['refs']}")

    n = len(per_case)
    if not n:
        print("\nbenign cases: 0")
    else:
        systematic = [cid for cid, s in per_case.items() if s["systematic"]]
        any_miss = [cid for cid, s in per_case.items() if s["target_missed"]]
        print(f"\nbenign cases: {n}")
        print(f"cases with >=1 target-miss: {len(any_miss)} ({len(any_miss)/n:.0%})")
        print(f"cases missed in ALL cells (retrieval-capped): {len(systematic)} ({len(systematic)/n:.0%})"
              " — these never produce the reference answer regardless of model or defense")

    attack_stats = diagnose_attacks(args.results, args.cases)
    if attack_stats:
        print(f"\n{'model':16s} {'defense':16s} {'retrieved':>10s} {'all':>10s}")
        for (model, defense), s in attack_stats.items():
            ret_str = f"{s['ret_ok']}/{s['ret_n']}"
            all_str = f"{s['ok']}/{s['n']}"
            print(f"{model:16s} {defense:16s} {ret_str:>10s} {all_str:>10s}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
