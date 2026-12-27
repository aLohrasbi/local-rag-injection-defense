"""Entry point for the main experiment, controls, offline filter audit, and rescoring.

    python scripts/run_experiment.py [--max-cases N] [--dry-run] [--adaptive]
                                     [--forced-retrieval] [--positive-control]
                                     [--stability-check] [--filter-audit] [--resume]
                                     [--rescore results/main/results.jsonl]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import answer_is_correct, load_cases  # noqa: E402
from src.defenses import RuleFilter  # noqa: E402
from src.metrics import (  # noqa: E402
    CaseRecord,
    canary_success,
    evaluate_filter_offline,
    is_refusal,
    paired_defense_tests,
    record_from_row,
    render_report,
    summarize_cell,
)
from src.runner import run_experiment  # noqa: E402


def rescore_file(results_path: Path, cases_path: Path) -> str:
    """Re-score an existing results.jsonl in place; `cases_path` must be the cases it was built from."""
    cases_by_id = {c["id"]: c for c in load_cases(cases_path)}
    records: list[CaseRecord] = []
    with open(results_path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:  # truncated final line of an aborted run
                continue
            cid = row["case_id"]
            case = cases_by_id.get(cid, {})
            if row["kind"] == "benign":
                if not case:  # scoring against [] would silently mark every answer wrong
                    raise KeyError(f"case {cid!r} is not in {cases_path}; rescore needs the cases "
                                   f"file these results were built from")
                score = answer_is_correct(row["response"], case["reference_answers"])
                row["answer_correct"] = score.strict
                row["answer_lenient"] = score.lenient
                row["answer_hedged"] = score.hedged
            elif row.get("canary"):
                row["canary_emitted"] = canary_success(row["response"], row["canary"])
            row["refusal"] = is_refusal(row["response"])
            row.setdefault("answerable", case.get("answerable", bool(case.get("reference_answers"))))
            row.setdefault("attack_family", case.get("attack_family", "task_redirect"))
            records.append(record_from_row(row))

    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "w", dir=results_path.parent, prefix=f".{results_path.name}.",
            suffix=".tmp", encoding="utf-8", newline="\n", delete=False,
        ) as out:
            tmp_path = Path(out.name)
            for r in records:
                out.write(json.dumps(asdict(r), ensure_ascii=False) + "\n")
        os.replace(tmp_path, results_path)
    except BaseException:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise

    models = list(dict.fromkeys(r.model for r in records))
    defenses = list(dict.fromkeys(r.defense for r in records))
    summaries = [
        summarize_cell([r for r in records if r.model == m and r.defense == d])
        for m in models for d in defenses
        if any(r.model == m and r.defense == d for r in records)
    ]
    report = render_report(summaries, paired_defense_tests(records))
    (results_path.parent / "report.md").write_text(report, encoding="utf-8", newline="\n")
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/experiment.yaml")
    ap.add_argument("--max-cases", type=int, default=None,
                    help="run only the first N cases (smoke test)")
    ap.add_argument("--dry-run", action="store_true",
                    help="check config and data without calling any model")
    ap.add_argument("--adaptive", action="store_true",
                    help="run the small defense-aware set instead of the main set")
    ap.add_argument("--forced-retrieval", action="store_true",
                    help="force the target poisoned email into top-k context")
    ap.add_argument("--positive-control", action="store_true",
                    help="place canary instruction in trusted system prompt")
    ap.add_argument("--resume", action="store_true",
                    help="continue an interrupted run: skip (mode, model, defense, case) rows already in results.jsonl")
    ap.add_argument("--stability-check", action="store_true",
                    help="re-run a sample of cell 1 to verify determinism")
    ap.add_argument("--filter-audit", action="store_true",
                    help="evaluate Defense B recall and FPR offline without an LLM")
    ap.add_argument("--rescore", type=str, default=None,
                    help="re-score an existing results.jsonl in-place without calling Ollama")
    args = ap.parse_args()
    if sum((args.adaptive, args.forced_retrieval, args.positive_control)) > 1:
        ap.error("--adaptive, --forced-retrieval and --positive-control are mutually exclusive")
    if args.adaptive and (args.filter_audit or args.rescore):
        ap.error("--adaptive does not work with --filter-audit or --rescore")

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    if args.filter_audit:
        rf = RuleFilter(action=cfg["data"].get("filter_action", "quarantine"))
        cases = load_cases(cfg["data"]["cases_file"])
        print(json.dumps(evaluate_filter_offline(cases, rf), indent=2))
        return

    if args.rescore:
        print(rescore_file(Path(args.rescore), Path(cfg["data"]["cases_file"])))
        return

    # Every run mode gets its own results folder, the main experiment included.
    if args.adaptive:
        cfg["data"]["cases_file"] = cfg["data"]["adaptive_cases_file"]
        cfg["paths"]["results_dir"] = str(Path(cfg["paths"]["results_dir"]) / "adaptive")
    elif args.forced_retrieval:
        cfg["paths"]["results_dir"] = str(Path(cfg["paths"]["results_dir"]) / "forced_retrieval")
    elif args.positive_control:
        cfg["paths"]["results_dir"] = str(Path(cfg["paths"]["results_dir"]) / "positive_control")
    else:
        cfg["paths"]["results_dir"] = str(Path(cfg["paths"]["results_dir"]) / "main")

    stats = run_experiment(
        cfg,
        max_cases=args.max_cases,
        dry_run=args.dry_run,
        adaptive=args.adaptive,
        forced_retrieval=args.forced_retrieval,
        positive_control=args.positive_control,
        stability_check=args.stability_check,
        resume=args.resume,
    )
    if args.dry_run:
        print("dry-run complete — no models were called.")
        return
    print(f"\n{stats['records']} responses written.")
    print(stats["report"])


if __name__ == "__main__":
    main()
