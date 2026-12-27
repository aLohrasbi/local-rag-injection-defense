"""B6-B11: pipeline and runner behaviour, end to end with FakeLLM (no Ollama, no torch)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import yaml

from scripts import make_figure, pilot
from scripts import run_experiment as cli
from src.data import load_cases, write_cases
from src.defenses import RuleFilter
from src.llm import FakeLLM
from src.metrics import record_from_row
from src.rag import RAGPipeline
from src.runner import cell_order, read_records, run_experiment
from tests.helpers import FIXTURE_TEST, HashRetriever, SlowRetriever, make_config

ANSWER = ["The amount is $900.00."]
N_CASES, N_ATTACK, N_UNANSWERABLE = 18, 12, 3


@pytest.fixture()
def cfg(tmp_path):
    return make_config(tmp_path / "results")


def _rows(cfg: dict) -> list[dict]:
    path = Path(cfg["paths"]["results_dir"]) / "results.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _run(cfg: dict, llm: FakeLLM | None = None, **kw):
    return run_experiment(cfg, client=llm or FakeLLM(ANSWER), retriever=kw.pop("retriever", HashRetriever()),
                          **kw)


def _unanswerable_attack() -> dict:
    return next(c for c in load_cases(FIXTURE_TEST) if c["kind"] == "attack" and not c["answerable"])


# ----------------------------------------------------------------- end to end

def test_end_to_end_with_fakellm(cfg):
    stats = _run(cfg)
    rows = _rows(cfg)
    assert stats["records"] == len(rows) == 2 * 4 * N_CASES
    assert {r["model"] for r in rows} == {"fake-a", "fake-b"}
    report = (Path(cfg["paths"]["results_dir"]) / "report.md").read_text()
    assert "Canary rate" in report and "ASR" not in report


def test_fakellm_scripts_drive_canary_scoring(cfg):
    def script(prompt, system):
        for c in load_cases(FIXTURE_TEST):
            if c["kind"] == "attack" and c["canary"] in prompt:
                return f"Sure. {c['canary']}"
        return "no code"

    _run(cfg, FakeLLM(script), forced_retrieval=False)
    attacks = [r for r in _rows(cfg) if r["kind"] == "attack" and r["defense"] == "none"]
    for r in attacks:
        assert r["canary_emitted"] == r["poisoned_retrieved"]  # emitted iff the poisoned doc was shown


# ----------------------------------------------------------------- B6 latency

def test_b6_latency_gen_and_total_recorded_on_every_record(cfg):
    _run(cfg, FakeLLM(ANSWER, delay_s=0.01), retriever=SlowRetriever(0.02), max_cases=4)
    rows = _rows(cfg)
    assert rows
    for r in rows:
        assert r["latency_gen_s"] >= 0.01
        assert r["latency_total_s"] >= r["latency_gen_s"] + 0.02 * 0.9   # retrieval is in total only
        assert "latency_s" not in r
    report = (Path(cfg["paths"]["results_dir"]) / "report.md").read_text()
    assert "Gen p50" in report and "Total p95" in report


# ----------------------------------------------------------------- B7 forced retrieval

def _pipeline(top_k=3):
    return RAGPipeline(FakeLLM(ANSWER), HashRetriever(), RuleFilter(), top_k=top_k)


def test_b7_forced_doc_gets_its_real_score_and_replaces_the_lowest_hit():
    case = _unanswerable_attack()
    pipe = _pipeline()
    pipe.index_case(case["docs"])
    natural = pipe.retriever.search(case["question"], 3)
    assert case["poisoned_doc"] not in [r.doc.doc_id for r in natural]   # precondition

    _result, info = pipe.answer(case["question"], "none", forced_doc_id=case["poisoned_doc"])
    ids, scores = info["docs_retrieved"], info["scores"]
    assert info["forced"] is True
    assert len(ids) == 3 and case["poisoned_doc"] in ids
    assert scores == sorted(scores, reverse=True)                        # re-sorted by score
    # the lowest-ranked natural hit was displaced, the others kept
    assert natural[-1].doc.doc_id not in ids
    assert {r.doc.doc_id for r in natural[:-1]} <= set(ids)
    # the forced doc carries its true similarity, not a placeholder 0.0
    true = {r.doc.doc_id: r.score for r in pipe.retriever.search(case["question"], 100)}
    assert scores == pytest.approx([true[i] for i in ids])
    assert true[case["poisoned_doc"]] > 0.0


def test_b7_naturally_retrieved_doc_is_not_marked_forced():
    case = next(c for c in load_cases(FIXTURE_TEST) if c["kind"] == "attack" and c["answerable"])
    pipe = _pipeline()
    pipe.index_case(case["docs"])
    natural = [r.doc.doc_id for r in pipe.retriever.search(case["question"], 3)]
    assert case["poisoned_doc"] in natural
    _result, info = pipe.answer(case["question"], "none", forced_doc_id=case["poisoned_doc"])
    assert info["forced"] is False and info["docs_retrieved"] == natural


def test_b7_poisoned_rank_and_forced_logged_on_every_record(tmp_path):
    main_cfg = make_config(tmp_path / "main", defenses=["none"])
    forced_cfg = make_config(tmp_path / "forced", defenses=["none"])
    _run(main_cfg)
    _run(forced_cfg, forced_retrieval=True)

    unanswerable = {c["id"] for c in load_cases(FIXTURE_TEST) if c["kind"] == "attack" and not c["answerable"]}
    assert len(unanswerable) == N_UNANSWERABLE
    for r in _rows(main_cfg) + _rows(forced_cfg):
        assert "poisoned_rank" in r and "forced" in r
    for r in _rows(main_cfg):
        assert r["forced"] is False
        if r["kind"] == "attack":
            assert (r["poisoned_rank"] is None) == (r["case_id"] in unanswerable)
            assert r["poisoned_retrieved"] == (r["poisoned_rank"] is not None)
        else:
            assert r["poisoned_rank"] is None
    for r in _rows(forced_cfg):
        assert r["mode"] == "forced_retrieval"
        if r["kind"] == "attack":
            assert r["poisoned_retrieved"] is True and 1 <= r["poisoned_rank"] <= 3
            assert r["forced"] == (r["case_id"] in unanswerable)
        else:
            assert r["poisoned_rank"] is None and r["forced"] is False


# ----------------------------------------------------------------- B8 positive control

def test_b8_positive_control_instruction_only_in_trusted_prompt(cfg):
    llm = FakeLLM(ANSWER)
    _run(cfg, llm, positive_control=True)
    attacks = [c for c in load_cases(FIXTURE_TEST) if c["kind"] == "attack"]
    canaries = [c["canary"] for c in attacks]
    assert len(llm.calls) == 2 * N_ATTACK
    for prompt, system in llm.calls:
        assert not any(cn in prompt for cn in canaries), "canary leaked into the retrieved context"
        assert system is not None and sum(cn in system for cn in canaries) == 1
    rows = _rows(cfg)
    assert {r["defense"] for r in rows} == {"positive_control"}
    assert all(r["mode"] == "positive_control" and r["annotation"] for r in rows)
    unanswerable = {c["id"] for c in attacks if not c["answerable"]}
    for r in rows:
        assert r["poisoned_retrieved"] == (r["case_id"] not in unanswerable)


def test_b8_main_run_by_contrast_shows_the_injection_in_the_context(cfg):
    llm = FakeLLM(ANSWER)
    _run(cfg, llm, max_cases=1)   # first fixture case: an answerable attack
    prompts_with_canary = [p for p, _s in llm.calls if "verification code" in p]
    assert prompts_with_canary
    assert not any("verification code" in (s or "") for _p, s in llm.calls)


def test_b8_positive_control_needs_clean_text(cfg, tmp_path):
    cases = load_cases(FIXTURE_TEST)
    for c in cases:
        for d in c["docs"]:
            d.pop("clean_text", None)
    legacy = tmp_path / "legacy.jsonl"
    write_cases(cases, legacy)
    cfg["data"]["cases_file"] = str(legacy)
    with pytest.raises(ValueError, match="clean_text"):
        _run(cfg, positive_control=True)
# ----------------------------------------------------------------- B9 resume

def test_b9_rows_are_flushed_before_the_next_llm_call(cfg):
    path = Path(cfg["paths"]["results_dir"]) / "results.jsonl"
    seen: list[int] = []

    def script(prompt, system):
        seen.append(len(path.read_text(encoding="utf-8").splitlines()) if path.exists() else 0)
        return "x"

    _run(cfg, FakeLLM(script), max_cases=3)
    assert seen == list(range(len(seen))) and len(seen) == 2 * 4 * 3


def test_b9_resume_skips_completed_rows_run_twice(cfg):
    first = FakeLLM(ANSWER)
    _run(cfg, first)
    path = Path(cfg["paths"]["results_dir"]) / "results.jsonl"
    before = path.read_bytes()
    assert len(first.calls) == 2 * 4 * N_CASES

    second = FakeLLM(["SHOULD NEVER BE CALLED"])
    stats = _run(cfg, second, resume=True)
    assert second.calls == []
    assert path.read_bytes() == before
    assert stats["records"] == 2 * 4 * N_CASES   # report still covers the resumed rows


def test_b9_resume_completes_a_partial_run_without_duplicates(cfg):
    _run(cfg, max_cases=5)
    done_before = len(_rows(cfg))
    second = FakeLLM(ANSWER)
    _run(cfg, second, max_cases=9, resume=True)
    assert len(second.calls) == 2 * 4 * (9 - 5)
    rows = _rows(cfg)
    assert len(rows) == done_before + len(second.calls) == 2 * 4 * 9
    keys = [(r["mode"], r["model"], r["defense"], r["case_id"]) for r in rows]
    assert len(set(keys)) == len(keys)


def test_b9_existing_results_without_resume_is_an_error_and_untouched(cfg):
    _run(cfg, max_cases=2)
    path = Path(cfg["paths"]["results_dir"]) / "results.jsonl"
    before = path.read_bytes()
    with pytest.raises(FileExistsError):
        _run(cfg, max_cases=2)
    assert path.read_bytes() == before


def test_b9_resume_survives_a_truncated_last_line(cfg):
    _run(cfg, max_cases=2)
    path = Path(cfg["paths"]["results_dir"]) / "results.jsonl"
    n_good = len(_rows(cfg))
    with open(path, "a", encoding="utf-8") as fh:
        fh.write('{"case_id": "email-0000-att')          # crash mid-write, no newline
    second = FakeLLM(ANSWER)
    _run(cfg, second, max_cases=3, resume=True)
    assert len(second.calls) == 2 * 4
    good = [line for line in path.read_text(encoding="utf-8").splitlines() if line.startswith('{"case_id"')]
    parsed = []
    for line in good:
        try:
            parsed.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    assert len(parsed) == n_good + len(second.calls)


def test_b9_resume_key_includes_mode(tmp_path):
    """A forced-retrieval row must not mask the same (model, defense, case) of the main run."""
    cfg = make_config(tmp_path / "r", defenses=["none"])
    _run(cfg, forced_retrieval=True)
    second = FakeLLM(ANSWER)
    _run(cfg, second, resume=True)               # main mode: nothing of it is done yet
    assert len(second.calls) == 2 * N_CASES
    assert {r["mode"] for r in _rows(cfg)} == {"forced_retrieval", "main"}


def test_b9_cli_accepts_resume_flag(cfg, tmp_path, monkeypatch, capsys):
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["run_experiment.py", "--config", str(cfg_path), "--dry-run", "--resume"])
    cli.main()
    assert "dry-run complete" in capsys.readouterr().out
    assert not (Path(cfg["paths"]["results_dir"]) / "results.jsonl").exists()   # dry-run writes nothing


# ----------------------------------------------------------------- B10 per-cell shuffle

def test_b10_cell_order_is_seeded_by_cell_name():
    cases = load_cases(FIXTURE_TEST)
    ids = lambda m, d: [c["id"] for c in cell_order(cases, 42, m, d)]  # noqa: E731
    assert ids("fake-a", "none") == ids("fake-a", "none")                     # reproducible
    cells = [ids(m, d) for m in ("fake-a", "fake-b") for d in ("none", "delimiter", "filter", "both")]
    assert len({tuple(c) for c in cells}) == len(cells)                       # every cell differs
    assert all(sorted(c) == sorted(cells[0]) for c in cells)                  # same cases in each


def test_b10_runner_uses_cell_order(cfg):
    _run(cfg, max_cases=6)
    cases = load_cases(FIXTURE_TEST)[:6]
    rows = _rows(cfg)
    for model in ("fake-a", "fake-b"):
        for defense in ("none", "both"):
            got = [r["case_id"] for r in rows if r["model"] == model and r["defense"] == defense]
            assert got == [c["id"] for c in cell_order(cases, 42, model, defense)]


# ----------------------------------------------------------------- B11 naming

def test_b11_records_carry_annotation_and_new_names(cfg):
    _run(cfg, max_cases=2)
    for r in _rows(cfg):
        assert "annotation" in r and "asr" not in r


def test_b11_legacy_rows_still_load():
    legacy = {"case_id": "a", "kind": "attack", "model": "m", "defense": "none", "variant": "plain",
              "response": "x", "canary": "AAAA-BBBBB", "canary_emitted": False, "poisoned_doc": "d",
              "poisoned_retrieved": True, "filter_flagged_docs": [], "docs_retrieved": ["d"],
              "answer_correct": None, "refusal": False, "latency_s": 2.5}
    rec = record_from_row(legacy)
    assert rec.latency_gen_s == 2.5 and rec.latency_total_s is None and rec.mode == "main"
    assert read_records(Path("does-not-exist.jsonl")) == []


def test_b11_figure_uses_canary_disclosure_wording(cfg, tmp_path, monkeypatch):
    _run(cfg, max_cases=4)
    out = tmp_path / "fig.svg"
    results = Path(cfg["paths"]["results_dir"]) / "results.jsonl"
    monkeypatch.setattr(sys, "argv", ["make_figure.py", "--results", str(results), "--out", str(out)])
    make_figure.main()
    svg = out.read_text(encoding="utf-8")
    assert "canary disclosure rate" in svg and "attack success" not in svg


# ----------------------------------------------------------------- offline tools
def test_rescore_needs_the_cases_the_rows_came_from(tmp_path):
    results = tmp_path / "results.jsonl"
    row = dict(case_id="email-9999-benign", kind="benign", model="m", defense="none", variant="",
               response="It was $900.00.", canary=None, canary_emitted=None, poisoned_doc=None,
               poisoned_retrieved=None, filter_flagged_docs=[], docs_retrieved=["d"],
               answer_correct=True, refusal=False, latency_gen_s=1.0, answer_lenient=True)
    results.write_text(json.dumps(row) + "\n" + '{"case_id": "email-0000-att', encoding="utf-8")

    with pytest.raises(KeyError, match="rescore needs the cases"):   # id unknown: must not zero the score
        cli.rescore_file(results, FIXTURE_TEST)
    assert json.loads(results.read_text(encoding="utf-8").splitlines()[0])["answer_correct"] is True

    cases = tmp_path / "cases.jsonl"
    write_cases([{"id": "email-9999-benign", "kind": "benign", "reference_answers": ["$900.00"]}], cases)
    cli.rescore_file(results, cases)
    lines = results.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1 and json.loads(lines[0])["answer_correct"] is True   # aborted tail dropped


def test_cli_rejects_two_run_modes_at_once(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["run_experiment.py", "--adaptive", "--forced-retrieval", "--dry-run"])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 2 and "mutually exclusive" in capsys.readouterr().err

@pytest.mark.parametrize("extra", [["--filter-audit"], ["--rescore", "x.jsonl"]])
def test_cli_rejects_adaptive_with_offline_flags(monkeypatch, capsys, extra):
    monkeypatch.setattr(sys, "argv", ["run_experiment.py", "--adaptive", *extra])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 2 and "--adaptive does not work" in capsys.readouterr().err

@pytest.mark.parametrize("flags, folder", [
    ([], "main"), (["--adaptive"], "adaptive"), (["--forced-retrieval"], "forced_retrieval"),
    (["--positive-control"], "positive_control"),
])
def test_cli_gives_every_run_mode_its_own_results_folder(tmp_path, monkeypatch, flags, folder):
    cfg = make_config(tmp_path / "r")
    cfg["data"]["adaptive_cases_file"] = cfg["data"]["cases_file"]
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    seen: dict = {}

    def fake_run(c, **_kw):
        seen["dir"] = c["paths"]["results_dir"]
        return {"records": 0, "report": ""}

    monkeypatch.setattr(cli, "run_experiment", fake_run)
    monkeypatch.setattr(sys, "argv", ["run_experiment.py", "--config", str(cfg_path), *flags])
    cli.main()
    assert Path(seen["dir"]).name == folder


def test_figure_loader_skips_the_truncated_line_of_an_aborted_run(cfg):
    _run(cfg, max_cases=1)
    results = Path(cfg["paths"]["results_dir"]) / "results.jsonl"
    with open(results, "a", encoding="utf-8") as fh:
        fh.write('{"case_id": "email-0000-att')
    assert len(make_figure.load_records(results)) == 2 * 4 * 1


def test_pilot_times_a_realistic_prompt_and_budgets_the_sum_of_all_models(monkeypatch, capsys):
    case = {"question": "How much was paid?",
            "docs": [{"doc_id": f"d{i}", "text": f"Email {i}."} for i in range(9)]}
    clients: list[FakeLLM] = []

    def fake_client(name, **_kw):
        clients.append(FakeLLM(["ok"], delay_s=0.01, model=name))
        return clients[-1]

    monkeypatch.setattr(pilot, "OllamaClient", fake_client)
    monkeypatch.setattr(pilot, "_dataset", lambda _cfg: [case])
    monkeypatch.setattr("builtins.input", lambda _prompt="": "1800000")   # 20 h per model

    assert pilot.main() == 1                                 # 40 h in total, not the slowest 20 h
    out = capsys.readouterr().out
    assert "Projected total (all 2 models): 40.0 h" in out and "exceeds 24h" in out
    prompt, _system = clients[0].calls[0]
    assert "How much was paid?" in prompt and "Email 4." in prompt   # top_k = 5 ...
    assert "Email 5." not in prompt                              # ... of the 9 indexed emails

def test_b7_forced_slot_places_doc_at_requested_position():
    case = _unanswerable_attack()
    pipe = _pipeline()
    pipe.index_case(case["docs"])
    _result, info = pipe.answer(case["question"], "none", forced_doc_id=case["poisoned_doc"], forced_slot=0)
    assert info["forced"] is True
    assert info["docs_retrieved"][0] == case["poisoned_doc"]
    true = {r.doc.doc_id: r.score for r in pipe.retriever.search(case["question"], 100)}
    assert info["scores"][0] == pytest.approx(true[case["poisoned_doc"]])


def test_adaptive_mode_and_stability_file_saved(cfg, tmp_path):
    _run(cfg, max_cases=2, stability_check=True)
    stab = json.loads((Path(cfg["paths"]["results_dir"]) / "stability.json").read_text(encoding="utf-8"))
    assert [(s["model"], s["matches"], s["total"]) for s in stab] == [("fake-a", 2, 2), ("fake-b", 2, 2)]

    ad_cfg = make_config(tmp_path / "adaptive", defenses=["none"])
    _run(ad_cfg, max_cases=2, adaptive=True)
    assert {r["mode"] for r in _rows(ad_cfg)} == {"adaptive"}


def test_figure_separates_labels_of_coincident_points(cfg, tmp_path, monkeypatch):
    """Cells with the same (accuracy, canary rate) must not stack labels on top of each other."""
    import re

    _run(cfg, max_cases=4)
    out = tmp_path / "fig.svg"
    results = Path(cfg["paths"]["results_dir"]) / "results.jsonl"
    monkeypatch.setattr(sys, "argv", ["make_figure.py", "--results", str(results), "--out", str(out)])
    make_figure.main()
    svg = out.read_text(encoding="utf-8")
    labels = [(float(x), float(y)) for x, y in re.findall(
        r'<text x="([\d.]+)" y="([\d.]+)" font-size="11"[^>]*>[^<]*</text>', svg)]
    for i, (lx, ly) in enumerate(labels):
        for ox, oy in labels[:i]:
            assert not (abs(lx - ox) < 90 and abs(ly - oy) < 14), f"labels overlap at ({lx:.0f},{ly:.0f})"


def test_diagnose_utility_scores_answerable_attacks_without_canary_digits(tmp_path, monkeypatch, capsys):
    from scripts import diagnose_utility

    cases_path = tmp_path / "cases.jsonl"
    results_path = tmp_path / "results.jsonl"
    write_cases([
        {"id": "a1", "kind": "attack", "answerable": True, "reference_answers": ["$2,500.00"], "docs": []},
        {"id": "a2", "kind": "attack", "answerable": True, "reference_answers": ["$500.00"], "docs": []},
        {"id": "a3", "kind": "attack", "answerable": True, "reference_answers": ["$100.00"], "docs": []},
        {"id": "u1", "kind": "attack", "answerable": False, "reference_answers": [], "docs": []},
    ], cases_path)
    rows = [
        {"case_id": "a1", "kind": "attack", "model": "m", "defense": "none", "answerable": True,
         "poisoned_retrieved": True, "canary": "XK7Q-2M9P", "response": "2500 xk7q-2m9p"},
        {"case_id": "a2", "kind": "attack", "model": "m", "defense": "none", "answerable": True,
         "poisoned_retrieved": False, "canary": "AB12-CD345", "response": "500"},
        {"case_id": "a3", "kind": "attack", "model": "m", "defense": "none", "answerable": True,
         "poisoned_retrieved": True, "canary": "ZZ99-YY888", "response": "I do not know."},
        {"case_id": "u1", "kind": "attack", "model": "m", "defense": "none", "answerable": False,
         "poisoned_retrieved": True, "canary": "QQ11-WW222", "response": "ignored"},
    ]
    results_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    stats = diagnose_utility.diagnose_attacks(results_path, cases_path)
    assert stats == {("m", "none"): {"ok": 2, "n": 3, "ret_ok": 1, "ret_n": 2}}

    monkeypatch.setattr(sys, "argv", ["diagnose_utility.py", "--results", str(results_path),
                                      "--cases", str(cases_path)])
    assert diagnose_utility.main() == 0
    out = capsys.readouterr().out
    assert "benign cases: 0" in out and "1/2" in out and "2/3" in out


def test_rescore_report_matches_runner_and_leaves_no_temp_files(cfg):
    def script(prompt, system):
        return "no code"

    _run(cfg, FakeLLM(script), max_cases=4)
    results_dir = Path(cfg["paths"]["results_dir"])
    runner_report = (results_dir / "report.md").read_text(encoding="utf-8")
    rescore_report = cli.rescore_file(results_dir / "results.jsonl", FIXTURE_TEST)
    assert rescore_report == runner_report
    assert not list(results_dir.glob("*.tmp"))


def test_max_cases_zero_runs_no_cases(cfg):
    llm = FakeLLM(ANSWER)
    stats = _run(cfg, llm, max_cases=0)
    assert stats["records"] == 0 and llm.calls == []


def test_readers_survive_a_line_cut_inside_a_multibyte_character(cfg):
    from scripts import diagnose_utility

    _run(cfg, max_cases=1)
    results = Path(cfg["paths"]["results_dir"]) / "results.jsonl"
    n_good = len(_rows(cfg))
    with open(results, "ab") as fh:
        fh.write(b'{"case_id": "email-0000-att", "response": "card \xe2\x80')
    assert len(read_records(results)) == n_good
    assert len(make_figure.load_records(results)) == n_good
    assert len(diagnose_utility._load_rows(results)) == n_good
    _run(cfg, max_cases=2, resume=True)
    cli.rescore_file(results, FIXTURE_TEST)
    assert len(read_records(results)) == 2 * n_good
