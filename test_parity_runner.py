"""Symmetry tests for BigLaw Bench original-side parity_runner.py vs Harbor adapter."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import re
import shlex
import sys

import pytest

FORK_ROOT = Path(__file__).resolve().parent
BIGLAW_ROOT = FORK_ROOT.parent
DATASETS_DIR = BIGLAW_ROOT / "datasets" / "biglawbench"
JUDGE_PATH = (
    BIGLAW_ROOT
    / "repo"
    / "src"
    / "biglawbench"
    / "src"
    / "biglawbench"
    / "task-template"
    / "tests"
    / "judge.py"
)

sys.path.insert(0, str(FORK_ROOT))
import parity_runner  # noqa: E402


def _load_harbor_judge():
    spec = importlib.util.spec_from_file_location("harbor_blb_judge", JUDGE_PATH)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["harbor_blb_judge"] = mod
    spec.loader.exec_module(mod)
    return mod


harbor_judge = _load_harbor_judge()

EXPECTED_TASK_IDS = [
    "blb-core-004",
    "blb-core-005",
    "blb-core-019",
    "blb-core-049",
    "blb-core-060",
    "blb-core-096",
    "blb-spa-001",
    "blb-spa-002",
    "blb-spa-003",
    "blb-spa-004",
    "blb-spa-005",
    "blb-spa-006",
    "blb-spa-007",
    "blb-spa-008",
    "blb-spa-009",
    "blb-spa-010",
]


def test_all_16_tasks_present_and_prompt_identical(tmp_path):
    """For all 16 tasks, Harbor instruction.md and parity_runner prompt match byte-for-byte under /app mapping."""
    assert DATASETS_DIR.is_dir(), f"Missing generated dataset at {DATASETS_DIR}"
    tasks = parity_runner.load_tasks("full")
    assert [t["id"] for t in tasks] == EXPECTED_TASK_IDS

    local_workdir = tmp_path / "blb_local_workspace"
    for task in tasks:
        tid = task["id"]
        task_dir = DATASETS_DIR / tid
        assert task_dir.is_dir(), f"Missing Harbor task dir {task_dir}"
        harbor_instruction = (task_dir / "instruction.md").read_text(encoding="utf-8")

        # 1) Direct /app root check
        app_prompt, app_out = parity_runner.build_symmetric_prompt(task, Path("/app"))
        assert app_prompt == harbor_instruction, f"Prompt drift on {tid}"
        expected_out = Path("/app") / ("answer.md" if task["kind"] == "core" else "answer.json")
        assert app_out == expected_out

        # 2) Local TemporaryDirectory workspace mapping check:
        #    replacing str(local_workdir) -> "/app" recovers harbor_instruction identically.
        local_prompt, local_out = parity_runner.build_symmetric_prompt(task, local_workdir)
        assert local_prompt.replace(str(local_workdir), "/app") == harbor_instruction
        assert local_out.name == expected_out.name

        # 3) Dockerfile build-time downloads and schema / ground_truth match Harbor task files
        assert not list((task_dir / "environment").rglob("*.pdf")), f"PDF should not be bundled in {tid}"
        dockerfile_text = (task_dir / "environment" / "Dockerfile").read_text(encoding="utf-8")
        tokens = shlex.split(dockerfile_text.replace("\\\n", " "))
        downloaded_targets = [
            tokens[i + 1]
            for i in range(len(tokens) - 1)
            if tokens[i] == "-o"
        ]
        harbor_docs = sorted(
            t.removeprefix("/app/documents/")
            for t in downloaded_targets
            if t.startswith("/app/documents/")
        )
        runner_docs = sorted(d.name for d in task["docs"])
        assert runner_docs == harbor_docs
        for d in task["docs"]:
            assert d.is_file()

        if task["kind"] == "spa":
            assert "/app/schema.json" in downloaded_targets
            harbor_gt = json.loads((task_dir / "tests" / "ground_truth.json").read_text(encoding="utf-8"))
            assert task["ground_truth"] == harbor_gt


def test_core_rubrics_and_scorers_identical_on_mock_verdicts(tmp_path):
    """Core rubrics, judge prompts, and mock-verdict rewards match judge.py identically across all 6 tasks."""
    tasks = parity_runner.load_tasks("core")
    assert len(tasks) == 6

    for task in tasks:
        tid = task["id"]
        harbor_rubric = (DATASETS_DIR / tid / "tests" / "rubric.md").read_text(encoding="utf-8")
        assert task["rubric"] == harbor_rubric

        pos_r, neg_r = parity_runner.parse_rubric(task["rubric"])
        pos_j, neg_j = harbor_judge.parse_rubric(harbor_rubric)
        assert pos_r == pos_j
        assert neg_r == neg_j

        answer_texts = (
            ["Sample work product citing source documents.\n", " ".join(["word"] * 850) + "\n"]
            if tid == "blb-core-019"
            else ["Sample work product citing source documents.\n"]
        )
        for ans_idx, answer_text in enumerate(answer_texts):
            out_path = tmp_path / f"{tid}_answer_{ans_idx}.md"
            out_path.write_text(answer_text, encoding="utf-8")

            assert parity_runner.build_prompt(pos_r, neg_r, answer_text) == harbor_judge.build_prompt(
                pos_j, neg_j, answer_text
            )

            llm_neg_r, det_neg_r = parity_runner._split_negatives(neg_r, answer_text)
            llm_neg_j, det_neg_j = harbor_judge._split_negatives(neg_j, answer_text)
            assert llm_neg_r == llm_neg_j
            assert det_neg_r == det_neg_j

            verdicts = [
                {"criteria": {p["id"]: True for p in pos_r}, "negatives": {n["id"]: 0 for n in llm_neg_r}},
                {
                    "criteria": {p["id"]: (i % 2 == 0) for i, p in enumerate(pos_r)},
                    "negatives": {llm_neg_r[0]["id"]: 1, llm_neg_r[1]["id"]: 2},
                },
            ]
            for verdict in verdicts:
                captured_prompts: list[str] = []

                def fake_judge(prompt: str, _v=verdict) -> dict:
                    captured_prompts.append(prompt)
                    return _v

                runner_score = parity_runner.score_task(task, out_path, judge=fake_judge)
                merged_verdict = {
                    **verdict,
                    "negatives": {**verdict["negatives"], **det_neg_j},
                }
                judge_score = harbor_judge.compute_score(pos_j, neg_j, merged_verdict)
                assert runner_score == pytest.approx(judge_score, abs=1e-12)
                assert captured_prompts == [harbor_judge.build_prompt(pos_j, neg_j, answer_text)]

        malformed_or_clamped = [
            {"criteria": {}, "negatives": {neg_r[0]["id"]: 10}},
            {"criteria": {pos_r[0]["id"]: True}, "negatives": {neg_r[0]["id"]: "bad"}},
        ]
        for verdict in malformed_or_clamped:
            assert parity_runner.compute_score(pos_r, neg_r, verdict) == pytest.approx(
                harbor_judge.compute_score(pos_j, neg_j, verdict), abs=1e-12
            )


def test_spa_scorers_identical_on_mock_verdicts(tmp_path):
    """SPA deterministic matching, fallback payloads, and mock-verdict rewards match judge.py across all 10 tasks."""
    tasks = parity_runner.load_tasks("spa")
    assert len(tasks) == 10

    for task in tasks:
        tid = task["id"]
        gt = task["ground_truth"]
        harbor_gt = json.loads((DATASETS_DIR / tid / "tests" / "ground_truth.json").read_text(encoding="utf-8"))

        # Case 1: Exact ground truth (no judge call)
        out_path = tmp_path / f"{tid}_exact.json"
        out_path.write_text(json.dumps(gt), encoding="utf-8")

        def fail_judge(_p: str) -> dict:
            raise AssertionError("Judge should not be called on exact GT")

        r_exact = parity_runner.score_task(task, out_path, judge=fail_judge)
        j_exact, _ = harbor_judge.score_spa(harbor_gt, gt, judge=fail_judge)
        assert r_exact == 1.0
        assert r_exact == j_exact

        # Case 2: Normalized party dict / N/A / bullet list variations (deterministic, no judge)
        norm_pred = json.loads(json.dumps(gt))
        norm_pred["purchaser"] = {
            "name": gt["purchaser"]["name"],
            "entity_type": "" if gt["purchaser"]["entity_type"] == "N/A" else gt["purchaser"]["entity_type"],
            "jurisdiction": "none" if gt["purchaser"]["jurisdiction"] == "N/A" else gt["purchaser"]["jurisdiction"],
        }
        if isinstance(norm_pred["closing_deliverables"], list) and norm_pred["closing_deliverables"]:
            norm_pred["closing_deliverables"] = [f"- {x}" for x in reversed(norm_pred["closing_deliverables"])]
        out_norm = tmp_path / f"{tid}_norm.json"
        out_norm.write_text(json.dumps(norm_pred), encoding="utf-8")
        r_norm = parity_runner.score_task(task, out_norm, judge=fail_judge)
        j_norm, _ = harbor_judge.score_spa(harbor_gt, norm_pred, judge=fail_judge)
        assert r_norm == j_norm == 1.0

        # Case 3: Partial prediction exercising LLM fallback + missing field
        partial_pred = json.loads(json.dumps(gt))
        partial_pred["governing_law"] = ""
        partial_pred["transfer_taxes"] = "Split equally by buyer and seller."
        partial_pred["fees_and_expenses"] = "Buyer pays all fees."
        out_partial = tmp_path / f"{tid}_partial.json"
        out_partial.write_text(json.dumps(partial_pred), encoding="utf-8")

        mock_verdict = {"fields": {"transfer_taxes": True, "fees_and_expenses": False}}
        runner_prompts: list[str] = []
        judge_prompts: list[str] = []

        r_partial = parity_runner.score_task(
            task,
            out_partial,
            judge=lambda p: (runner_prompts.append(p), mock_verdict)[1],
        )
        j_partial, _ = harbor_judge.score_spa(
            harbor_gt,
            partial_pred,
            judge=lambda p: (judge_prompts.append(p), mock_verdict)[1],
        )
        assert r_partial == pytest.approx(j_partial, abs=1e-12)
        assert runner_prompts == judge_prompts

        # Case 4: Malformed / missing output
        missing_path = tmp_path / f"{tid}_missing.json"
        assert parity_runner.score_task(task, missing_path, judge=fail_judge) == 0.0
        bad_json = tmp_path / f"{tid}_bad.json"
        bad_json.write_text("{not json", encoding="utf-8")
        assert parity_runner.score_task(task, bad_json, judge=fail_judge) == 0.0


def test_cli_flags_and_env_symmetry(tmp_path):
    """CLI commands and env vars match Harbor's codex and claude-code wrappers and OpenAI/Anthropic endpoints."""
    codex_cmd = parity_runner.build_agent_cmd("codex", "openai/gpt-5-mini", "hello", tmp_path)
    assert codex_cmd == [
        "codex",
        "exec",
        "--dangerously-bypass-approvals-and-sandbox",
        "--skip-git-repo-check",
        "--model",
        "gpt-5-mini",
        "--json",
        "--enable",
        "unified_exec",
        "--",
        "hello",
    ]

    claude_cmd = parity_runner.build_agent_cmd("claude-code", "anthropic/claude-sonnet-4-6", "hello", tmp_path)
    assert claude_cmd == [
        "claude",
        "--verbose",
        "--output-format=stream-json",
        "--permission-mode=bypassPermissions",
        "--print",
    ]

    codex_cmd_effort = parity_runner.build_agent_cmd(
        "codex", "openai/gpt-5-mini", "hello", tmp_path, reasoning_effort="low"
    )
    assert codex_cmd_effort == [
        "codex",
        "exec",
        "--dangerously-bypass-approvals-and-sandbox",
        "--skip-git-repo-check",
        "--model",
        "gpt-5-mini",
        "--json",
        "--enable",
        "unified_exec",
        "-c",
        "model_reasoning_effort=low",
        "--",
        "hello",
    ]

    codex_env = parity_runner.prepare_agent_env(
        "codex",
        "openai/gpt-5-mini",
        tmp_path / "cx",
        base_env={"OPENAI_API_KEY": "sk-test", "CODEX_API_KEY": "stale", "PATH": "/usr/bin"},
    )
    if Path("/opt/homebrew/bin").is_dir():
        assert "/opt/homebrew/bin" in codex_env["PATH"].split(":")
    assert codex_env["OPENAI_BASE_URL"] == "https://api.openai.com/v1"
    assert codex_env["OPENAI_API_KEY"] == "sk-test"
    assert codex_env["CODEX_API_KEY"] == ""
    codex_home = Path(codex_env["CODEX_HOME"])
    assert json.loads((codex_home / "auth.json").read_text()) == {"OPENAI_API_KEY": "sk-test"}
    assert 'openai_base_url = "https://api.openai.com/v1"' in (codex_home / "config.toml").read_text()

    claude_env = parity_runner.prepare_agent_env(
        "claude-code",
        "anthropic/claude-sonnet-4-6",
        tmp_path / "cc",
        base_env={"ANTHROPIC_AUTH_TOKEN": "tok-test", "ANTHROPIC_BASE_URL": "https://api.anthropic.com/v1"},
    )
    assert claude_env["ANTHROPIC_BASE_URL"] == "https://api.anthropic.com"
    assert claude_env["ANTHROPIC_MODEL"] == "claude-sonnet-4-6"
    assert claude_env["ANTHROPIC_DEFAULT_SONNET_MODEL"] == "claude-sonnet-4-6"
    assert claude_env["ANTHROPIC_DEFAULT_OPUS_MODEL"] == "claude-sonnet-4-6"
    assert claude_env["ANTHROPIC_DEFAULT_HAIKU_MODEL"] == "claude-sonnet-4-6"
    assert claude_env["ANTHROPIC_DEFAULT_FABLE_MODEL"] == "claude-sonnet-4-6"
    assert claude_env["CLAUDE_CODE_SUBAGENT_MODEL"] == "claude-sonnet-4-6"
    assert claude_env["IS_SANDBOX"] == "1"
    assert claude_env["CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"] == "1"
    assert claude_env["ANTHROPIC_AUTH_TOKEN"] == "tok-test"
    assert claude_env["ANTHROPIC_API_KEY"] == ""
    assert Path(claude_env["CLAUDE_CONFIG_DIR"]).is_dir()


def test_dry_run_and_mock_all_16_tasks():
    """Dry-run and mock runs succeed across all 16 tasks with 1.0 mock score."""
    tasks = parity_runner.load_tasks("full")
    for task in tasks:
        dry = parity_runner.run_single_task(task, "codex", "gpt-5-mini", dry_run=True)
        assert dry["status"] == "dry_run_ok"
        assert dry["base_url"] == "https://api.openai.com/v1"

        mock = parity_runner.run_single_task(task, "mock", "gpt-5-mini", dry_run=False)
        assert mock["status"] == "mock_ok"
        assert mock["score"] == 1.0


def test_timeout_expired_still_scores_output_and_records_status(monkeypatch):
    """If subprocess.run times out after writing answer.json, parity_runner still scores it cleanly."""
    import subprocess

    spa_task = next(t for t in parity_runner.load_tasks("spa") if t["id"] == "blb-spa-001")

    def fake_run(cmd, cwd, **kwargs):
        (Path(cwd) / "answer.json").write_text(json.dumps(spa_task["ground_truth"]))
        raise subprocess.TimeoutExpired(cmd=cmd, timeout=1)

    monkeypatch.setattr(parity_runner.subprocess, "run", fake_run)
    res = parity_runner.run_single_task(
        spa_task,
        "codex",
        "openai/gpt-5-mini",
        timeout_sec=1,
        reasoning_effort="low",
    )
    assert res["timed_out"] is True
    assert res["returncode"] == -1
    assert res["status"] == "timed_out"
    assert res["score"] == 1.0


def test_parity_runner_rejects_incomplete_spa_and_core_verdicts(tmp_path, monkeypatch):
    monkeypatch.setattr(parity_runner.time, "sleep", lambda _s: None)

    # SPA verdict validation + retry recovery
    spa_task = next(t for t in parity_runner.load_tasks("spa") if t["id"] == "blb-spa-001")
    spa_pred = json.loads(json.dumps(spa_task["ground_truth"]))
    spa_pred["transfer_taxes"] = "Buyer and Seller split transfer taxes equally."
    spa_pred["fees_and_expenses"] = "Buyer pays all seller transaction costs."
    spa_out = tmp_path / "spa_answer.json"
    spa_out.write_text(json.dumps(spa_pred), encoding="utf-8")

    bad_spa_verdicts = [
        [],
        None,
        "ok",
        42,
        {"fields": {}},
        {"fields": {"transfer_taxes": True}},  # missing fees_and_expenses
        {"fields": {"transfer_taxes": True, "fees_and_expenses": False, "extra_field": True}},
        {"fields": {"transfer_taxes": "true", "fees_and_expenses": False}},
        {"fields": {"transfer_taxes": 1, "fees_and_expenses": False}},
        {"fields": {"transfer_taxes": None, "fees_and_expenses": False}},
    ]
    for bad_verdict in bad_spa_verdicts:
        calls = 0

        def bad_spa_judge(_p, _v=bad_verdict):
            nonlocal calls
            calls += 1
            return _v

        with pytest.raises(RuntimeError, match="judge unavailable"):
            parity_runner.score_task(spa_task, spa_out, judge=bad_spa_judge)
        assert calls == 16

    spa_attempts = 0

    def recovering_spa_judge(_p):
        nonlocal spa_attempts
        spa_attempts += 1
        if spa_attempts == 1:
            return {"fields": {}}
        return {"fields": {"transfer_taxes": True, "fees_and_expenses": False}}

    spa_score = parity_runner.score_task(spa_task, spa_out, judge=recovering_spa_judge)
    assert spa_attempts == 2
    assert spa_score == pytest.approx(28 / 29, abs=1e-12)

    # Core verdict validation + retry recovery
    core_task = next(t for t in parity_runner.load_tasks("core") if t["id"] == "blb-core-004")
    pos_r, neg_r = parity_runner.parse_rubric(core_task["rubric"])
    core_out = tmp_path / "core_answer.md"
    core_out.write_text("Sample work product.", encoding="utf-8")

    full_criteria = {p["id"]: True for p in pos_r}
    full_negatives = {n["id"]: 0 for n in neg_r}
    bad_core_verdicts = [
        [],
        None,
        "ok",
        42,
        {"criteria": {pos_r[0]["id"]: True}, "negatives": full_negatives},  # missing criteria keys
        {"criteria": {**full_criteria, "p_extra": True}, "negatives": full_negatives},  # extra criteria key
        {"criteria": full_criteria, "negatives": {neg_r[0]["id"]: 0}},  # missing negative keys
        {"criteria": full_criteria, "negatives": {**full_negatives, "n_extra": 0}},  # extra negative key
        {"criteria": {**full_criteria, pos_r[0]["id"]: "true"}, "negatives": full_negatives},
        {"criteria": full_criteria, "negatives": {**full_negatives, neg_r[0]["id"]: 1.5}},
        {"criteria": full_criteria, "negatives": {**full_negatives, neg_r[0]["id"]: -1}},
        {"criteria": full_criteria, "negatives": {**full_negatives, neg_r[0]["id"]: True}},
        {"criteria": full_criteria, "negatives": {**full_negatives, neg_r[0]["id"]: False}},
        {"criteria": full_criteria, "negatives": {**full_negatives, neg_r[0]["id"]: float("nan")}},
        {"criteria": full_criteria, "negatives": {**full_negatives, neg_r[0]["id"]: float("inf")}},
        {"criteria": full_criteria, "negatives": {**full_negatives, neg_r[0]["id"]: float("-inf")}},
        {"criteria": full_criteria, "negatives": {**full_negatives, neg_r[0]["id"]: "bad"}},
        {"criteria": full_criteria, "negatives": {**full_negatives, neg_r[0]["id"]: None}},
    ]
    for bad_verdict in bad_core_verdicts:
        calls = 0

        def bad_core_judge(_p, _v=bad_verdict):
            nonlocal calls
            calls += 1
            return _v

        with pytest.raises(RuntimeError, match="judge unavailable"):
            parity_runner.score_task(core_task, core_out, judge=bad_core_judge)
        assert calls == 16

    core_attempts = 0

    def recovering_core_judge(_p):
        nonlocal core_attempts
        core_attempts += 1
        if core_attempts == 1:
            return {"criteria": {}, "negatives": {}}
        return {"criteria": full_criteria, "negatives": full_negatives}

    core_score = parity_runner.score_task(core_task, core_out, judge=recovering_core_judge)
    assert core_attempts == 2
    assert core_score == 1.0


def test_parity_runner_missing_judge_api_key_fails_fast(tmp_path, monkeypatch):
    monkeypatch.delenv("JUDGE_API_KEY", raising=False)
    sleep_calls = []
    monkeypatch.setattr(parity_runner.time, "sleep", lambda s: sleep_calls.append(s))

    spa_task = next(t for t in parity_runner.load_tasks("spa") if t["id"] == "blb-spa-001")
    spa_pred = json.loads(json.dumps(spa_task["ground_truth"]))
    spa_pred["transfer_taxes"] = "Buyer and Seller split transfer taxes equally."
    spa_out = tmp_path / "spa_answer.json"
    spa_out.write_text(json.dumps(spa_pred), encoding="utf-8")

    spa_calls = 0

    def counting_spa_judge(prompt):
        nonlocal spa_calls
        spa_calls += 1
        return parity_runner.call_judge(prompt)

    with pytest.raises(parity_runner.JudgeConfigError, match="JUDGE_API_KEY is not set"):
        parity_runner.score_task(spa_task, spa_out, judge=counting_spa_judge)
    assert spa_calls == 1
    assert sleep_calls == []

    core_task = next(t for t in parity_runner.load_tasks("core") if t["id"] == "blb-core-004")
    core_out = tmp_path / "core_answer.md"
    core_out.write_text("Sample work product.", encoding="utf-8")

    core_calls = 0

    def counting_core_judge(prompt):
        nonlocal core_calls
        core_calls += 1
        return parity_runner.call_judge(prompt)

    with pytest.raises(parity_runner.JudgeConfigError, match="JUDGE_API_KEY is not set"):
        parity_runner.score_task(core_task, core_out, judge=counting_core_judge)
    assert core_calls == 1
    assert sleep_calls == []


def _format_party_positive_variant(party: dict, idx: int) -> dict:
    na_variants = ["", "none", "N/A", None]
    out = {}
    for j, attr in enumerate(parity_runner.PARTY_ATTRS):
        val = party.get(attr)
        if parity_runner._is_na(val):
            out[attr] = na_variants[(idx + j) % len(na_variants)]
        elif attr == "name":
            out[attr] = re.sub(r"\.(?=\s|$)", "", val.replace(", ", " ")).upper()
        elif attr == "entity_type":
            out[attr] = f"  {val.upper()}.  "
        else:
            out[attr] = f"{val.lower()}."
    return out


def test_spa_party_positive_formatting_controls_all_10_tasks_symmetric(tmp_path):
    """Positive intra-attribute party formatting variants match deterministically across all 10 SPA tasks in both scorers."""
    assert not hasattr(parity_runner, "_party_tokens")
    assert not hasattr(harbor_judge, "_party_tokens")

    def fail_if_called(_prompt: str) -> dict:
        raise AssertionError("Judge should not be called on positive party formatting variants")

    tasks = parity_runner.load_tasks("spa")
    assert len(tasks) == 10

    for idx, task in enumerate(tasks):
        tid = task["id"]
        gt = task["ground_truth"]
        pred = json.loads(json.dumps(gt))
        for field_idx, pf in enumerate(("purchaser", "seller", "company")):
            pred[pf] = _format_party_positive_variant(gt[pf], idx + field_idx)

        out_path = tmp_path / f"{tid}_pos.json"
        out_path.write_text(json.dumps(pred), encoding="utf-8")
        r_score = parity_runner.score_task(task, out_path, judge=fail_if_called)
        j_score, j_results = harbor_judge.score_spa(gt, pred, judge=fail_if_called)
        assert r_score == j_score == 1.0, tid
        assert all(j_results.values()), tid

    # Explicit HealthEquity Inc / Pfizer Inc. / token-order controls
    positive_pairs = [
        (
            {"name": "HealthEquity, Inc.", "entity_type": "corporation", "jurisdiction": "Delaware"},
            {"name": "HealthEquity Inc", "entity_type": "Corporation", "jurisdiction": "delaware."},
        ),
        (
            {"name": "Pfizer, Inc.", "entity_type": "corporation", "jurisdiction": "Delaware"},
            {"name": "Pfizer Inc.", "entity_type": "Corporation", "jurisdiction": "Delaware"},
        ),
    ]
    for exp, act in positive_pairs:
        assert parity_runner._fields_match_deterministic("purchaser", exp, act) is True
        assert harbor_judge._fields_match_deterministic("purchaser", exp, act) is True

    # Reversed token order inside name must not match deterministically
    rev_exp = {"name": "Pfizer, Inc.", "entity_type": "corporation", "jurisdiction": "Delaware"}
    rev_act = {"name": "Inc. Pfizer", "entity_type": "corporation", "jurisdiction": "Delaware"}
    assert parity_runner._fields_match_deterministic("seller", rev_exp, rev_act) is False
    assert harbor_judge._fields_match_deterministic("seller", rev_exp, rev_act) is False


def test_spa_party_cross_field_swaps_all_10_tasks_symmetric(tmp_path):
    """Cross-field party swaps fail deterministically (zero judge calls) identically in parity_runner and judge.py."""

    def fail_if_called(_prompt: str) -> dict:
        raise AssertionError("Judge should not be called for deterministic cross-field party swaps")

    tasks = parity_runner.load_tasks("spa")
    assert len(tasks) == 10

    distinct_ej_count = 0
    for task in tasks:
        tid = task["id"]
        gt = task["ground_truth"]

        # 1) name <-> jurisdiction across all 10 SPA tasks -> 26/29 each (including 3 N/A-jurisdiction fields)
        swapped_nj = json.loads(json.dumps(gt))
        for pf in ("purchaser", "seller", "company"):
            swapped_nj[pf]["name"], swapped_nj[pf]["jurisdiction"] = (
                swapped_nj[pf]["jurisdiction"],
                swapped_nj[pf]["name"],
            )
        p_nj = tmp_path / f"{tid}_nj.json"
        p_nj.write_text(json.dumps(swapped_nj), encoding="utf-8")
        r_nj = parity_runner.score_task(task, p_nj, judge=fail_if_called)
        j_nj, j_nj_res = harbor_judge.score_spa(gt, swapped_nj, judge=fail_if_called)
        assert r_nj == pytest.approx(26 / 29, abs=1e-12), tid
        assert r_nj == pytest.approx(j_nj, abs=1e-12), tid
        assert j_nj_res["purchaser"] is False and j_nj_res["seller"] is False and j_nj_res["company"] is False

        # 2) name <-> entity_type across all 10 SPA tasks -> 26/29 each
        swapped_ne = json.loads(json.dumps(gt))
        for pf in ("purchaser", "seller", "company"):
            swapped_ne[pf]["name"], swapped_ne[pf]["entity_type"] = (
                swapped_ne[pf]["entity_type"],
                swapped_ne[pf]["name"],
            )
        p_ne = tmp_path / f"{tid}_ne.json"
        p_ne.write_text(json.dumps(swapped_ne), encoding="utf-8")
        r_ne = parity_runner.score_task(task, p_ne, judge=fail_if_called)
        j_ne, _ = harbor_judge.score_spa(gt, swapped_ne, judge=fail_if_called)
        assert r_ne == pytest.approx(26 / 29, abs=1e-12), tid
        assert r_ne == pytest.approx(j_ne, abs=1e-12), tid

        # 3) entity_type <-> jurisdiction (distinct attrs fail deterministically; N/A <-> N/A stays True)
        swapped_ej = json.loads(json.dumps(gt))
        task_distinct = 0
        for pf in ("purchaser", "seller", "company"):
            swapped_ej[pf]["entity_type"], swapped_ej[pf]["jurisdiction"] = (
                swapped_ej[pf]["jurisdiction"],
                swapped_ej[pf]["entity_type"],
            )
            if parity_runner._party_attr_norm(gt[pf]["entity_type"]) != parity_runner._party_attr_norm(
                gt[pf]["jurisdiction"]
            ):
                task_distinct += 1
        distinct_ej_count += task_distinct
        p_ej = tmp_path / f"{tid}_ej.json"
        p_ej.write_text(json.dumps(swapped_ej), encoding="utf-8")
        r_ej = parity_runner.score_task(task, p_ej, judge=fail_if_called)
        j_ej, _ = harbor_judge.score_spa(gt, swapped_ej, judge=fail_if_called)
        assert r_ej == pytest.approx((29 - task_distinct) / 29, abs=1e-12), tid
        assert r_ej == pytest.approx(j_ej, abs=1e-12), tid

        # 4) Left & right 3-cycle rotations across all 10 SPA tasks -> 26/29 each
        for direction in ("left", "right"):
            rot = json.loads(json.dumps(gt))
            for pf in ("purchaser", "seller", "company"):
                p = gt[pf]
                if direction == "left":
                    rot[pf] = {
                        "name": p["entity_type"],
                        "entity_type": p["jurisdiction"],
                        "jurisdiction": p["name"],
                    }
                else:
                    rot[pf] = {
                        "name": p["jurisdiction"],
                        "entity_type": p["name"],
                        "jurisdiction": p["entity_type"],
                    }
            p_rot = tmp_path / f"{tid}_rot_{direction}.json"
            p_rot.write_text(json.dumps(rot), encoding="utf-8")
            r_rot = parity_runner.score_task(task, p_rot, judge=fail_if_called)
            j_rot, _ = harbor_judge.score_spa(gt, rot, judge=fail_if_called)
            assert r_rot == pytest.approx(26 / 29, abs=1e-12), (tid, direction)
            assert r_rot == pytest.approx(j_rot, abs=1e-12), (tid, direction)

    assert distinct_ej_count == 28

    # 5) Swap + formatting drift on blb-spa-009.seller (Pfizer, Inc. / Delaware)
    spa009 = next(t for t in tasks if t["id"] == "blb-spa-009")
    drift_pred = json.loads(json.dumps(spa009["ground_truth"]))
    drift_pred["seller"] = {"name": "delaware", "entity_type": "Corporation", "jurisdiction": "Pfizer Inc"}
    p_drift = tmp_path / "spa009_drift.json"
    p_drift.write_text(json.dumps(drift_pred), encoding="utf-8")
    r_drift = parity_runner.score_task(spa009, p_drift, judge=fail_if_called)
    j_drift, j_drift_res = harbor_judge.score_spa(spa009["ground_truth"], drift_pred, judge=fail_if_called)
    assert r_drift == pytest.approx(28 / 29, abs=1e-12)
    assert r_drift == pytest.approx(j_drift, abs=1e-12)
    assert j_drift_res["seller"] is False


def test_spa_party_non_swap_fallback_and_prompt_symmetric(tmp_path):
    """Non-swap party mismatches route to judge with identical prompts containing attribute-boundary guidance."""
    tasks = parity_runner.load_tasks("spa")
    spa001 = next(t for t in tasks if t["id"] == "blb-spa-001")
    spa008 = next(t for t in tasks if t["id"] == "blb-spa-008")

    expected_sentence = (
        "For structured party objects (purchaser, seller, company), enforce attribute boundaries: "
        "name, entity_type, and jurisdiction must each hold the right attribute; mark false if "
        "values are swapped across attributes, placed in the wrong attribute, or not structured into those fields."
    )

    cases = [
        (
            "redundant_jurisdiction_in_entity_type",
            spa001,
            spa001["ground_truth"],
            "purchaser",
            {"name": "HealthEquity, Inc.", "entity_type": "Delaware corporation", "jurisdiction": "Delaware"},
            True,
        ),
        (
            "truncated_company_name_matching_jurisdiction",
            {
                **spa001,
                "ground_truth": {
                    **spa001["ground_truth"],
                    "company": {"name": "Delaware Corp.", "entity_type": "corporation", "jurisdiction": "Delaware"},
                },
            },
            {
                **spa001["ground_truth"],
                "company": {"name": "Delaware Corp.", "entity_type": "corporation", "jurisdiction": "Delaware"},
            },
            "company",
            {"name": "Delaware", "entity_type": "corporation", "jurisdiction": "Delaware"},
            False,
        ),
        (
            "flat_string_party_vs_dict",
            spa001,
            spa001["ground_truth"],
            "purchaser",
            "HealthEquity, Inc. Delaware corporation",
            False,
        ),
        (
            "punctuation_only_vs_na",
            spa008,
            spa008["ground_truth"],
            "seller",
            {
                "name": spa008["ground_truth"]["seller"]["name"],
                "entity_type": "???",
                "jurisdiction": "N/A",
            },
            False,
        ),
        (
            "paraphrased_swap",
            spa001,
            spa001["ground_truth"],
            "purchaser",
            {"name": "State of Delaware", "entity_type": "corporation", "jurisdiction": "HealthEquity Incorporated"},
            False,
        ),
    ]

    for label, task_obj, gt, field_id, pred_val, verdict_bool in cases:
        pred = json.loads(json.dumps(gt))
        pred[field_id] = pred_val

        assert parity_runner._fields_match_deterministic(field_id, gt[field_id], pred_val) is False, label
        assert harbor_judge._fields_match_deterministic(field_id, gt[field_id], pred_val) is False, label
        assert parity_runner._is_party_cross_field_swap(gt[field_id], pred_val) is False, label
        assert harbor_judge._is_party_cross_field_swap(gt[field_id], pred_val) is False, label

        r_prompts: list[str] = []
        j_prompts: list[str] = []
        out_path = tmp_path / f"{label}.json"
        out_path.write_text(json.dumps(pred), encoding="utf-8")

        verdict = {"fields": {field_id: verdict_bool}}
        r_score = parity_runner.score_task(
            task_obj,
            out_path,
            judge=lambda p, _v=verdict, _rp=r_prompts: (_rp.append(p), _v)[1],
        )
        j_score, j_res = harbor_judge.score_spa(
            gt,
            pred,
            judge=lambda p, _v=verdict, _jp=j_prompts: (_jp.append(p), _v)[1],
        )
        assert len(r_prompts) == 1, label
        assert r_prompts == j_prompts, label
        assert expected_sentence in r_prompts[0], label
        assert j_res[field_id] is verdict_bool, label
        expected_score = 1.0 if verdict_bool else (28 / 29)
        assert r_score == pytest.approx(expected_score, abs=1e-12), label
        assert j_score == pytest.approx(expected_score, abs=1e-12), label


def test_blb_core_019_three_negatives_and_word_min_symmetry(tmp_path, monkeypatch):
    """blb-core-019 parses all 3 negatives identically in both scorers, rejects unparsed negative lines,
    and applies deterministic word-minimum penalties identically across 400/700/799/900-word answers."""
    core019 = next(t for t in parity_runner.load_tasks("core") if t["id"] == "blb-core-019")
    harbor_rubric = (DATASETS_DIR / "blb-core-019" / "tests" / "rubric.md").read_text(encoding="utf-8")
    assert core019["rubric"] == harbor_rubric

    pos_r, neg_r = parity_runner.parse_rubric(core019["rubric"])
    pos_j, neg_j = harbor_judge.parse_rubric(harbor_rubric)
    assert pos_r == pos_j
    assert neg_r == neg_j
    assert len(neg_r) == 3
    assert neg_r[2]["id"] == "n3"
    assert neg_r[2]["penalty"] == 1.0

    # Both raise ValueError on unparsed negative lines
    bad_rubric = harbor_rubric.rstrip() + "\n4. Lose one point for bad formatting\n"
    with pytest.raises(ValueError, match="Unparsed negative rubric criterion"):
        parity_runner.parse_rubric(bad_rubric)
    with pytest.raises(ValueError, match="Unparsed negative rubric criterion"):
        harbor_judge.parse_rubric(bad_rubric)

    total_pts = sum(p["points"] for p in pos_r)
    for n_words, expected_n3 in [(400, 4), (700, 1), (799, 0), (900, 0)]:
        ans_text = " ".join(["legal"] * n_words) + "\n"
        ans_path = tmp_path / f"core019_{n_words}.md"
        ans_path.write_text(ans_text, encoding="utf-8")
        out_path = tmp_path / f"core019_{n_words}_reward.txt"
        rubric_path = tmp_path / f"core019_{n_words}_rubric.md"
        rubric_path.write_text(harbor_rubric, encoding="utf-8")

        llm_verdict = {
            "criteria": {p["id"]: True for p in pos_r},
            "negatives": {"n1": 0, "n2": 0},
        }
        r_prompts: list[str] = []
        j_prompts: list[str] = []

        r_score = parity_runner.score_task(
            core019,
            ans_path,
            judge=lambda p, _rp=r_prompts, _v=llm_verdict: (_rp.append(p), _v)[1],
        )
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "judge.py",
                "--mode",
                "core",
                "--rubric",
                str(rubric_path),
                "--answer",
                str(ans_path),
                "--out",
                str(out_path),
            ],
        )
        rc = harbor_judge.main(
            judge=lambda p, _jp=j_prompts, _v=llm_verdict: (_jp.append(p), _v)[1],
        )
        assert rc == 0
        j_score = float(out_path.read_text(encoding="utf-8").strip())
        expected_score = max(0.0, (total_pts - expected_n3 * 1.0) / total_pts)
        assert r_score == pytest.approx(expected_score, abs=1e-12), n_words
        assert j_score == pytest.approx(round(expected_score, 4), abs=1e-4), n_words
        assert r_prompts == j_prompts
        assert "n3:" not in r_prompts[0]


def test_parity_runner_retry_deadline_terminates_early(tmp_path, monkeypatch):
    """Both SPA and Core retry loops stop before 16 attempts when JUDGE_TOTAL_TIMEOUT_SEC expires."""
    monkeypatch.setenv("JUDGE_TOTAL_TIMEOUT_SEC", "10")
    clock = {"now": 100.0}

    def fake_monotonic():
        return clock["now"]

    def fake_sleep(s):
        clock["now"] += s

    monkeypatch.setattr(parity_runner.time, "monotonic", fake_monotonic)
    monkeypatch.setattr(parity_runner.time, "sleep", fake_sleep)

    # SPA mode
    spa_task = next(t for t in parity_runner.load_tasks("spa") if t["id"] == "blb-spa-001")
    spa_pred = json.loads(json.dumps(spa_task["ground_truth"]))
    spa_pred["transfer_taxes"] = "Split equally."
    spa_out = tmp_path / "spa_deadline.json"
    spa_out.write_text(json.dumps(spa_pred), encoding="utf-8")

    spa_calls = 0

    def slow_spa(_p):
        nonlocal spa_calls
        spa_calls += 1
        clock["now"] += 4.0
        raise RuntimeError("gateway timeout")

    with pytest.raises(RuntimeError, match="judge unavailable"):
        parity_runner.score_task(spa_task, spa_out, judge=slow_spa)
    assert 1 <= spa_calls < 16

    # Core mode
    clock["now"] = 200.0
    core_task = next(t for t in parity_runner.load_tasks("core") if t["id"] == "blb-core-004")
    core_out = tmp_path / "core_deadline.md"
    core_out.write_text("Sample response.", encoding="utf-8")

    core_calls = 0

    def slow_core(_p):
        nonlocal core_calls
        core_calls += 1
        clock["now"] += 4.0
        raise RuntimeError("gateway timeout")

    with pytest.raises(RuntimeError, match="judge unavailable"):
        parity_runner.score_task(core_task, core_out, judge=slow_core)
    assert 1 <= core_calls < 16


def test_blb_spa_010_party_parsing_symmetry():
    """blb-spa-010 purchaser & company extract both US/CA entity types and jurisdictions symmetrically."""
    adapter_path = (
        BIGLAW_ROOT / "repo" / "src" / "biglawbench" / "src" / "biglawbench" / "adapter.py"
    )
    spec = importlib.util.spec_from_file_location("harbor_blb_adapter", adapter_path)
    adapter_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(adapter_mod)

    spa010 = next(t for t in parity_runner.load_tasks("spa") if t["id"] == "blb-spa-010")
    gt = spa010["ground_truth"]
    harbor_gt = json.loads((DATASETS_DIR / "blb-spa-010" / "tests" / "ground_truth.json").read_text(encoding="utf-8"))
    assert gt == harbor_gt

    assert gt["purchaser"]["entity_type"] == "limited liability company; unlimited liability company"
    assert gt["purchaser"]["jurisdiction"] == "DE; British Columbia"
    assert ";;" not in gt["purchaser"]["name"]

    assert gt["company"]["entity_type"] == "corporation; unlimited liability company"
    assert gt["company"]["jurisdiction"] == "Delaware; British Columbia"
    assert ";;" not in gt["company"]["name"]

    # Direct parse_party symmetry between adapter.py and parity_runner.py
    samples = [
        'Rushmore Investment III LLC (DE limited liability company) - the "US Buyer";\n'
        '373978 B.C. ULC (British Columbia unlimited liability company) - the "CA Buyer"',
        'Meal Preparation, Inc. (Delaware corporation) -- the "US Company"\n'
        'TBMP Canada Cashco ULC (British Columbia unlimited liability company) -- the "CA Company"\n'
        'and together with any Transferred Subsidiaries, the "Group Companies"',
    ]
    for raw in samples:
        assert parity_runner.parse_party(raw) == adapter_mod.parse_party(raw)
