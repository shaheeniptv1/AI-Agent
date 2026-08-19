from pathlib import Path

from src.agent_bench import (
    AgentBenchHistory,
    AgentBenchTask,
    check_command_output,
    check_command_succeeds,
    check_file_contains,
    check_file_exists,
    check_regex,
    default_suite,
    run_suite,
    run_task,
)


def _noop_solve(prompt: str, workspace: Path) -> None:
    return None


def _write_file_solver(relative: str, content: str):
    def _solve(prompt: str, workspace: Path) -> None:
        path = workspace / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")

    return _solve


def _task(checks, task_id="t", **kwargs):
    return AgentBenchTask(
        task_id=task_id,
        name="Test task",
        description="A test task.",
        prompt="Do the thing.",
        checks=checks,
        **kwargs,
    )


def test_check_file_exists(tmp_path):
    (tmp_path / "a.txt").write_text("hi", encoding="utf-8")
    assert check_file_exists("a.txt").fn(tmp_path)
    assert not check_file_exists("missing.txt").fn(tmp_path)


def test_check_file_contains(tmp_path):
    (tmp_path / "a.txt").write_text("hello world", encoding="utf-8")
    assert check_file_contains("a.txt", "hello").fn(tmp_path)
    assert not check_file_contains("a.txt", "nope").fn(tmp_path)
    assert not check_file_contains("missing.txt", "hello").fn(tmp_path)


def test_check_regex(tmp_path):
    (tmp_path / "a.txt").write_text("def Greet(name):", encoding="utf-8")
    assert check_regex("a.txt", r"def\s+greet").fn(tmp_path)
    assert not check_regex("a.txt", r"class\s+Greet").fn(tmp_path)
    assert not check_regex("missing.txt", r"def\s+greet").fn(tmp_path)


def test_check_command_succeeds_and_output(tmp_path):
    ok = check_command_succeeds("python -c \"print('x')\"")
    assert ok.fn(tmp_path)
    fails = check_command_succeeds("python -c \"import does_not_exist_zz\"")
    assert not fails.fn(tmp_path)

    out = check_command_output("python -c \"print('hello agent')\"", "hello agent")
    assert out.fn(tmp_path)
    wrong = check_command_output("python -c \"print('hello agent')\"", "goodbye")
    assert not wrong.fn(tmp_path)


def test_run_task_success(tmp_path):
    task = _task(
        checks=[check_file_exists("out.txt"), check_file_contains("out.txt", "done")],
        setup={"out.txt": ""},
    )
    report = run_task(task, _write_file_solver("out.txt", "done here"), workspace=tmp_path)
    assert report["passed"] is True
    assert report["error"] is None
    assert report["duration_s"] >= 0
    assert all(c["passed"] for c in report["checks"])


def test_run_task_failure_scores_checks(tmp_path):
    task = _task(
        checks=[check_file_exists("out.txt"), check_file_contains("out.txt", "done")]
    )
    report = run_task(task, _noop_solve, workspace=tmp_path)
    assert report["passed"] is False
    assert report["error"] is None
    assert [c["passed"] for c in report["checks"]] == [False, False]


def test_run_task_writes_setup_before_solve(tmp_path):
    seen = {}

    def _solver(prompt, workspace):
        seen["setup_written"] = (workspace / "seed.txt").read_text(encoding="utf-8")

    task = _task(checks=[check_file_exists("seed.txt")], setup={"seed.txt": "seeded"})
    run_task(task, _solver, workspace=tmp_path)
    assert seen["setup_written"] == "seeded"


def test_run_task_survives_solver_crash(tmp_path):
    def _boom(prompt, workspace):
        raise RuntimeError("model exploded")

    task = _task(checks=[check_file_exists("out.txt")])
    report = run_task(task, _boom, workspace=tmp_path)
    assert report["passed"] is False
    assert "model exploded" in report["error"]
    assert report["checks"][0]["passed"] is False


def test_run_task_isolation(tmp_path):
    task = _task(checks=[check_file_exists("out.txt")])
    run_task(task, _write_file_solver("out.txt", "x"), workspace=tmp_path)
    assert (tmp_path / "t" / "out.txt").is_file()
    assert not (tmp_path / "out.txt").exists()


def test_run_task_uses_own_temp_dir(tmp_path):
    task = _task(checks=[check_file_exists("out.txt")])
    report = run_task(task, _write_file_solver("out.txt", "x"))
    assert report["passed"] is True


def test_run_suite_aggregates(tmp_path):
    passing = _task(
        checks=[check_file_exists("ok.txt")],
        task_id="pass",
    )
    failing = _task(
        checks=[check_file_exists("ok.txt")],
        task_id="fail",
    )

    def _solver(prompt, workspace):
        if workspace.name == "pass":
            (workspace / "ok.txt").write_text("x", encoding="utf-8")

    summary = run_suite([passing, failing], _solver, workspace=tmp_path)
    assert summary["total"] == 2
    assert summary["passed"] == 1
    assert summary["score"] == 50
    assert [t["task_id"] for t in summary["tasks"]] == ["pass", "fail"]
    assert summary["tasks"][0]["passed"] is True
    assert summary["tasks"][1]["passed"] is False


def test_default_suite_is_well_formed():
    tasks = default_suite()
    assert len(tasks) >= 5
    ids = [t.task_id for t in tasks]
    assert len(ids) == len(set(ids)), "task ids must be unique"
    for task in tasks:
        assert task.name
        assert task.prompt
        assert task.checks
        for check in task.checks:
            assert check.description


def test_agent_bench_history_roundtrip(tmp_path):
    path = tmp_path / "agent_benchmarks.json"
    history = AgentBenchHistory(path)
    report = {"timestamp": "2026-01-01T00:00:00", "score": 83, "passed": 5, "total": 6}
    history.add(report)
    reloaded = AgentBenchHistory(path)
    assert reloaded.entries == [report]
    reloaded.add(report)
    assert len(reloaded.entries) == 1


def test_agent_bench_history_caps_entries(tmp_path):
    path = tmp_path / "agent_benchmarks.json"
    history = AgentBenchHistory(path, max_entries=3)
    for i in range(5):
        history.add({"timestamp": str(i), "score": i})
    assert len(history.entries) == 3
    assert history.entries[0]["timestamp"] == "4"
    reloaded = AgentBenchHistory(path, max_entries=3)
    assert reloaded.entries == history.entries
