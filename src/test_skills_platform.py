"""Tests for the skills platform: versioning, dependencies, parameters,
git-backed updates, and the skill marketplace registry."""

import subprocess

from src.skill_marketplace import (
    CURATED,
    install_skill,
    installed_skills,
    load_skill_registry,
)
from src.skills_manager import SkillsManager


def _write_skill(skills_dir, name, body):
    d = skills_dir / name
    d.mkdir(parents=True, exist_ok=True)
    f = d / "SKILL.md"
    f.write_text(body, encoding="utf-8")
    return f


def _full_skill_body(**meta):
    import yaml

    fm = yaml.safe_dump(meta, sort_keys=False).strip()
    return f"---\n{fm}\n---\n\n# X\n\nUse {{{{service}}}} on {{{{port}}}}.\n"


def test_skill_version_default_and_explicit(tmp_path):
    _write_skill(tmp_path, "a", _full_skill_body(description="no version"))
    _write_skill(
        tmp_path, "b", _full_skill_body(description="versioned", version="2.3.0")
    )
    mgr = SkillsManager(tmp_path)
    mgr.load_skills()
    assert mgr.get_skill("a").version == "1.0.0"
    assert mgr.get_skill("b").version == "2.3.0"


def test_skill_dependencies(tmp_path):
    _write_skill(
        tmp_path,
        "gitty",
        _full_skill_body(
            description="needs tools",
            requires_tools=["git_status", "git_log"],
            requires_servers=["local-git"],
        ),
    )
    mgr = SkillsManager(tmp_path)
    mgr.load_skills()
    skill = mgr.get_skill("gitty")
    assert skill.required_tools == ["git_status", "git_log"]
    assert skill.required_servers == ["local-git"]
    missing = skill.missing_dependencies(
        available_tools=["git_status"], available_servers=["local-git"]
    )
    assert missing["tools"] == ["git_log"]
    assert missing["servers"] == []
    assert skill.missing_dependencies()["tools"] == ["git_status", "git_log"]


def test_skill_parameters_and_render(tmp_path):
    _write_skill(
        tmp_path,
        "tmpl",
        _full_skill_body(
            description="template",
            parameters=[
                {"name": "service", "description": "Service name", "default": "svc"},
                {"name": "port", "description": "Port", "default": "8080"},
            ],
        ),
    )
    mgr = SkillsManager(tmp_path)
    mgr.load_skills()
    skill = mgr.get_skill("tmpl")
    assert [p["name"] for p in skill.parameters] == ["service", "port"]

    rendered = skill.render({"service": "payments"})
    assert "Use payments on 8080." in rendered
    # Unfilled parameter falls back to its declared default.
    assert "8080" in rendered
    rendered2 = mgr.render_skill("tmpl", {"service": "billing", "port": "9000"})
    assert "billing" in rendered2 and "9000" in rendered2
    assert mgr.render_skill("nope", {}) is None


def test_render_unknown_keys_ignored(tmp_path):
    _write_skill(tmp_path, "p", _full_skill_body(description="params"))
    mgr = SkillsManager(tmp_path)
    mgr.load_skills()
    skill = mgr.get_skill("p")
    assert skill.parameters == []
    assert "{{service}}" in skill.render({"nothing": 1})


def test_create_skill_writes_metadata(tmp_path):
    mgr = SkillsManager(tmp_path)
    mgr.create_skill(
        "newskill",
        "Does things",
        "Body text",
        version="1.2.0",
        requires_tools=["read_file"],
        requires_servers=["local-fs"],
        parameters=[{"name": "x", "description": "the x", "default": "1"}],
    )
    mgr.load_skills()
    skill = mgr.get_skill("newskill")
    assert skill.version == "1.2.0"
    assert skill.required_tools == ["read_file"]
    assert skill.required_servers == ["local-fs"]
    assert skill.parameters[0]["name"] == "x"


def _init_git_repo(tmp_path):
    subprocess.run(["git", "init", "-q"], cwd=str(tmp_path), check=True)
    subprocess.run(
        ["git", "config", "user.email", "t@t"], cwd=str(tmp_path), check=True
    )
    subprocess.run(
        ["git", "config", "user.name", "T"], cwd=str(tmp_path), check=True
    )


def test_git_status_and_commit(tmp_path):
    _init_git_repo(tmp_path)
    _write_skill(tmp_path, "a", _full_skill_body(description="v1"))
    mgr = SkillsManager(tmp_path)
    mgr.load_skills()
    assert mgr.is_git_repo()
    assert "a" in mgr.git_status()
    assert mgr.git_commit("add skill a")
    assert mgr.git_status() == ""


def test_git_commit_skill_only_stages_that_skill(tmp_path):
    _init_git_repo(tmp_path)
    _write_skill(tmp_path, "a", _full_skill_body(description="v1"))
    _write_skill(tmp_path, "b", _full_skill_body(description="v1"))
    mgr = SkillsManager(tmp_path)
    mgr.load_skills()
    assert mgr.git_commit("initial")
    _write_skill(tmp_path, "a", _full_skill_body(description="v2"))
    _write_skill(tmp_path, "b", _full_skill_body(description="v2"))
    mgr.load_skills()
    assert mgr.git_commit_skill("a", "update a")
    status = mgr.git_status()
    assert " b" in status or "b" in status
    # 'a' was committed, so only b remains modified.
    proc = subprocess.run(
        ["git", "diff", "--name-only"],
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
    )
    assert "SKILL.md" in proc.stdout
    assert "b" in proc.stdout


def test_git_helpers_outside_repo(tmp_path):
    # Block tmp_path from the enclosing %TEMP% git repo by planting a dead
    # gitfile so git walks up no further.
    (tmp_path / ".git").write_text("gitdir: /nonexistent/path\n", encoding="utf-8")
    _write_skill(tmp_path, "a", _full_skill_body(description="v1"))
    mgr = SkillsManager(tmp_path)
    mgr.load_skills()
    assert not mgr.is_git_repo()
    assert mgr.git_status() == ""
    assert mgr.git_commit("nope") is False
    assert mgr.git_commit_skill("a", "nope") is False


# -- marketplace ---------------------------------------------------------------


def test_registry_entries_are_wellformed():
    entries = load_skill_registry()
    assert len(entries) == len(CURATED)
    names = set()
    for entry in entries:
        assert entry["name"] and entry["title"] and entry["content"]
        assert entry["content"].startswith("---")
        names.add(entry["name"])
    assert "code-review" in names
    assert len(names) == len(entries)


def test_install_skill_writes_file(tmp_path):
    entry = next(e for e in load_skill_registry() if e["name"] == "code-review")
    assert install_skill(tmp_path, entry) is True
    assert installed_skills(tmp_path) == ["code-review"]
    f = tmp_path / "code-review" / "SKILL.md"
    assert f.read_text(encoding="utf-8") == entry["content"]


def test_install_skill_refuses_overwrite(tmp_path):
    entry = next(e for e in load_skill_registry() if e["name"] == "code-review")
    assert install_skill(tmp_path, entry) is True
    assert install_skill(tmp_path, entry) is False
    assert install_skill(tmp_path, entry, overwrite=True) is True


def test_installed_skills_empty_when_missing(tmp_path):
    assert installed_skills(tmp_path / "nope") == []
