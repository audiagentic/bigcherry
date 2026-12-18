import json
import subprocess
from pathlib import Path

from bigcherry.build import build_commit


def git(repo, *args):
    subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", *args], check=True,
                   capture_output=True)


def repo_with_commits(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init", "-q", "-b", "main")
    (repo / "a.txt").write_text("1")
    git(repo, "add", "a.txt")
    git(repo, "commit", "-qm", "one")
    return repo


def head(repo):
    return subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()


def test_state_of_a_clean_and_a_dirty_tree(tmp_path):
    repo = repo_with_commits(tmp_path)
    clean = build_commit.capture_source_state(repo)
    assert clean == {"bigcherry_commit": head(repo), "bigcherry_dirty": False, "bigcherry_dirty_paths": []}
    (repo / "a.txt").write_text("2")
    dirty = build_commit.capture_source_state(repo)
    assert dirty["bigcherry_dirty"] is True and dirty["bigcherry_dirty_paths"] == ["a.txt"]


def test_state_is_unknown_outside_a_repository(tmp_path):
    state = build_commit.capture_source_state(tmp_path / "nowhere")
    assert state["bigcherry_commit"] is None and state["bigcherry_dirty"] is None


def test_cli_prints_commit_dirty_and_commits_behind(tmp_path, capsys):
    repo = repo_with_commits(tmp_path)
    built = head(repo)
    (repo / "b.txt").write_text("x")
    git(repo, "add", "b.txt")
    git(repo, "commit", "-qm", "two")
    git(repo, "update-ref", "refs/remotes/origin/main", "HEAD")      # origin/main is one commit ahead of the build
    build = tmp_path / "build"
    build.mkdir()
    (build / "bigcherry-build-metadata-radiance.json").write_text(json.dumps(
        {"bigcherry_commit": built, "bigcherry_dirty": True, "bigcherry_dirty_paths": ["x/y.cpp"]}))
    assert build_commit.main([str(build), "--repo", str(repo)]) == 0
    out = capsys.readouterr().out.splitlines()
    assert out == [f"commit {built}", "dirty true", "dirty-path x/y.cpp", "behind-origin-main 1"]
    assert build_commit.main([str(build), "--repo", str(repo), "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == {"commit": built, "dirty": True, "dirty_paths": ["x/y.cpp"],
                                                   "behind_origin_main": 1}


def test_cli_exits_1_when_the_build_records_no_commit(tmp_path, capsys):
    build = tmp_path / "old-build"
    build.mkdir()
    (build / "bigcherry-build-metadata-radiance.json").write_text(json.dumps({"build_id": "x"}))
    assert build_commit.main([str(build), "--repo", str(tmp_path)]) == 1
    assert "no source commit" in capsys.readouterr().err
    assert build_commit.main([str(tmp_path / "missing")]) == 1
