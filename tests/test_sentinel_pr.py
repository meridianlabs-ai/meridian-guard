"""`.github/scripts/sentinel_pr.py`: the pull request that moves the sidecar to
a newer inspect_sentinel. The checks on the patch are what keep the job that
can push from trusting the job that ran the new inspect_sentinel, so they're
tested against real patches, in a throwaway repository."""

import importlib.util
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "sentinel_pr", ROOT / ".github" / "scripts" / "sentinel_pr.py"
)
assert _spec and _spec.loader
cli: Any = importlib.util.module_from_spec(_spec)
sys.modules["sentinel_pr"] = cli
_spec.loader.exec_module(cli)

OLD = "a" * 40
NEW = "b" * 40


def pyproject(rev: str) -> str:
    return (
        '[project]\nname = "sidecar"\nversion = "0"\n'
        "[tool.uv.sources]\n"
        f'inspect-sentinel = {{ git = "https://example.test/s", rev = "{rev}" }}\n'
    )


def git(cwd: Path, *args: str) -> str:
    identity = ["-c", "user.name=Someone", "-c", "user.email=someone@example.com"]
    return subprocess.run(
        ["git", *identity, *args], cwd=cwd, check=True, capture_output=True, text=True
    ).stdout


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """A clone whose origin/main holds the four files a move changes."""
    origin = tmp_path / "origin.git"
    git(tmp_path, "init", "-q", "--bare", "-b", "main", str(origin))
    clone = tmp_path / "repo"
    git(tmp_path, "clone", "-q", str(origin), str(clone))
    files = {
        cli.PYPROJECT: pyproject(OLD),
        cli.GUARDRAIL: f"build: pip install git+https://example.test/s@{OLD}#x\n",
        "sidecar/uv.lock": f"rev = {OLD}\n",
        "deploy/envoy/envoy.yaml": "listeners: []\n",
        "README.md": "docs\n",
    }
    for path, text in files.items():
        (clone / path).parent.mkdir(parents=True, exist_ok=True)
        (clone / path).write_text(text)
    git(clone, "checkout", "-q", "-B", "main")
    git(clone, "add", "-A")
    git(clone, "commit", "-q", "-m", "first")
    git(clone, "push", "-q", "origin", "main")
    return clone


def patch_of(repo: Path, tmp_path: Path) -> Path:
    """The working tree's changes as a patch, and the tree put back."""
    git(repo, "add", "-A")
    patch = tmp_path / "sentinel.patch"
    # As bytes: read as text, a patch loses its carriage returns.
    diff = subprocess.run(
        ["git", "diff", "--binary", "--cached"],
        cwd=repo,
        check=True,
        capture_output=True,
    )
    patch.write_bytes(diff.stdout)
    git(repo, "reset", "-q", "--hard")
    return patch


def test_the_real_files_name_the_commit_once() -> None:
    old = cli.pinned((ROOT / cli.PYPROJECT).read_text())
    for path in (cli.PYPROJECT, cli.GUARDRAIL):
        changed = cli.moved((ROOT / path).read_text(), old, NEW, path)
        assert NEW in changed and old not in changed


def test_a_sidecar_on_a_release_is_not_moved() -> None:
    with pytest.raises(cli.Stop, match="on a release"):
        cli.pinned('[project]\ndependencies = ["inspect-sentinel==0.6.0"]\n')


def test_move_changes_the_commit_in_both_files(repo: Path) -> None:
    assert cli.move(repo, NEW) is True
    assert (repo / cli.PYPROJECT).read_text() == pyproject(NEW)
    assert NEW in (repo / cli.GUARDRAIL).read_text()
    assert cli.move(repo, NEW) is False
    with pytest.raises(cli.Stop, match="not a full commit SHA"):
        cli.move(repo, "main")


def test_a_moves_patch_applies(repo: Path, tmp_path: Path) -> None:
    cli.move(repo, NEW)
    (repo / "sidecar/uv.lock").write_text(f"rev = {NEW}\n")
    (repo / "deploy/envoy/envoy.yaml").write_text("listeners: [one]\n")
    patch = patch_of(repo, tmp_path)
    assert cli.apply_patch(repo, patch) == (OLD, NEW)
    assert (repo / "sidecar/uv.lock").read_text() == f"rev = {NEW}\n"


def test_a_patch_that_touches_another_file_is_refused(
    repo: Path, tmp_path: Path
) -> None:
    cli.move(repo, NEW)
    (repo / "README.md").write_text("something else\n")
    with pytest.raises(cli.Stop, match=r"files a move doesn't: \['README.md'\]"):
        cli.apply_patch(repo, patch_of(repo, tmp_path))


def test_a_patch_that_adds_a_file_is_refused(repo: Path, tmp_path: Path) -> None:
    cli.move(repo, NEW)
    (repo / ".github").mkdir()
    (repo / ".github/workflow.yml").write_text("on: push\n")
    with pytest.raises(cli.Stop, match="files a move doesn't"):
        cli.apply_patch(repo, patch_of(repo, tmp_path))


def test_a_patch_that_changes_a_files_mode_is_refused(
    repo: Path, tmp_path: Path
) -> None:
    cli.move(repo, NEW)
    (repo / "sidecar/uv.lock").chmod(0o755)
    with pytest.raises(cli.Stop, match="more than edit files"):
        cli.apply_patch(repo, patch_of(repo, tmp_path))


@pytest.mark.parametrize(
    "path", ["sidecar/pyproject.toml", "deploy/litellm/compose.yaml"]
)
def test_a_patch_that_changes_more_than_the_commit_is_refused(
    repo: Path, tmp_path: Path, path: str
) -> None:
    cli.move(repo, NEW)
    with (repo / path).open("a") as file:
        file.write("# and something else\n")
    with pytest.raises(cli.Stop, match="more than the commit"):
        cli.apply_patch(repo, patch_of(repo, tmp_path))


def test_a_mode_change_the_patch_only_half_says_is_refused(
    repo: Path, tmp_path: Path
) -> None:
    # `new mode` with no `old mode` line: git's summary of the patch says
    # nothing, and applying it still makes the file executable.
    cli.move(repo, NEW)
    (repo / "sidecar/uv.lock").write_text(f"rev = {NEW}\n")
    patch = patch_of(repo, tmp_path)
    header = "diff --git a/sidecar/uv.lock b/sidecar/uv.lock\n"
    text = patch.read_text()
    assert header in text
    patch.write_text(text.replace(header, header + "new mode 100755\n"))
    with pytest.raises(cli.Stop, match="more than edit"):
        cli.apply_patch(repo, patch)


def test_a_patch_that_changes_line_ends_is_refused(repo: Path, tmp_path: Path) -> None:
    cli.move(repo, NEW)
    file = repo / cli.GUARDRAIL
    file.write_bytes(file.read_bytes().replace(b"\n", b"\r\n"))
    with pytest.raises(cli.Stop, match="more than the commit"):
        cli.apply_patch(repo, patch_of(repo, tmp_path))


def test_a_patch_that_empties_a_file_is_refused(repo: Path, tmp_path: Path) -> None:
    cli.move(repo, NEW)
    (repo / "deploy/envoy/envoy.yaml").write_text("")
    with pytest.raises(cli.Stop, match="empties deploy/envoy/envoy.yaml"):
        cli.apply_patch(repo, patch_of(repo, tmp_path))


def test_a_patch_that_moves_nothing_is_refused(repo: Path, tmp_path: Path) -> None:
    (repo / "sidecar/uv.lock").write_text("rev = something\n")
    with pytest.raises(cli.Stop, match="doesn't change sidecar/pyproject.toml"):
        cli.apply_patch(repo, patch_of(repo, tmp_path))


def comparison(files: list[str]) -> dict[str, Any]:
    return {
        "total_commits": 1,
        "commits": [
            {
                "sha": NEW,
                "commit": {"message": "fix: thanks @someone <b> (#464)\n\nbody"},
            }
        ],
        "files": [{"filename": name} for name in files],
    }


def test_the_description_makes_commit_titles_plain() -> None:
    body = cli.pr_body(OLD, NEW, comparison([]))
    # A code span, where GitHub reads no mention, HTML or link, and the pull
    # request linked beside it.
    assert (
        f"- [`{NEW[:7]}`]({cli.SENTINEL_WEB}/commit/{NEW}) "
        f"`fix: thanks @someone <b> (#464)` [#464]({cli.SENTINEL_WEB}/pull/464)\n"
    ) in body
    assert "(1 commit on)" in body
    assert "record log" not in body


def test_the_description_flags_a_record_log_change() -> None:
    body = cli.pr_body(OLD, NEW, comparison(["src/x.py", cli.RECORD_LOG_DOC]))
    assert "The record log's description changed" in body
    many = cli.pr_body(OLD, NEW, comparison([f"f{i}" for i in range(300)]))
    assert "Couldn't tell whether the record log" in many
