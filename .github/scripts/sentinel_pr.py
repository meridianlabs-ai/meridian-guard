#!/usr/bin/env python3
"""Keep one pull request open that moves the sidecar to inspect_sentinel's newest commit.

Run by .github/workflows/sentinel-pr.yml, in two jobs:

    sentinel_pr.py move [--rev <sha>]     # in a job whose token can only read
    sentinel_pr.py propose --patch <file> # in the job that can push; runs nothing

`move` changes the inspect_sentinel commit in sidecar/pyproject.toml and
deploy/litellm/compose.yaml to the head of inspect_sentinel's main (or `--rev`).
The workflow then locks, writes envoy.yaml again (which runs the new
inspect_sentinel) and hands the result over as a patch.

`propose` takes that patch as data. It checks the patch changes only the four
files a move changes, that the two it can check by itself differ from main
only in the commit, and that the commit is in the history of inspect_sentinel's
main. Then it rewrites the branch build/inspect-sentinel as main plus that one
commit, opens the pull request or updates the open one, and starts CI on the
branch (a pull request opened by a workflow doesn't start it).

README.md, "Moving to a newer inspect_sentinel", says what a move is. What a
new inspect_sentinel needs beyond these four files (a renamed setting, an
expected failure that now passes) is a person's commit on the branch; once
the branch has one, this leaves the branch and the pull request alone.

Standard library only, so the job that can push installs nothing.
"""

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path
from typing import Any

SENTINEL_SLUG = "meridianlabs-ai/inspect_sentinel"
SENTINEL_WEB = f"https://github.com/{SENTINEL_SLUG}"
# inspect_sentinel's description of the record log, which the proxies write.
RECORD_LOG_DOC = "docs/logging.qmd"

PYPROJECT = "sidecar/pyproject.toml"
GUARDRAIL = "deploy/litellm/compose.yaml"
# Everything a move may change. The first two only in the commit they name.
MOVED = [PYPROJECT, GUARDRAIL, "sidecar/uv.lock", "deploy/envoy/envoy.yaml"]

BRANCH = "build/inspect-sentinel"
CI_WORKFLOW = "ci.yaml"
BOT_NAME = "github-actions[bot]"
BOT_EMAIL = "41898282+github-actions[bot]@users.noreply.github.com"
SHA = re.compile(r"[0-9a-f]{40}")
LIST_LIMIT = 30


class Stop(Exception):
    """The run can't go on, and someone should look: the job fails."""


def run(*args: str, cwd: Path | None = None) -> str:
    result = subprocess.run(args, cwd=cwd, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise Stop(f"{' '.join(args)}\n{result.stderr.strip()}")
    return result.stdout


def gh_json(path: str) -> Any:
    return json.loads(run("gh", "api", path))


# --------------------------------------------------------------------------
# The commit the sidecar is on


def pinned(pyproject: str) -> str:
    """The inspect_sentinel commit sidecar/pyproject.toml names."""
    try:
        data = tomllib.loads(pyproject)
    except tomllib.TOMLDecodeError as error:
        raise Stop(f"{PYPROJECT} isn't TOML: {error}") from None
    source = data.get("tool", {}).get("uv", {}).get("sources", {})
    rev = source.get("inspect-sentinel", {}).get("rev")
    if not isinstance(rev, str) or not SHA.fullmatch(rev):
        raise Stop(
            f"{PYPROJECT} doesn't pin inspect-sentinel to a commit ([tool.uv.sources], "
            "rev): the sidecar is on a release, which this workflow doesn't move."
        )
    return rev


def moved(text: str, old: str, new: str, path: str) -> str:
    """The file with the commit it names changed, and nothing else."""
    if text.count(old) != 1:
        raise Stop(f"{path}: expected {old} once, found it {text.count(old)} times")
    return text.replace(old, new)


def move(root: Path, rev: str | None) -> bool:
    """Change the commit in the two files that name it. Whether anything changed."""
    if rev is None:
        out = run("git", "ls-remote", f"{SENTINEL_WEB}.git", "refs/heads/main")
        rev = out.split()[0] if out.split() else ""
    if not SHA.fullmatch(rev):
        raise Stop(f"not a full commit SHA: {rev!r}")
    old = pinned((root / PYPROJECT).read_text())
    if old == rev:
        print(f"The sidecar is already on inspect_sentinel {rev[:7]}.")
        return False
    for path in (PYPROJECT, GUARDRAIL):
        file = root / path
        file.write_text(moved(file.read_text(), old, rev, path))
    print(f"inspect_sentinel {old[:7]} -> {rev[:7]}")
    return True


# --------------------------------------------------------------------------
# The patch, which comes from a job that ran the new inspect_sentinel


def check_patch(repo: Path, patch: Path) -> None:
    """Refuse a patch that does more than change the files a move changes."""
    numstat = run("git", "apply", "--numstat", "-z", str(patch), cwd=repo)
    entries = [entry.split("\t", 2) for entry in numstat.split("\0") if entry]
    if any(added == "-" for added, _, _ in entries):
        raise Stop("the patch holds a binary change: a move's files are text")
    paths = [path for _, _, path in entries]
    extra = sorted(set(paths) - set(MOVED))
    if extra:
        raise Stop(f"the patch changes files a move doesn't: {extra}")
    if PYPROJECT not in paths:
        raise Stop(f"the patch doesn't change {PYPROJECT}")
    # New files, deletions, renames and mode changes: a move makes none.
    summary = run("git", "apply", "--summary", str(patch), cwd=repo).strip()
    if summary:
        raise Stop(f"the patch does more than edit files:\n{summary}")


def check_staged(repo: Path) -> None:
    """What the patch staged, read from the index and not from the patch's own
    words: ordinary files of a move, edited, and still ordinary files."""
    raw = run(
        "git",
        "diff",
        "--cached",
        "--raw",
        "-z",
        "--no-renames",
        "origin/main",
        cwd=repo,
    )
    fields = raw.split("\0")[:-1]
    for meta, path in zip(fields[::2], fields[1::2], strict=True):
        old_mode, new_mode, _, _, status = meta.lstrip(":").split(" ")
        if (old_mode, new_mode, status) != (
            "100644",
            "100644",
            "M",
        ) or path not in MOVED:
            raise Stop(f"the patch does more than edit a move's files: {meta} {path}")
    for path in MOVED:
        if not (repo / path).read_bytes().strip():
            raise Stop(f"the patch empties {path}")


def apply_patch(repo: Path, patch: Path) -> tuple[str, str]:
    """Apply the patch to origin/main's files. The old and the new commit."""
    run("git", "checkout", "--quiet", "-B", BRANCH, "origin/main", cwd=repo)
    before = {p: (repo / p).read_bytes() for p in (PYPROJECT, GUARDRAIL)}
    old = pinned(before[PYPROJECT].decode())
    check_patch(repo, patch)
    run("git", "apply", "--index", str(patch), cwd=repo)
    check_staged(repo)
    new = pinned((repo / PYPROJECT).read_text())
    if new == old:
        raise Stop("the patch doesn't move the sidecar")
    # These two are ours to check, byte for byte: main's, with the one commit
    # changed.
    for path in (PYPROJECT, GUARDRAIL):
        wanted = moved(before[path].decode(), old, new, path).encode()
        if (repo / path).read_bytes() != wanted:
            raise Stop(f"{path}: the patch changes more than the commit")
    return old, new


# --------------------------------------------------------------------------
# The pull request


def code(text: str, limit: int = 140) -> str:
    """Someone else's text as a code span, where GitHub reads no Markdown,
    mentions, links or HTML: a commit's title."""
    text = " ".join(text.split()).replace("`", "'")
    return f"`{text[: limit - 1] + '…' if len(text) > limit else text}`"


def pull_links(title: str) -> str:
    """Links to the inspect_sentinel pull requests a title names as `#12`:
    inside the code span they aren't links, and bare they'd be this
    repository's."""
    numbers = dict.fromkeys(re.findall(r"(?<![\w/&])#(\d{1,6})\b", title))
    return "".join(f" [#{n}]({SENTINEL_WEB}/pull/{n})" for n in numbers)


def title_of(commit: dict[str, Any]) -> str:
    return str(commit["commit"]["message"]).split("\n", 1)[0]


def pr_title(new: str) -> str:
    return f"build: the sidecar on inspect_sentinel at a commit of main ({new[:7]})"


def pr_body(old: str, new: str, comparison: dict[str, Any]) -> str:
    """The pull request's description: the same inputs give the same text."""
    commits = comparison.get("commits", [])
    files = [f.get("filename") for f in comparison.get("files", [])]
    count = comparison.get("total_commits", len(commits))
    lines = [
        f"Moves the sidecar from inspect_sentinel `{old[:7]}` to `{new[:7]}`, a "
        f"commit of its `main` ({count} commit{'' if count == 1 else 's'} on): "
        f"{SENTINEL_WEB}/compare/{old}...{new}",
        "",
        "## What it brings",
        "",
    ]
    listed = [
        f"- [`{c['sha'][:7]}`]({SENTINEL_WEB}/commit/{c['sha']}) "
        f"{code(title_of(c))}{pull_links(title_of(c))}"
        for c in reversed(commits)
    ]
    extra = len(listed) - LIST_LIMIT
    lines += listed[:LIST_LIMIT] + ([f"- and {extra} more"] if extra > 0 else [])
    if RECORD_LOG_DOC in files:
        lines += [
            "",
            f"**The record log's description changed** (`{RECORD_LOG_DOC}`). The "
            "proxies write the record log, and whoever keeps it needs to know "
            "what changed in it: say so in this pull request before it merges.",
        ]
    elif len(files) >= 300:
        lines += [
            "",
            f"Couldn't tell whether the record log's description (`{RECORD_LOG_DOC}`) "
            "changed, the comparison is too long: check it by hand.",
        ]
    lines += [
        "",
        "## What this changes",
        "",
        'README.md, "Moving to a newer inspect_sentinel", steps 1 to 3:',
        "",
        f"- `{PYPROJECT}`: the commit, and `sidecar/uv.lock` locked again.",
        "- `deploy/envoy/envoy.yaml`: written again by `write_envoy_yaml.py`.",
        f"- `{GUARDRAIL}`: LiteLLM's guardrail, at the same commit.",
        "",
        "Steps 4 and 5 are a person's, if CI asks for them: a setting the new "
        "inspect_sentinel renames (`deploy/*/sentinel.yaml`), and an expected "
        "failure it fixes (`ci/test_proxy.py`). Push them to this branch.",
        "",
        "---",
        "",
        "Opened by `.github/workflows/sentinel-pr.yml`, which keeps this pull "
        "request on the head of inspect_sentinel's `main`. It rewrites the branch "
        f"`{BRANCH}` each time, and starts CI on it by hand, since a pull request "
        "a workflow opens doesn't. Once the branch has a commit by anyone else, "
        "it leaves the branch and this description alone. Closing this doesn't "
        "decline the move: the next run opens it again.",
    ]
    return "\n".join(lines) + "\n"


def same_text(a: str, b: str) -> bool:
    def clean(text: str) -> str:
        lines = text.replace("\r\n", "\n").split("\n")
        return "\n".join(line.rstrip() for line in lines).strip()

    return clean(a) == clean(b)


def branch_exists(repo: Path) -> bool:
    remote = f"refs/remotes/origin/{BRANCH}"
    if run("git", "ls-remote", "--heads", "origin", BRANCH, cwd=repo).strip():
        run(
            "git",
            "fetch",
            "--quiet",
            "origin",
            f"+refs/heads/{BRANCH}:{remote}",
            cwd=repo,
        )
        return True
    return False


def propose(repo: Path, patch: Path, dry_run: bool) -> None:
    run(
        "git",
        "fetch",
        "--quiet",
        "origin",
        "+refs/heads/main:refs/remotes/origin/main",
        cwd=repo,
    )
    old, new = apply_patch(repo, patch)

    # Only a commit of inspect_sentinel's main: the comparison from it to main
    # is "ahead" or "identical" exactly when main's history holds it.
    to_main = gh_json(f"repos/{SENTINEL_SLUG}/compare/{new}...main")
    if to_main.get("status") not in ("ahead", "identical"):
        raise Stop(f"{new} isn't in the history of inspect_sentinel's main")
    comparison = gh_json(f"repos/{SENTINEL_SLUG}/compare/{old}...{new}")
    title, body = pr_title(new), pr_body(old, new, comparison)
    if dry_run:
        print(f"Would propose:\n\n{title}\n\n{body}")
        return

    existed = branch_exists(repo)
    found = json.loads(
        run(
            "gh",
            "pr",
            "list",
            "--head",
            BRANCH,
            "--base",
            "main",
            "--state",
            "open",
            "--json",
            "number,title,body",
            cwd=repo,
        )  # fmt: skip
    )
    # Someone's commit on the branch of the open pull request is theirs to
    # keep. With no pull request open, the branch is a leftover (its pull
    # request was closed or merged), and is written over.
    if existed and found:
        emails = run(
            "git", "log", "--format=%ae", f"origin/main..origin/{BRANCH}", cwd=repo
        )
        others = sorted({e for e in emails.split() if e != BOT_EMAIL})
        if others:
            print(
                f"::warning::{BRANCH} has commits by {', '.join(others)}: leaving the "
                f"branch and its pull request alone. inspect_sentinel's main is {new[:7]}."
            )
            return
    tree = run("git", "write-tree", cwd=repo).strip()
    if (
        existed
        and tree
        == run("git", "rev-parse", f"origin/{BRANCH}^{{tree}}", cwd=repo).strip()
    ):
        print(f"{BRANCH} already proposes {new[:7]}.")
    else:
        identity = ["-c", f"user.name={BOT_NAME}", "-c", f"user.email={BOT_EMAIL}"]
        message = f"{title}\n\n{SENTINEL_WEB}/compare/{old}...{new}\n"
        run("git", *identity, "commit", "--quiet", "-m", message, cwd=repo)
        # Only over the branch as this run read it: never over a commit pushed since.
        seen = (
            run("git", "rev-parse", f"origin/{BRANCH}", cwd=repo).strip()
            if existed
            else ""
        )
        lease = f"--force-with-lease={BRANCH}:{seen}"
        run("git", "push", "--quiet", lease, "origin", BRANCH, cwd=repo)
        print(f"Pushed {BRANCH}: {new[:7]}")
        run("gh", "workflow", "run", CI_WORKFLOW, "--ref", BRANCH, cwd=repo)

    with tempfile.NamedTemporaryFile("w", suffix=".md") as file:
        file.write(body)
        file.flush()
        if not found:
            try:
                out = run(
                    "gh", "pr", "create", "--base", "main", "--head", BRANCH,
                    "--title", title, "--body-file", file.name, cwd=repo,
                )  # fmt: skip
            except Stop as error:
                raise Stop(
                    f"{error}\nIf GitHub says Actions may not create pull requests: "
                    'Settings, Actions, General, "Allow GitHub Actions to create '
                    'and approve pull requests".'
                ) from None
            print(f"Opened {out.strip()}")
        elif found[0]["title"] != title or not same_text(found[0]["body"], body):
            number = str(found[0]["number"])
            run(
                "gh",
                "pr",
                "edit",
                number,
                "--title",
                title,
                "--body-file",
                file.name,
                cwd=repo,
            )
            print(f"Updated pull request {number}")
        else:
            print(f"Pull request {found[0]['number']} is up to date")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    mover = commands.add_parser("move")
    mover.add_argument(
        "--rev", help="an inspect_sentinel commit; default: its main's head"
    )
    proposer = commands.add_parser("propose")
    proposer.add_argument("--patch", type=Path, required=True)
    proposer.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    try:
        root = Path(run("git", "rev-parse", "--show-toplevel").strip())
        if args.command == "move":
            changed = move(root, args.rev or None)
            output = os.environ.get("GITHUB_OUTPUT")
            if output:
                with open(output, "a") as file:
                    file.write(f"changed={'true' if changed else 'false'}\n")
        else:
            propose(root, args.patch.resolve(), args.dry_run)
    except Stop as error:
        print(f"::error::{error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
