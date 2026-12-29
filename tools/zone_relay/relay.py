"""Exchange diagnostic notes, patches, and validation results over Git."""

import argparse
import re
import shutil
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

CASE_PREFIX = "refs/heads/zone-relay/"
CASE_NAME = re.compile(r"[a-z0-9][a-z0-9-]{0,62}")
PHASES = ("report", "reply", "verify")


class RelayError(Exception):
    pass


def git(repo, *args, allowed=(0,)):
    result = subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        check=False,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)
        if getattr(sys, "frozen", False)
        else 0,
    )
    if result.returncode not in allowed:
        detail = result.stderr.decode("utf-8", errors="replace").strip()
        raise RelayError(detail or f"git {args[0]} exited with {result.returncode}")
    return result


def fetch(repo, remote, ref):
    git(repo, "init", "--quiet")
    git(repo, "config", "core.autocrlf", "false")
    result = git(
        repo, "ls-remote", "--exit-code", "--refs", "--", remote, ref, allowed=(0, 2)
    )
    if result.returncode == 2:
        return False
    git(repo, "fetch", "--no-tags", "--depth=1", "--", remote, ref)
    git(repo, "checkout", "--quiet", "--detach", "FETCH_HEAD")
    return True


def safe_entries(directory):
    for path in directory.iterdir():
        if path.is_symlink() or not (path.is_dir() or path.is_file()):
            raise RelayError(f"Unsupported entry in relay branch: {path.name}")
        if path.is_dir():
            yield from safe_entries(path)
        yield path


def read_case(repo):
    entries = sorted(path for path in repo.iterdir() if path.name != ".git")
    for index, entry in enumerate(entries, start=1):
        phase = next_phase(index - 1)
        if (
            entry.name != f"{index:06d}-{phase}"
            or not entry.is_dir()
            or entry.is_symlink()
        ):
            raise RelayError(f"Unexpected entry in relay branch: {entry.name}")
        list(safe_entries(entry))
        if not (entry / "note.md").is_file():
            raise RelayError(f"Missing note.md in {entry.name}")
    return entries


def next_phase(entries_count):
    if not entries_count:
        return "report"
    return "reply" if entries_count % 2 else "verify"


def build_patch(source, base_ref, entry):
    base = git(
        source, "rev-parse", "--verify", "--end-of-options", f"{base_ref}^{{commit}}"
    )
    base = base.stdout.decode("ascii").strip()
    head = git(source, "rev-parse", "--verify", "HEAD^{commit}")
    head = head.stdout.decode("ascii").strip()
    ancestor = git(source, "merge-base", "--is-ancestor", base, head, allowed=(0, 1))
    if ancestor.returncode == 1:
        raise RelayError(
            "--patch-from must be an ancestor of the source repository's HEAD"
        )
    patch = git(
        source,
        "diff",
        "--no-color",
        "--no-ext-diff",
        "--no-textconv",
        "--binary",
        "--full-index",
        "--no-renames",
        "--no-relative",
        "--submodule=short",
        "--src-prefix=a/",
        "--dst-prefix=b/",
        base,
        head,
        "--",
    ).stdout
    if not patch:
        raise RelayError("The selected commits have no changes to publish")
    (entry / "change.patch").write_bytes(patch)
    (entry / "patch-base.txt").write_text(f"{base}\n", encoding="ascii")


def list_cases(remote):
    refs = git(
        Path(tempfile.gettempdir()),
        "ls-remote",
        "--refs",
        "--",
        remote,
        f"{CASE_PREFIX}*",
    ).stdout.decode("utf-8", errors="replace")
    names = (
        line.split("\t", 1)[-1].removeprefix(CASE_PREFIX) for line in refs.splitlines()
    )
    return sorted(name for name in names if CASE_NAME.fullmatch(name))


@contextmanager
def case_checkout(remote, case):
    if not CASE_NAME.fullmatch(case):
        raise RelayError(
            "case must be 1–63 lowercase ASCII letters, digits, or hyphens, starting with a letter or digit"
        )
    ref = f"{CASE_PREFIX}{case}"
    with tempfile.TemporaryDirectory(prefix="zone-relay-") as folder:
        repo = Path(folder)
        entries = read_case(repo) if fetch(repo, remote, ref) else []
        yield repo, ref, entries


def publish_case(
    remote, case, phase, note, attachments=(), patch_from=None, source=None
):
    if not note.strip():
        raise RelayError("The note is empty")
    if patch_from and phase != "reply":
        raise RelayError("--patch-from is only supported for reply entries")

    with case_checkout(remote, case) as (repo, ref, entries):
        expected = next_phase(len(entries))
        if phase != expected:
            raise RelayError(f"Case {case} expects a {expected} entry")

        entry = repo / f"{len(entries) + 1:06d}-{phase}"
        entry.mkdir()
        (entry / "note.md").write_text(note, encoding="utf-8", newline="\n")
        if attachments:
            folder = entry / "attachments"
            folder.mkdir()
            for index, path in enumerate(attachments, start=1):
                if not path.is_file():
                    raise RelayError(f"Attachment is not a file: {path}")
                shutil.copyfile(path, folder / f"{index:03d}-{path.name}")
        if patch_from:
            build_patch(source or Path.cwd(), patch_from, entry)

        git(repo, "add", "--force", "--", entry.name)
        git(repo, "commit", "--quiet", "-m", f"{case}: {phase}")
        git(repo, "push", "--", remote, f"HEAD:{ref}")
        return entry.name


def pull_case(remote, case, destination):
    with case_checkout(remote, case) as (_, _, entries):
        if not entries:
            raise RelayError(f"Case not found: {case}")
        destination.mkdir()
        try:
            for entry in entries:
                shutil.copytree(entry, destination / entry.name)
        except OSError:
            shutil.rmtree(destination, ignore_errors=True)
            raise
        return len(entries)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--remote", required=True, help="URL or absolute path of the relay repository"
    )
    commands = parser.add_subparsers(dest="command", required=True)
    upload = commands.add_parser("publish", help="append an entry to a case")
    upload.add_argument("case")
    upload.add_argument("phase", choices=PHASES)
    upload.add_argument("--note", type=Path, required=True, help="UTF-8 Markdown file")
    upload.add_argument("--attach", type=Path, action="append", default=[])
    upload.add_argument(
        "--patch-from", metavar="COMMIT", help="include a diff from COMMIT to HEAD"
    )
    upload.add_argument(
        "--source", type=Path, default=Path.cwd(), help="source checkout for the patch"
    )
    download = commands.add_parser("pull", help="export a case to a new directory")
    download.add_argument("case")
    download.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.command == "publish":
            entry = publish_case(
                args.remote,
                args.case,
                args.phase,
                args.note.read_text(encoding="utf-8-sig"),
                args.attach,
                args.patch_from,
                args.source,
            )
            print(f"Published {args.case}/{entry}")
        else:
            destination = args.out.absolute()
            count = pull_case(args.remote, args.case, destination)
            print(f"Exported {count} entries to {destination}")
    except (RelayError, OSError, UnicodeError) as error:
        print(f"zone-relay: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
