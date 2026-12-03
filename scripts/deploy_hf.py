"""Deploy the committed `main` branch to a Hugging Face Docker Space.

    hf auth login                                   # once: paste a token with "write" access
    python scripts/deploy_hf.py YOUR_HF_USERNAME/sam-voice
    python scripts/deploy_hf.py YOUR_HF_USERNAME/sam-voice --gemini-secret-from-env   # also store GEMINI_API_KEY

Uploads exactly the files tracked by git on main (minus the textbook PDFs, notebook, test audio and tests),
with deploy/hf/README.md as the Space's README. Files removed from main are removed from the Space too.
The Space then builds the Dockerfile; watch the "Logs" tab on the Space page.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXCLUDE_PREFIXES = ("Data/", "data/", "notebook/", "testAudio/", "tests/", "deploy/")
EXCLUDE_FILES = {"README.md", ".gitattributes"}  # README replaced by deploy/hf/README.md; the Space keeps its own LFS rules
SPACE_README = "deploy/hf/README.md"


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, check=True, capture_output=True, text=True).stdout.strip()


def committed(path: str) -> bytes:
    """File content exactly as committed (LF line endings, not the Windows checkout copy)."""
    return subprocess.run(["git", "show", f"HEAD:{path}"], cwd=ROOT, check=True, capture_output=True).stdout


def tracked_files() -> list[str]:
    files = git("ls-files", "-z").split("\0")
    return [f for f in files if f and not f.startswith(EXCLUDE_PREFIXES) and f not in EXCLUDE_FILES]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("space", help="Space id, e.g. your-username/sam-voice")
    ap.add_argument("--private", action="store_true", help="create the Space as private (only you can open it)")
    ap.add_argument("--gemini-secret-from-env", action="store_true", help="copy GEMINI_API_KEY from .env into the Space secrets")
    ap.add_argument("--branch", default="main", help="git branch that must be checked out (default: main)")
    args = ap.parse_args()

    branch = git("rev-parse", "--abbrev-ref", "HEAD")
    if branch != args.branch:
        sys.exit(f"You are on '{branch}'. Deploys come from '{args.branch}': run `git checkout {args.branch}` first.")
    if git("status", "--porcelain", "--untracked-files=no"):
        sys.exit("There are uncommitted changes. Commit (and push) them first so the Space matches main.")

    from huggingface_hub import CommitOperationAdd, CommitOperationDelete, HfApi

    api = HfApi()
    try:
        user = api.whoami()["name"]
    except Exception:  # noqa: BLE001
        sys.exit("Not logged in to Hugging Face. Run `hf auth login` with a write token first.")
    print(f"Logged in as {user}. Deploying {branch} @ {git('rev-parse', '--short', 'HEAD')} to {args.space}")

    api.create_repo(args.space, repo_type="space", space_sdk="docker", private=args.private, exist_ok=True)

    files = tracked_files()
    ops = [CommitOperationAdd(path_in_repo=f, path_or_fileobj=committed(f)) for f in files]
    ops.append(CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=committed(SPACE_README)))
    keep = set(files) | {"README.md", ".gitattributes"}
    ops += [CommitOperationDelete(path_in_repo=f) for f in api.list_repo_files(args.space, repo_type="space") if f not in keep]

    api.create_commit(
        args.space,
        repo_type="space",
        operations=ops,
        commit_message=f"Deploy {branch} @ {git('rev-parse', '--short', 'HEAD')}",
    )
    print(f"Uploaded {len(files) + 1} files.")

    if args.gemini_secret_from_env:
        from voice import config as cfg  # loads .env

        if not cfg.GEMINI_API_KEY:
            print("GEMINI_API_KEY not found in .env; add it in the Space settings instead.")
        else:
            api.add_space_secret(args.space, "GEMINI_API_KEY", cfg.GEMINI_API_KEY)
            print("Stored GEMINI_API_KEY as a Space secret.")

    owner, name = args.space.split("/", 1)
    direct = f"https://{owner}-{name}".lower().replace("_", "-").replace(".", "-") + ".hf.space"
    print(f"\nSpace page : https://huggingface.co/spaces/{args.space}  (Logs tab shows the build)")
    print(f"App URL    : {direct}")
    return 0


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    sys.exit(main())
