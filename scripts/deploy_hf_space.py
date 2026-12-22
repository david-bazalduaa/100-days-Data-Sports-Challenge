"""Stage and deploy the lean FastAPI container bundle to Hugging Face Spaces (Docker SDK).

Usage:
    # Preview staged runtime bundle locally without network access or token
    python scripts/deploy_hf_space.py --dry-run

    # Deploy to Hugging Face Spaces using HF_TOKEN from the environment
    python scripts/deploy_hf_space.py --repo-id DavidBazaldua/sports-analytics-api
"""

from __future__ import annotations

import argparse
import os
import shutil
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REPO_ID = "DavidBazaldua/sports-analytics-api"

IGNORE_PATTERNS = shutil.ignore_patterns(
    "__pycache__",
    "*.pyc",
    "*.pyo",
    ".pytest_cache",
    ".DS_Store",
)

DIRECTORY_COPIES: tuple[tuple[str, str], ...] = (
    ("api", "api"),
    ("src/models", "src/models"),
    ("src/validation", "src/validation"),
    ("models", "models"),
)

FILE_COPIES: tuple[tuple[str, str], ...] = (
    ("deploy/huggingface/README.md", "README.md"),
    ("api/Dockerfile", "Dockerfile"),
    (".dockerignore", ".dockerignore"),
    ("src/__init__.py", "src/__init__.py"),
    (
        "data/processed/football/player_per90_metrics.parquet",
        "data/processed/football/player_per90_metrics.parquet",
    ),
)


def stage_deployment_bundle(
    stage_dir: Path, repo_root: Path = REPO_ROOT
) -> list[dict[str, object]]:
    """Copy only production runtime files into a clean staging directory for HF Spaces."""
    for src_rel, dst_rel in DIRECTORY_COPIES:
        src_path = repo_root / src_rel
        if not src_path.exists():
            raise FileNotFoundError(f"Required runtime directory missing: {src_path}")
        shutil.copytree(src_path, stage_dir / dst_rel, ignore=IGNORE_PATTERNS)

    for src_rel, dst_rel in FILE_COPIES:
        src_path = repo_root / src_rel
        if not src_path.exists():
            raise FileNotFoundError(f"Required runtime file missing: {src_path}")
        dst_path = stage_dir / dst_rel
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_path, dst_path)

    manifest: list[dict[str, object]] = []
    for file_path in sorted(p for p in stage_dir.rglob("*") if p.is_file()):
        manifest.append(
            {
                "path": file_path.relative_to(stage_dir).as_posix(),
                "size_kb": round(file_path.stat().st_size / 1024.0, 2),
            }
        )
    return manifest


def space_public_url(repo_id: str) -> str:
    """Derive the canonical public HTTPS subdomain for a Hugging Face Space."""
    owner, space_name = repo_id.split("/", maxsplit=1)
    slug = f"{owner}-{space_name}".lower().replace("_", "-")
    return f"https://{slug}.hf.space"


def deploy_to_huggingface(
    repo_id: str = DEFAULT_REPO_ID,
    *,
    dry_run: bool = False,
    private: bool = False,
    commit_message: str = "Deploy Unified Sports Analytics FastAPI container",
) -> dict[str, object]:
    """Stage the minimal container bundle and optionally upload it to Hugging Face Spaces."""
    with tempfile.TemporaryDirectory(prefix="hf_space_stage_") as tmp_dir:
        stage_dir = Path(tmp_dir)
        manifest = stage_deployment_bundle(stage_dir)
        total_mb = round(sum(float(item["size_kb"]) for item in manifest) / 1024.0, 3)

        summary: dict[str, object] = {
            "repo_id": repo_id,
            "file_count": len(manifest),
            "total_mb": total_mb,
            "has_root_dockerfile": (stage_dir / "Dockerfile").exists(),
            "has_space_readme": (stage_dir / "README.md").exists(),
            "space_page_url": f"https://huggingface.co/spaces/{repo_id}",
            "api_base_url": space_public_url(repo_id),
            "dry_run": dry_run,
        }

        if dry_run:
            return summary

        token = os.getenv("HF_TOKEN", "").strip()
        if not token:
            raise RuntimeError(
                "Missing HF_TOKEN environment variable. Export a Hugging Face Write token "
                "before deploying (never hardcode tokens in code or notebooks)."
            )

        from huggingface_hub import HfApi

        api = HfApi(token=token)
        api.create_repo(
            repo_id=repo_id,
            repo_type="space",
            space_sdk="docker",
            private=private,
            exist_ok=True,
        )
        commit_info = api.upload_folder(
            folder_path=str(stage_dir),
            repo_id=repo_id,
            repo_type="space",
            commit_message=commit_message,
            delete_patterns=["*"],
        )
        summary["commit_url"] = getattr(commit_info, "commit_url", None)
        return summary


def main() -> None:
    """Parse CLI arguments and run either a local staging audit or live Space upload."""
    parser = argparse.ArgumentParser(
        description="Deploy the Unified Sports Analytics FastAPI service to Hugging Face Spaces."
    )
    parser.add_argument(
        "--repo-id",
        default=DEFAULT_REPO_ID,
        help=f"Target Hugging Face Space repository ID (default: {DEFAULT_REPO_ID}).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Stage and validate the minimal runtime bundle locally without uploading.",
    )
    parser.add_argument(
        "--private",
        action="store_true",
        help="Create the Space as private (default: public).",
    )
    args = parser.parse_args()

    result = deploy_to_huggingface(
        repo_id=args.repo_id,
        dry_run=args.dry_run,
        private=args.private,
    )
    mode = "DRY RUN" if args.dry_run else "DEPLOYED"
    print(f"[{mode}] Space: {result['repo_id']}")
    print(f"Staged files: {result['file_count']} ({result['total_mb']} MB)")
    print(f"Space page : {result['space_page_url']}")
    print(f"API base   : {result['api_base_url']}")
    print(f"Swagger UI : {result['api_base_url']}/docs")
    if result.get("commit_url"):
        print(f"Commit URL : {result['commit_url']}")


if __name__ == "__main__":
    main()
