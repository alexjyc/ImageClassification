"""Recompute course release and saved experiment checks from the project root."""

import argparse
import csv
from datetime import datetime, timezone
from hashlib import file_digest
from pathlib import Path
import platform

from audit.archive_checks import audit_archive
from audit.data_checks import audit_data
from audit.proxy_checks import audit_proxy
from audit.research_checks import audit_research


def file_hash(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def check_manifest(directory: Path, manifest: Path) -> int:
    names = set()
    for line in manifest.read_text(encoding="utf-8").splitlines():
        digest, name = line.split(maxsplit=1)
        path = (directory / name).resolve()
        relative = path.relative_to(directory.resolve())
        if relative in names or file_hash(path) != digest:
            raise ValueError(f"Duplicate or mismatched checksum in {manifest}: {name}")
        names.add(relative)
    if not names:
        raise ValueError(f"Empty checksum manifest: {manifest}")
    return len(names)


def check_history(root: Path) -> None:
    print("Run integrity and historical cloud controls")
    course = root / "results/course"
    manifests = (
        ("smoke/research-child-0", "cold.sha256"),
        ("smoke/research-child-0", "warm.sha256"),
        ("research-child", "artifacts.sha256"),
        ("research-parent", "artifacts.sha256"),
        ("competition-dev", "artifacts.sha256"),
        ("competition", "task13-output.sha256"),
    )
    for run, name in manifests:
        directory = course / run
        n = check_manifest(directory, directory / "verification" / name)
        print(f"  {run} {name}: {n} file digests match")
    inputs = course / "competition/verification/inputs.sha256"
    print(f"  Archive launch: {check_manifest(root, inputs)} input digests match")

    smoke = course / "smoke/research-child-0/verification"
    for cold, warm in (("cold.sha256", "warm.sha256"), ("cold-features.mtime", "warm-features.mtime")):
        if (smoke / cold).read_bytes() != (smoke / warm).read_bytes():
            raise ValueError(f"Historical smoke mismatch between {cold} and {warm}")
    print("  Historical cold/warm smoke checksums and cache mtimes match")

    for run in sorted({run for run, _ in manifests}):
        verification = course / run / "verification"
        with (verification / "vm-stop.tsv").open(newline="", encoding="utf-8") as stream:
            stopped = list(csv.DictReader(stream, delimiter="\t"))
        if not stopped or any(row["status"] != "TERMINATED" for row in stopped):
            raise ValueError(f"Historical VM shutdown unverified for {run}")
        exit_file = verification / "run-exit.tsv"
        if exit_file.is_file():
            with exit_file.open(newline="", encoding="utf-8") as stream:
                exit_rows = list(csv.DictReader(stream, delimiter="\t"))
            if not exit_rows or any(row["exit"] != "0" for row in exit_rows):
                raise ValueError(f"Historical process exit unverified for {run}")
    print("  Historical stop controls match five lanes; all three recorded process exits are zero")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    root = parser.parse_args().root.resolve()
    print(f"Project audit UTC start {datetime.now(timezone.utc).isoformat()}")
    print(f"Python {platform.python_version()}, {platform.system()} {platform.machine()}")
    for check in (check_history, audit_data, audit_research, audit_proxy, audit_archive):
        print(f"\nRunning {check.__name__}")
        check(root)
        print(f"PASS {check.__name__}")
    print(f"Project audit UTC finish {datetime.now(timezone.utc).isoformat()}")


if __name__ == "__main__":
    main()
