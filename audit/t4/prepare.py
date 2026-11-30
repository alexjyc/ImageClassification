"""Package the working tree and frozen evidence for the two cold T4 checks."""

import argparse
from hashlib import file_digest
from pathlib import Path
from shutil import copy2
from tarfile import open as tar_open
from tempfile import TemporaryDirectory


def prepare(root: Path, output: Path) -> None:
    """Write a bundle with local checksums for the copy of the raw data already on the VM."""
    code = sorted((root / "src").rglob("*.py")) + [
        root / "audit/archive_checks.py",
        *sorted((root / "configs").glob("*.yaml")),
        root / "pyproject.toml",
        root / "uv.lock",
    ]
    results = root / "results/course"
    evidence = [
        results / profile / filename
        for profile, files in {
            "research-child": ("results.csv", "run_metadata.json", "resolved_config.yaml"),
            "research-parent": ("results.csv", "run_metadata.json", "resolved_config.yaml"),
            "competition-dev": (
                "composed_probabilities.csv.gz", "calibrators.json", "run_metadata.json", "resolved_config.yaml",
            ),
        }.items()
        for filename in files
    ]
    competition = results / "competition"
    frozen = [
        competition / name
        for name in (
            "checkpoint.pt", "model_selection.json", "predictions.csv",
            "probabilities.csv.gz", "run_metadata.json", "thresholds.json",
        )
    ]
    frozen.extend(sorted((competition / "manifests").glob("*.json")))
    raw_data = [root / "data" / name for name in (
        "train_images.zip", "test_images.zip", "train_data.csv", "subclass_mapping.csv",
        "superclass_mapping.csv", "example_test_predictions.csv",
    )]
    scripts = Path(__file__).resolve().parent
    with TemporaryDirectory(prefix="nndl-t4-bundle-") as temporary, tar_open(output, "x:gz") as bundle:
        stage = Path(temporary)
        for label, files in (("source", code), ("evidence", evidence), ("frozen", frozen), ("data", raw_data)):
            with (stage / f"{label}.sha256").open("w", encoding="utf-8") as manifest:
                for source in files:
                    relative = source.relative_to(root)
                    with source.open("rb") as stream:
                        digest = file_digest(stream, "sha256").hexdigest()
                    print(f"{digest}  {relative.as_posix()}", file=manifest)
                    if label != "data":
                        target = stage / relative
                        target.parent.mkdir(parents=True, exist_ok=True)
                        copy2(source, target)
        bundle.add(stage, arcname="stage")
        for script in ("launch.sh", "compare.py"):
            bundle.add(scripts / script, arcname=script)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Path for a new transfer tarball")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    args = parser.parse_args()
    prepare(args.root.resolve(), args.output)
