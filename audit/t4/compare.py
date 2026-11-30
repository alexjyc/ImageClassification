import csv
import gzip
import hashlib
import json
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import numpy as np
import torch


def read_probabilities(path, expected_ids):
    with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        assert reader.fieldnames == ["image", "superclass_probabilities", "subclass_probabilities"]
        rows = list(reader)
    assert [row["image"] for row in rows] == expected_ids
    for field, width in [("superclass_probabilities", 4), ("subclass_probabilities", 88)]:
        matrix = np.array([json.loads(row[field]) for row in rows], dtype=np.float64)
        assert matrix.shape == (11180, width)
        assert np.isfinite(matrix).all() and np.all((0 <= matrix) & (matrix <= 1))
        np.testing.assert_allclose(matrix.sum(axis=1), 1, atol=1e-6, rtol=0)
        yield matrix


def hard_predictions(path, expected_ids):
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        assert reader.fieldnames == ["image", "superclass_index", "subclass_index"]
        rows = list(reader)
    assert [row["image"] for row in rows] == expected_ids
    return [(int(row["superclass_index"]), int(row["subclass_index"])) for row in rows]


frozen = Path("frozen/results/course/competition")
cold = Path("cold/results/course/competition")
with ZipFile("cold/data/test_images.zip") as archive:
    all_ids = sorted(PurePosixPath(name).name for name in archive.namelist()
                     if name.startswith("test_images/") and name.endswith(".jpg"))
assert len(set(all_ids)) == len(all_ids) == 11180
for path in (frozen, cold):
    for filename in ("predictions.csv", "probabilities.csv.gz", "thresholds.json", "model_selection.json", "checkpoint.pt", "run_metadata.json"):
        with (path / filename).open("rb") as stream:
            print(f"{path.parts[0]} {filename} SHA-256 {hashlib.file_digest(stream, 'sha256').hexdigest()}")
    with gzip.open(path / "probabilities.csv.gz", "rb") as stream:
        print(f"{path.parts[0]} probabilities.csv SHA-256 {hashlib.file_digest(stream, 'sha256').hexdigest()}")
assert (cold / "model_selection.json").read_bytes() == (frozen / "model_selection.json").read_bytes()
print("Model selection evidence is byte-identical")
cold_metadata = json.loads((cold / "run_metadata.json").read_text())
frozen_metadata = json.loads((frozen / "run_metadata.json").read_text())
measurement_fields = {"runtime_seconds", "peak_cuda_allocated_bytes", "peak_cuda_reserved_bytes", "driver"}
for key in cold_metadata.keys() & frozen_metadata.keys() - measurement_fields:
    assert cold_metadata[key] == frozen_metadata[key], f"{key} differed in run metadata"
print(f"Metadata keys added since frozen run {sorted(cold_metadata.keys() - frozen_metadata.keys())}")
print(f"Metadata keys absent since frozen run {sorted(frozen_metadata.keys() - cold_metadata.keys())}")
assert cold_metadata["evaluation_scope"] == "local_project" and cold_metadata["archive_metrics"] is None
print(f"Cold metadata {json.dumps(cold_metadata, sort_keys=True)}")
frozen_features = {}
manifest = json.loads((cold / cold_metadata["manifest"]).read_text())
for row in manifest["rows"]:
    frozen_features.setdefault(row["role"], []).append(tuple(row["image_id"]))
observed_roles = set()
for cache in sorted((cold / "features").glob("*.pt")):
    file = torch.load(cache, map_location="cpu", weights_only=True)
    shape = tuple(file["embeddings"].shape)
    assert file["embeddings"].dtype == torch.float32 and torch.isfinite(file["embeddings"]).all()
    assert shape == (len(file["image_ids"]), 768)
    matches = [role for role, ids in frozen_features.items() if tuple(ids) == file["image_ids"]]
    assert len(matches) == 1 and matches[0] not in observed_roles
    observed_roles.add(matches[0])
    print(f"Fresh {matches[0]} feature cache {cache.name} has shape {shape} and exact manifest IDs")
assert observed_roles == {"fit", "known_val", "test"}

before, after = [hard_predictions(path / "predictions.csv", all_ids) for path in (frozen, cold)]
mismatches = [(name, old, new) for name, old, new in zip(all_ids, before, after, strict=True) if old != new]
print(f"Exact hard-label agreement on {len(all_ids)-len(mismatches):,}/{len(all_ids):,} JPEGs")
if mismatches:
    print(f"Hard mismatches (first 30) {mismatches[:30]}")
probs_drift = []
for level, old, new in zip(
    ("superclass", "subclass"), read_probabilities(frozen / "probabilities.csv.gz", all_ids),
    read_probabilities(cold / "probabilities.csv.gz", all_ids), strict=True,
):
    delta = np.abs(old - new)
    probs_drift.append(delta.max())
    print(f"{level} compared {delta.size:,} ordered probability values, max abs {delta.max():.10g}, "
          f"mean abs {delta.mean():.10g}, exact scalars {np.count_nonzero(delta == 0):,}/{delta.size:,}, "
          f"tolerance 2e-5")
threshold_data = [json.loads((path / "thresholds.json").read_text()) for path in (frozen, cold)]
for level, atol in (("parent", 2e-6), ("child", 2e-5)):
    old, new = [table[level] for table in threshold_data]
    assert new["support"] == old["support"] == 606
    assert new["validation_acceptance"] == old["validation_acceptance"]
    drift = abs(old["value"] - new["value"])
    print(f"{level} validation cutoff frozen {old['value']:.12g}, fresh {new['value']:.12g}, abs drift {drift:.10g}, tolerance {atol:g}")
    assert drift <= atol
assert not mismatches and max(probs_drift) <= 2e-5
print("Cold production rerun matched every hard label and probability vector within tolerance")
