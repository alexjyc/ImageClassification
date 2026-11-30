"""Verify the raw course release and saved manifests independently of src."""

import csv
import json
from collections import Counter, defaultdict
from hashlib import sha256
from io import BytesIO
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

from PIL import Image


SEED = 4776
PARENTS = (0, 1, 2)
CHILDREN = tuple(range(87))
LABEL_COLUMNS = ("image", "superclass_index", "subclass_index")
RESEARCH_COUNTS = {
    "research-child-0": (4672, 558, 558, 500, 0),
    "research-child-1": (4754, 568, 568, 398, 0),
    "research-child-2": (4754, 567, 567, 400, 0),
    "research-parent-0": (3352, 393, 393, 300, 1850),
    "research-parent-1": (3058, 372, 372, 402, 2084),
    "research-parent-2": (2934, 351, 351, 298, 2354),
}
PROXY_COUNTS = ((129, 10, 67), (125, 8, 67), (117, 9, 74))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def _read_csv(path, columns):
    with path.open(encoding="utf-8", newline="") as stream:
        rows = csv.DictReader(stream)
        require(rows.fieldnames == list(columns), f"{path.name} column mismatch")
        for row in rows:
            require(None not in row and None not in row.values(), f"{path.name} malformed row")
            yield row


def _archive(data, partition, count):
    folder = f"{partition}_images"
    extracted = data / folder
    files, jpeg_hashes, pixel_hashes = set(), {}, set()
    with ZipFile(data / f"{folder}.zip") as archive:
        for member in archive.infolist():
            path = PurePosixPath(member.filename)
            if not path.parts or path.parts[0] != folder or member.is_dir():
                continue
            if path.suffix.lower() not in (".jpg", ".jpeg"):
                continue
            if any(part.startswith(".") for part in path.parts[1:]):
                continue
            filename = path.name
            require(filename not in jpeg_hashes, f"{folder} duplicate ID {filename}")
            content = archive.read(member)
            digest = sha256(content).digest()
            with Image.open(BytesIO(content)) as image:
                require(
                    (image.format, image.mode, image.size) == ("JPEG", "RGB", (64, 64)),
                    f"{member.filename} expected a 64×64 RGB JPEG",
                )
                pixel_digest = sha256(image.convert("RGB").tobytes()).digest()
            require(pixel_digest not in pixel_hashes, f"{folder} duplicate pixels at {filename}")
            pixel_hashes.add(pixel_digest)
            jpeg_hashes[filename] = digest
            files.add(path.as_posix())
            if extracted.is_dir():
                require(
                    (data / path).read_bytes() == content,
                    f"Extracted JPEG differs from archive at {member.filename}",
                )
    require(jpeg_hashes.keys() == {f"{index}.jpg" for index in range(count)},
            f"{folder} release ID range mismatch")
    if extracted.is_dir():
        extracted_jpegs = {
            path.relative_to(data).as_posix()
            for path in extracted.rglob("*")
            if path.is_file() and path.suffix.lower() in (".jpg", ".jpeg")
            and not any(part.startswith(".") for part in path.relative_to(extracted).parts)
        }
        require(extracted_jpegs == files, f"{folder} extracted inventory mismatch")
    revision = sha256(b"".join(jpeg_hashes[name] for name in sorted(jpeg_hashes))).hexdigest()
    parity = "byte-identical extracted copies" if extracted.is_dir() else "ZIP storage only"
    print(f"  {partition} has {count:,} decoded 64×64 RGB JPEGs, {parity}, revision {revision}")
    return jpeg_hashes, pixel_hashes, f"course-{partition}:{revision}"


def _label_names(path, novel_id):
    rows = list(_read_csv(path, ("index", "class")))
    names = {int(row["index"]): row["class"] for row in rows}
    require(len(rows) == novel_id + 1 and names.keys() == set(range(novel_id + 1)),
            f"{path.name} expected unique official IDs")
    require(all(names.values()) and names[novel_id] == "novel", f"{path.name} invalid named labels")
    return names


def _labels(data, train_ids, test_ids):
    parents = _label_names(data / "superclass_mapping.csv", 3)
    _label_names(data / "subclass_mapping.csv", 87)
    require(parents == {0: "bird", 1: "dog", 2: "reptile", 3: "novel"}, "Superclass mapping differs")

    labels, parent_of = {}, {}
    for row in _read_csv(data / "train_data.csv", (*LABEL_COLUMNS, "description")):
        filename = row["image"]
        parent, child = int(row["superclass_index"]), int(row["subclass_index"])
        require(filename not in labels, f"Duplicate training label for {filename}")
        require(parent in PARENTS and child in CHILDREN, f"Invalid labels for {filename}")
        require(parent_of.setdefault(child, parent) == parent, f"Ambiguous parent of child {child}")
        labels[filename] = parent, child
    require(labels.keys() == train_ids, "Training JPEGs and label IDs differ")
    require(parent_of.keys() == set(CHILDREN) and Counter(parent_of.values()) == dict.fromkeys(PARENTS, 29),
            "Expected 29 subclasses per superclass")

    example_ids = [row["image"] for row in _read_csv(data / "example_test_predictions.csv", LABEL_COLUMNS)]
    require(example_ids == [f"{index}.jpg" for index in range(12377)],
            "Example CSV release IDs or numeric order differ")
    require(test_ids <= set(example_ids) and len(set(example_ids) - test_ids) == 1197,
            "Example CSV and archive ID counts differ")
    filtered = [name for name in example_ids if name in test_ids]
    require(filtered != sorted(test_ids), "Example order should differ from manifest order")
    print("  Labels cover 87 subclasses, 29 each under bird, dog, and reptile")
    print("  The example CSV has 12,377 unique numeric-order IDs, 1,197 extra, zero missing")
    print("  The test manifest uses lexicographic order. The audit reads only example IDs.")
    return labels, parent_of


def _rank(value):
    return sha256(value.encode("utf-8")).hexdigest()


def _row(partition, filename, role, labels, cohort=None):
    parent, child = labels
    return {
        "image_id": [partition, filename],
        "role": role,
        "cohort": cohort,
        "superclass_index": parent,
        "subclass_index": child,
    }


def _build_manifest(profile, index, parents, children, labels, image_pools, test_ids):
    rows = []
    for filename, (parent, child) in labels.items():
        pool, rank = image_pools[filename]
        if profile == "competition":
            role = "known_val" if pool == "known_val" else "fit"
            rows.append(_row("train", filename, role, (parent, child)))
            continue
        cohort = "C" if parent not in parents else "B" if child not in children else "A"
        if pool == "eval" or (cohort != "A" and profile != "competition-dev"):
            if profile == "competition-dev" and (rank + child) % 3 != index:
                continue
            rows.append(_row("train", filename, "eval", (parent, child), cohort))
        elif cohort == "A":
            rows.append(_row("train", filename, pool, (parent, child)))
    if profile == "competition":
        rows.extend(_row("test", filename, "test", (None, None)) for filename in test_ids)
    return {
        "profile": profile,
        "split_index": index,
        "split_seed": SEED,
        "known_superclass_ids": list(parents),
        "known_subclass_ids": list(children),
        "rows": sorted(rows, key=lambda row: row["image_id"]),
    }


def _check_manifest(path, expected, identity):
    with path.open(encoding="utf-8") as stream:
        actual = json.load(stream)
    require(actual.pop("identity", None) == identity, f"{path.name} has the wrong identity")
    rows = actual.pop("rows")
    require(actual == {key: value for key, value in expected.items() if key != "rows"},
            f"{path.name} hierarchy or split metadata differ")
    require(len(rows) == len(expected["rows"]), f"{path.name} row count differs")
    for row, reference in zip(rows, expected["rows"], strict=True):
        require(row == reference, f"{path.name} row differs for {reference['image_id']}")
    canonical = json.dumps({**actual, "rows": rows}, sort_keys=True, separators=(",", ":"))
    require(_rank(canonical) == identity, f"{path.name} payload hash differs")


def _manifests(results, labels, parent_of, test_ids):
    by_child = defaultdict(list)
    for filename, (_, child) in labels.items():
        by_child[child].append(filename)
    image_pools = {}
    for filenames in by_child.values():
        ordered = sorted(filenames, key=lambda name: (_rank(f"{SEED}:course:train:{name}"), name))
        size = len(ordered) // 10
        image_pools.update((name, ("known_val", None)) for name in ordered[:size])
        image_pools.update((name, ("eval", rank)) for rank, name in enumerate(ordered[size:2 * size]))
        image_pools.update((name, ("fit", None)) for name in ordered[2 * size:])

    held_out = [set() for _ in PARENTS]
    for parent in PARENTS:
        ordered = sorted(
            (child for child in CHILDREN if parent_of[child] == parent),
            key=lambda child: (_rank(f"{SEED}:{parent}:{child}"), child),
        )
        for index in PARENTS:
            held_out[index].update(ordered[2 * index:2 * index + 2])
    require(held_out == [{75, 30, 79, 9, 50, 63}, {14, 26, 77, 49, 34, 76}, {16, 24, 12, 7, 3, 33}],
            "Child holdout IDs differ from the documented release")

    profiles = ("research-child", "research-parent", "competition-dev")
    runs = [(profile, index) for profile in profiles for index in PARENTS] + [("competition", None)]
    paths, proxy_ids, proxy_leaves, proxy_support = set(), set(), set(), Counter()
    for profile, index in runs:
        name = profile if index is None else f"{profile}-{index}"
        parents = tuple(parent for parent in PARENTS if profile == "research-child" or parent != index)
        exclusions = set() if index is None else held_out[0 if profile == "research-parent" else index]
        children = tuple(child for child in CHILDREN if parent_of[child] in parents and child not in exclusions)
        expected = _build_manifest(profile, index, parents, children, labels, image_pools, test_ids)
        identity = _rank(json.dumps(expected, sort_keys=True, separators=(",", ":")))
        filename = f"{name}-{identity}.json"
        paths.add(filename)
        _check_manifest(results / "manifests" / filename, expected, identity)
        run_dir = results / profile
        if profile.startswith("research"):
            run_dir /= name
        _check_manifest(run_dir / "manifests" / filename, expected, identity)

        rows = expected["rows"]
        counts = Counter(row["cohort"] or row["role"] for row in rows)
        require(len({tuple(row["image_id"]) for row in rows}) == len(rows), f"{name} repeated image")
        for role in ("fit", "known_val"):
            eligible = [row for row in rows if row["role"] == role]
            require({row["subclass_index"] for row in eligible} == set(children)
                    and {row["superclass_index"] for row in eligible} == set(parents),
                    f"{name} {role} hierarchy leakage or missing support")
        if name in RESEARCH_COUNTS:
            require(tuple(counts[role] for role in ("fit", "known_val", "A", "B", "C")) == RESEARCH_COUNTS[name],
                    f"{name} published counts differ")
        elif profile == "competition-dev":
            require(tuple(counts[cohort] for cohort in "ABC") == PROXY_COUNTS[index],
                    f"{name} published counts differ")
            eval_rows = [row for row in rows if row["role"] == "eval"]
            ids = {row["image_id"][1] for row in eval_rows}
            leaves = {row["subclass_index"] for row in eval_rows if row["cohort"] == "B"}
            require(proxy_ids.isdisjoint(ids) and proxy_leaves.isdisjoint(leaves),
                    f"{name} repeats proxy score images or B-positive subclasses")
            proxy_ids.update(ids)
            proxy_leaves.update(leaves)
            proxy_support.update(
                (row["superclass_index"], row["cohort"]) for row in eval_rows if row["cohort"] != "C"
            )
        else:
            require(counts == {"fit": 5682, "known_val": 606, "test": 11180},
                    f"{name} published counts differ")
        summary = ", ".join(f"{key}={counts[key]:,}" for key in ("fit", "known_val", "A", "B", "C", "test")
                            if counts[key])
        print(f"  {name} has {summary}, hash {identity}")

    require({path.name for path in (results / "manifests").glob("*.json")} == paths,
            "Central manifest inventory differs from the ten reconstructed manifests")
    require(proxy_ids == {name for name, (pool, _) in image_pools.items() if pool == "eval"},
            "Proxy score images do not partition the labeled evaluation pool")
    require(proxy_support == {(0, "A"): 111, (0, "B"): 7, (1, "A"): 120, (1, "B"): 7,
                              (2, "A"): 140, (2, "B"): 13}, "Pooled proxy support differs")
    print(f"  Proxy folds partition {len(proxy_ids)} score images with {len(proxy_leaves)} disjoint B subclasses")
    print("  Pooled A/B support is 111/7 for bird, 120/7 for dog, and 140/13 for reptile")


def audit_data(root: Path) -> None:
    """Raise on any raw release or manifest mismatch."""
    print("Raw release and manifests")
    data = root / "data"
    train, train_pixels, train_revision = _archive(data, "train", 6288)
    test, test_pixels, test_revision = _archive(data, "test", 11180)
    overlap = train.keys() & test.keys()
    require(len(overlap) == 6288, "Expected every train basename to recur in test")
    require(set(train.values()).isdisjoint(test.values()) and train_pixels.isdisjoint(test_pixels),
            "Train and test contain identical JPEG bytes or decoded RGB pixels")
    print(f"  Train/test share {len(overlap):,} basenames, with distinct JPEG bytes and decoded pixels")
    labels, parent_of = _labels(data, train.keys(), test.keys())
    results = root / "results" / "course"
    _manifests(results, labels, parent_of, test.keys())
    for profile in ("research-child", "research-parent", "competition-dev", "competition"):
        with (results / profile / "run_metadata.json").open(encoding="utf-8") as stream:
            metadata = json.load(stream)
        require(metadata["dataset_revision"] == train_revision, f"{profile} train revision differs")
        if profile == "competition":
            require(metadata["test_revision"] == test_revision, "Competition test revision differs")
    print("  All four full-run records match the raw dataset revisions")
