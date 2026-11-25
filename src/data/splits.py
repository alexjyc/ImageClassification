import json
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Literal

from src.data.course import CourseData, CourseHierarchy, ImageRecord


@dataclass(frozen=True)
class SplitRow:
    image: ImageRecord
    role: Literal["fit", "known_val", "eval", "test"]
    cohort: Literal["A", "B", "C"] | None = None


@dataclass(frozen=True)
class SplitManifest:
    profile: str
    split_index: int | None
    split_seed: int
    known_superclass_ids: tuple[int, ...]
    known_subclass_ids: tuple[int, ...]
    rows: tuple[SplitRow, ...]
    identity: str = field(init=False)

    def __post_init__(self) -> None:
        ordered_rows = tuple(sorted(self.rows, key=lambda row: row.image.image_id))
        object.__setattr__(self, "rows", ordered_rows)
        payload = json.dumps(self._payload(), sort_keys=True, separators=(",", ":"))
        object.__setattr__(self, "identity", sha256(payload.encode("utf-8")).hexdigest())

    @property
    def name(self) -> str:
        if self.split_index is None:
            return self.profile
        return f"{self.profile}-{self.split_index}"

    def _payload(self) -> dict:
        return {
            "profile": self.profile,
            "split_index": self.split_index,
            "split_seed": self.split_seed,
            "known_superclass_ids": self.known_superclass_ids,
            "known_subclass_ids": self.known_subclass_ids,
            "rows": [
                {
                    "image_id": row.image.image_id,
                    "role": row.role,
                    "cohort": row.cohort,
                    "superclass_index": row.image.superclass_index,
                    "subclass_index": row.image.subclass_index,
                }
                for row in self.rows
            ],
        }

    def write(self, directory: str | Path) -> Path:
        """Write the manifest under its content hash for reuse across runs."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{self.name}-{self.identity}.json"
        payload = {**self._payload(), "identity": self.identity}
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=directory, delete_on_close=False
        ) as stream:
            json.dump(payload, stream, sort_keys=True, separators=(",", ":"))
            stream.write("\n")
            stream.close()
            Path(stream.name).replace(path)
        return path


@dataclass(frozen=True)
class _ImagePools:
    fit: list[ImageRecord]
    known_val: list[ImageRecord]
    evaluation: list[ImageRecord]


def _digest(text: str) -> bytes:
    return sha256(text.encode("utf-8")).digest()


def _image_pools(train: tuple[ImageRecord, ...], seed: int) -> dict[int, _ImagePools]:
    by_child = defaultdict(list)
    for image in train:
        by_child[image.subclass_index].append(image)

    pools = {}
    for child, images in by_child.items():
        images.sort(
            key=lambda image: (_digest(f"{seed}:course:train:{image.filename}"), image.filename)
        )
        n = len(images) // 10
        pools[child] = _ImagePools(images[2 * n :], images[:n], images[n : 2 * n])
    return pools


def _leaf_holdouts(hierarchy: CourseHierarchy, seed: int) -> tuple[set[int], ...]:
    holdouts = [set(), set(), set()]
    for parent in hierarchy.known_superclass_ids:
        leaves = sorted(
            (child for child, owner in hierarchy.parent_by_subclass.items() if owner == parent),
            key=lambda child: (_digest(f"{seed}:{parent}:{child}"), child),
        )
        for index, holdout in enumerate(holdouts):
            holdout.update(leaves[2 * index : 2 * index + 2])
    return tuple(holdouts)


def _holdout_rows(
    pools: dict[int, _ImagePools],
    hierarchy: CourseHierarchy,
    known_parents: tuple[int, ...],
    known_children: tuple[int, ...],
    proxy_fold: int | None,
) -> Iterator[SplitRow]:
    for child, pool in pools.items():
        if child in known_children:
            cohort = "A"
            yield from (SplitRow(image, "fit") for image in pool.fit)
            yield from (SplitRow(image, "known_val") for image in pool.known_val)
        elif hierarchy.parent_by_subclass[child] in known_parents:
            cohort = "B"
        else:
            cohort = "C"

        if proxy_fold is not None:
            evaluation = (
                image for rank, image in enumerate(pool.evaluation)
                if (rank + child) % 3 == proxy_fold
            )
        elif cohort == "A":
            evaluation = pool.evaluation
        else:
            evaluation = pool.fit + pool.known_val + pool.evaluation
        yield from (SplitRow(image, "eval", cohort) for image in evaluation)


def build_course_splits(course: CourseData, *, split_seed: int) -> tuple[SplitManifest, ...]:
    """Materialize the three child splits, parent rotations, proxy folds, and final fit."""
    hierarchy = course.hierarchy
    parents = hierarchy.known_superclass_ids
    children = hierarchy.known_subclass_ids
    pools = _image_pools(course.train, split_seed)
    holdouts = _leaf_holdouts(hierarchy, split_seed)

    manifests = []
    for profile in ("research-child", "research-parent", "competition-dev"):
        for index in range(3):
            if profile == "research-child":
                known_parents = parents
                held_out_leaves = holdouts[index]
            else:
                known_parents = tuple(parent for parent in parents if parent != index)
                held_out_leaves = holdouts[0 if profile == "research-parent" else index]
            known_children = tuple(
                child for child in children
                if hierarchy.parent_by_subclass[child] in known_parents
                and child not in held_out_leaves
            )
            rows = _holdout_rows(
                pools,
                hierarchy,
                known_parents,
                known_children,
                index if profile == "competition-dev" else None,
            )
            manifests.append(
                SplitManifest(profile, index, split_seed, known_parents, known_children, tuple(rows))
            )

    final_rows = []
    for pool in pools.values():
        final_rows.extend(SplitRow(image, "fit") for image in pool.fit + pool.evaluation)
        final_rows.extend(SplitRow(image, "known_val") for image in pool.known_val)
    final_rows.extend(SplitRow(image, "test") for image in course.test)
    manifests.append(SplitManifest("competition", None, split_seed, parents, children, tuple(final_rows)))
    return tuple(manifests)
