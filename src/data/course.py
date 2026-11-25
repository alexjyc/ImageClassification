import csv
from collections import Counter
from collections.abc import Iterable, Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from hashlib import file_digest, sha256
from pathlib import Path, PurePosixPath
from typing import BinaryIO
from zipfile import ZipFile

from PIL import Image


NOVEL_SUPERCLASS_ID = 3
NOVEL_SUBCLASS_ID = 87


@dataclass(frozen=True)
class ImageRecord:
    partition: str
    filename: str
    superclass_index: int | None = None
    subclass_index: int | None = None
    description: str | None = None

    @property
    def image_id(self) -> tuple[str, str]:
        return self.partition, self.filename


@dataclass(frozen=True)
class LabelIndex:
    to_dense: dict[int, int]
    to_official: tuple[int, ...]

    @classmethod
    def from_ids(cls, official_ids: set[int]) -> "LabelIndex":
        ordered = tuple(sorted(official_ids))
        return cls({label: index for index, label in enumerate(ordered)}, ordered)


@dataclass(frozen=True)
class CourseHierarchy:
    superclass_names: dict[int, str]
    subclass_names: dict[int, str]
    parent_by_subclass: dict[int, int]

    @property
    def known_superclass_ids(self) -> tuple[int, ...]:
        return tuple(sorted(self.superclass_names.keys() - {NOVEL_SUPERCLASS_ID}))

    @property
    def known_subclass_ids(self) -> tuple[int, ...]:
        return tuple(sorted(self.parent_by_subclass))

    def dense_indices(
        self, known_superclasses: Iterable[int], known_subclasses: Iterable[int]
    ) -> tuple[LabelIndex, LabelIndex]:
        """Build model indices for a run's retained labels, in official ID order."""
        parents = set(known_superclasses)
        children = set(known_subclasses)
        if not parents.issubset(self.known_superclass_ids):
            raise ValueError("Run labels must be known superclasses")
        if any(self.parent_by_subclass.get(child) not in parents for child in children):
            raise ValueError("Run labels must be known subclasses of retained superclasses")
        return LabelIndex.from_ids(parents), LabelIndex.from_ids(children)


@dataclass(frozen=True)
class _ImageSource:
    archive: ZipFile
    members: dict[str, str]
    extracted_root: Path | None

    def open_image(self, filename: str) -> BinaryIO:
        member = self.members[filename]
        if self.extracted_root is None:
            return self.archive.open(member)
        return (self.extracted_root / member).open("rb")

    def read_rgb(self, filename: str) -> Image.Image:
        with self.open_image(filename) as stream, Image.open(stream) as image:
            return image.convert("RGB")


@dataclass(frozen=True)
class CourseData:
    hierarchy: CourseHierarchy
    train: tuple[ImageRecord, ...]
    test: tuple[ImageRecord, ...]
    _sources: dict[str, _ImageSource]

    def read_image(self, record: ImageRecord) -> Image.Image:
        """Decode the record while the course data context is open."""
        return self._sources[record.partition].read_rgb(record.filename)

    def image_revision(self, records: Iterable[ImageRecord]) -> str:
        """Hash the source JPEG bytes for the supplied records in stable ID order."""
        digest = sha256()
        for record in sorted(records, key=lambda image: image.image_id):
            with self._sources[record.partition].open_image(record.filename) as stream:
                digest.update(file_digest(stream, "sha256").digest())
        return digest.hexdigest()


def _is_jpeg_member(member: str, folder: str) -> bool:
    path = PurePosixPath(member)
    return (
        len(path.parts) > 1
        and path.parts[0] == folder
        and not member.endswith("/")
        and not any(part.startswith(".") for part in path.parts[1:])
        and path.suffix.lower() in (".jpg", ".jpeg")
    )


def _open_source(root: Path, partition: str, stack: ExitStack) -> _ImageSource:
    folder = f"{partition}_images"
    archive = stack.enter_context(ZipFile(root / f"{folder}.zip"))
    members = {}
    for member in archive.namelist():
        if _is_jpeg_member(member, folder):
            filename = PurePosixPath(member).name
            if filename in members:
                raise ValueError(f"Duplicate JPEG filename in {archive.filename}: {filename}")
            members[filename] = member

    extracted = root / folder
    extracted_members = set()
    if extracted.is_dir():
        for path in extracted.rglob("*"):
            member = path.relative_to(root).as_posix()
            if _is_jpeg_member(member, folder) and path.is_file():
                extracted_members.add(member)
    extracted_root = root if extracted_members == set(members.values()) else None
    return _ImageSource(archive, members, extracted_root)


def _read_names(path: Path, novel_id: int) -> dict[int, str]:
    names = {}
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            label = int(row["index"])
            if label in names or not 0 <= label <= novel_id:
                raise ValueError(f"Invalid or duplicate label ID in {path.name}: {label}")
            names[label] = row["class"]
    if names.get(novel_id) != "novel":
        raise ValueError(f"Expected novel label at ID {novel_id} in {path.name}")
    return names


def _read_training(
    root: Path, filenames: set[str]
) -> tuple[CourseHierarchy, tuple[ImageRecord, ...]]:
    parent_names = _read_names(root / "superclass_mapping.csv", NOVEL_SUPERCLASS_ID)
    child_names = _read_names(root / "subclass_mapping.csv", NOVEL_SUBCLASS_ID)
    known_parents = parent_names.keys() - {NOVEL_SUPERCLASS_ID}
    known_children = child_names.keys() - {NOVEL_SUBCLASS_ID}
    records = {}
    parent_by_subclass = {}
    with (root / "train_data.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            filename = row["image"]
            parent, child = int(row["superclass_index"]), int(row["subclass_index"])
            if filename in records:
                raise ValueError(f"Duplicate training image: {filename}")
            if parent not in known_parents:
                raise ValueError(f"Unknown training superclass: {parent}")
            if child not in known_children:
                raise ValueError(f"Unknown training subclass: {child}")
            if parent_by_subclass.setdefault(child, parent) != parent:
                raise ValueError(f"Subclass {child} has multiple superclasses")
            records[filename] = ImageRecord(
                "train", filename, parent, child, row.get("description")
            )

    if records.keys() != filenames:
        missing = len(filenames - records.keys())
        extra = len(records.keys() - filenames)
        raise ValueError(
            f"Training inventory mismatch: {missing} missing labels, {extra} extra labels"
        )
    if (
        parent_by_subclass.keys() != known_children
        or set(parent_by_subclass.values()) != known_parents
    ):
        raise ValueError("Training labels must cover the known classes in both mapping CSVs")
    hierarchy = CourseHierarchy(parent_names, child_names, parent_by_subclass)
    return hierarchy, tuple(records[filename] for filename in sorted(records))


@contextmanager
def open_course_data(root: str | Path, *, include_test: bool = True) -> Iterator[CourseData]:
    """Join the released CSVs and ZIP inventories, with lazy RGB decoding."""
    root = Path(root)
    with ExitStack() as stack:
        sources = {"train": _open_source(root, "train", stack)}
        hierarchy, train = _read_training(root, set(sources["train"].members))
        test = ()
        if include_test:
            sources["test"] = _open_source(root, "test", stack)
            test = tuple(ImageRecord("test", filename) for filename in sorted(sources["test"].members))
        yield CourseData(hierarchy, train, test, sources)


def audit_course_data(root: str | Path) -> dict:
    """Summarize inventories and compare example IDs without reading example labels."""
    root = Path(root)
    with open_course_data(root) as course:
        test_ids = {record.filename for record in course.test}
        with (root / "example_test_predictions.csv").open(encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream)
            example_columns = list(reader.fieldnames or ())
            example_ids = {row["image"] for row in reader}
        subclasses_per_parent = Counter(course.hierarchy.parent_by_subclass.values())
        return {
            "train_images": len(course.train),
            "test_images": len(course.test),
            "known_superclasses": len(course.hierarchy.known_superclass_ids),
            "known_subclasses": len(course.hierarchy.known_subclass_ids),
            "subclasses_per_superclass": dict(sorted(subclasses_per_parent.items())),
            "example_columns": example_columns,
            "example_extra_ids": len(example_ids - test_ids),
            "example_missing_ids": len(test_ids - example_ids),
        }
