from dataclasses import dataclass

from PIL import Image

from src.data.course import NOVEL_SUBCLASS_ID, NOVEL_SUPERCLASS_ID, CourseHierarchy, ImageRecord
from src.data.splits import SplitManifest, SplitRow


@dataclass(frozen=True)
class MockCourse:
    hierarchy: CourseHierarchy
    manifest: SplitManifest
    _images: dict[tuple[str, str], Image.Image]

    def read_image(self, record: ImageRecord) -> Image.Image:
        return self._images[record.image_id].copy()


def build_mock_course(split_seed: int) -> MockCourse:
    """Build fixed, labeled RGB samples for the CPU pipeline."""
    known_parents = (0, 2)
    known_children = (4, 16, 33, 56)
    hierarchy = CourseHierarchy(
        {0: "warm", 1: "green", 2: "cool", NOVEL_SUPERCLASS_ID: "novel"},
        {
            4: "red", 9: "green", 16: "blue", 33: "orange", 44: "pink",
            56: "lavender", NOVEL_SUBCLASS_ID: "novel",
        },
        {4: 0, 9: 1, 16: 2, 33: 0, 44: 0, 56: 2},
    )
    colors = {
        4: (205, 75, 65),
        9: (68, 192, 85),
        16: (60, 105, 210),
        33: (234, 152, 87),
        44: (191, 91, 132),
        56: (125, 142, 230),
    }
    rows = []
    images = {}
    for children, role, cohort, count in (
        (known_children, "fit", None, 2),
        (known_children, "known_val", None, 5),
        (known_children, "eval", "A", 1),
        ((44,), "eval", "B", 2),
        ((9,), "eval", "C", 2),
    ):
        for child in children:
            for index in range(count):
                record = ImageRecord(
                    "train", f"mock-{role}-{child:02d}-{index}.png",
                    hierarchy.parent_by_subclass[child], child,
                )
                sample = len(rows)
                rows.append(SplitRow(record, role, cohort))

                variation = sample % 7 - 3
                color = tuple(channel + variation for channel in colors[child])
                image = Image.new("RGB", (24, 18), color)
                left, top = 3 + sample % 9, 2 + sample // 9
                accent = tuple(channel // 2 for channel in color)
                image.paste(accent, (left, top, left + 6, top + 2))
                image.paste(accent, (left, top + 2, left + 2, top + 6))
                images[record.image_id] = image

    manifest = SplitManifest("mock", None, split_seed, known_parents, known_children, tuple(rows))
    return MockCourse(hierarchy, manifest, images)
