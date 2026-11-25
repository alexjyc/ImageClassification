"""Independent expectations for the mock CLI and a release-shaped audit input."""

import csv
from zipfile import ZipFile


# A uses known branches, B gives half the mass of each branch to the novel
# child, and C gives all mass to the novel parent and child.
PARENT_IDS = [0, 2, 3]
LEAF_IDS = [4, 16, 33, 56, 87]
PARENT_PROBS = [
    [0.8, 0.2, 0.0],
    [0.8, 0.2, 0.0],
    [0.0, 0.0, 1.0],
]
LEAF_PROBS = [
    [0.6, 0.1, 0.2, 0.1, 0.0],
    [0.2, 0.05, 0.2, 0.05, 0.5],
    [0.0, 0.0, 0.0, 0.0, 1.0],
]


def write_audit_release(root):
    """Provide valid labels and image inventories without decodable images."""
    root.mkdir()
    csv_files = {
        "superclass_mapping.csv": [
            ("index", "class"), (0, "bird"), (2, "reptile"), (3, "novel"),
        ],
        "subclass_mapping.csv": [
            ("index", "class"), (4, "hawk"), (56, "lizard"), (87, "novel"),
        ],
        "train_data.csv": [
            ("image", "superclass_index", "subclass_index", "description"),
            ("bird.jpg", 0, 4, ""),
            ("reptile.jpg", 2, 56, ""),
        ],
        "example_test_predictions.csv": [
            ("image", "superclass_index", "subclass_index"),
            ("first.jpg", "", ""),
            ("extra.jpg", "", ""),
        ],
    }
    for filename, rows in csv_files.items():
        with (root / filename).open("w", newline="", encoding="utf-8") as stream:
            csv.writer(stream).writerows(rows)
    for partition, names in (
        ("train", ("bird.jpg", "reptile.jpg")), ("test", ("first.jpg", "second.jpg")),
    ):
        folder = f"{partition}_images"
        with ZipFile(root / f"{folder}.zip", "w") as archive:
            for name in names:
                archive.writestr(f"{folder}/{name}", b"")
