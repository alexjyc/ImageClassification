import csv
from io import BytesIO
from zipfile import ZipFile

import pytest
from PIL import Image

from src.data.course import audit_course_data, open_course_data


def write_csv(path, header, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def jpeg(value):
    stream = BytesIO()
    Image.new("L", (4, 3), value).save(stream, format="JPEG")
    return stream.getvalue()


@pytest.fixture
def release(tmp_path):
    write_csv(
        tmp_path / "superclass_mapping.csv",
        ["index", "class"],
        [(0, "bird"), (2, "reptile"), (3, "novel")],
    )
    write_csv(
        tmp_path / "subclass_mapping.csv",
        ["index", "class"],
        [(4, "hawk, raptor"), (16, "owl"), (56, "lizard"), (87, "novel")],
    )
    write_train_labels(
        tmp_path,
        [("0.jpg", 0, 4, "photo, metadata"), ("1.jpg", 0, 16, ""), ("2.jpg", 2, 56, "")],
    )
    with ZipFile(tmp_path / "train_images.zip", "w") as archive:
        for name in ("2.jpg", "0.jpg", "1.jpg"):
            archive.writestr(f"train_images/{name}", jpeg(20))
        archive.writestr("__MACOSX/train_images/._0.jpg", b"metadata")
        archive.writestr("train_images/._0.jpg", b"metadata")
        archive.writestr("train_images/notes.txt", b"metadata")
    with ZipFile(tmp_path / "test_images.zip", "w") as archive:
        archive.writestr("test_images/0.jpg", jpeg(90))
    return tmp_path


def write_train_labels(root, rows):
    write_csv(
        root / "train_data.csv",
        ["image", "superclass_index", "subclass_index", "description"],
        rows,
    )


def test_joins_labels_by_partition_and_filename_and_loads_rgb(release):
    with open_course_data(release) as course:
        assert [record.image_id for record in course.train] == [
            ("train", "0.jpg"),
            ("train", "1.jpg"),
            ("train", "2.jpg"),
        ]
        train = course.train[0]
        test = course.test[0]
        assert (train.superclass_index, train.subclass_index) == (0, 4)
        assert train.description == "photo, metadata"
        assert test.image_id == ("test", "0.jpg")
        assert (test.superclass_index, test.subclass_index, test.description) == (None, None, None)
        for record, value in ((train, 20), (test, 90)):
            result = course.read_image(record)
            assert result.mode == "RGB"
            assert result.size == (4, 3)
            assert result.getpixel((0, 0)) == (value,) * 3


def test_hierarchy_preserves_names_and_builds_dense_indices_for_a_run(release):
    with open_course_data(release) as course:
        hierarchy = course.hierarchy
        assert hierarchy.superclass_names == {0: "bird", 2: "reptile", 3: "novel"}
        assert hierarchy.subclass_names[4] == "hawk, raptor"
        assert hierarchy.subclass_names[87] == "novel"
        assert hierarchy.parent_by_subclass == {4: 0, 16: 0, 56: 2}
        parents, children = hierarchy.dense_indices([2, 0], [56, 4])
        assert parents.to_dense == {0: 0, 2: 1}
        assert parents.to_official == (0, 2)
        assert children.to_dense == {4: 0, 56: 1}
        assert children.to_official == (4, 56)

        with pytest.raises(ValueError, match="known superclass"):
            hierarchy.dense_indices([0, 3], [4])
        with pytest.raises(ValueError, match="known subclass"):
            hierarchy.dense_indices([0], [4, 56])


@pytest.mark.parametrize("match_inventory", [True, False])
def test_extracted_jpegs_are_used_when_their_inventory_matches(release, match_inventory):
    folder = release / "test_images"
    folder.mkdir()
    (folder / "0.jpg").write_bytes(jpeg(180))
    (folder / "._0.jpg").write_bytes(b"metadata")
    if not match_inventory:
        (folder / "extra.jpg").write_bytes(jpeg(210))

    with open_course_data(release) as course:
        assert [record.filename for record in course.test] == ["0.jpg"]
        result = course.read_image(course.test[0])
        assert result.getpixel((0, 0))[0] == (180 if match_inventory else 90)


@pytest.mark.parametrize(
    ("last_row", "message"),
    [
        (("1.jpg", 2, 56, ""), "Duplicate training image"),
        (("2.jpg", 2, 4, ""), "multiple superclasses"),
        (("missing.jpg", 2, 56, ""), "Training inventory mismatch"),
        (("2.jpg", 2, 87, ""), "Unknown training subclass"),
    ],
)
def test_invalid_training_joins_are_rejected(release, last_row, message):
    write_train_labels(release, [("0.jpg", 0, 4, ""), ("1.jpg", 0, 16, ""), last_row])

    with pytest.raises(ValueError, match=message):
        with open_course_data(release):
            pytest.fail("Invalid training join was accepted")


def test_duplicate_jpeg_basename_within_an_archive_is_rejected(release):
    with ZipFile(release / "test_images.zip", "a") as archive:
        archive.writestr("test_images/subdir/0.jpg", jpeg(90))

    with pytest.raises(ValueError, match="Duplicate JPEG filename"):
        with open_course_data(release):
            pytest.fail("Duplicate JPEG filename was accepted")


def test_prediction_example_is_only_used_for_schema_and_id_audit(release):
    write_csv(
        release / "example_test_predictions.csv",
        ["image", "superclass_index", "subclass_index"],
        [("0.jpg", "unused", "unused"), ("extra.jpg", "unused", "unused")],
    )

    audit = audit_course_data(release)

    assert audit["train_images"] == 3
    assert audit["test_images"] == 1
    assert audit["known_superclasses"] == 2
    assert audit["known_subclasses"] == 3
    assert audit["subclasses_per_superclass"] == {0: 2, 2: 1}
    assert audit["example_columns"] == ["image", "superclass_index", "subclass_index"]
    assert audit["example_extra_ids"] == 1
    assert audit["example_missing_ids"] == 0
