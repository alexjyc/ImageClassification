import json
from collections import Counter
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import pytest

from src.config import load_config
from src.data.course import CourseData, CourseHierarchy, ImageRecord, open_course_data
from src.data.splits import build_course_splits


SEED = 4776


@pytest.fixture
def course():
    parents = {0: "bird", 1: "dog", 2: "reptile", 3: "novel"}
    children = {child: f"class {child}" for child in range(21)}
    children[87] = "novel"
    parent_by_child = {child: child // 7 for child in range(21)}
    train = tuple(
        ImageRecord("train", f"{child}-{i}.jpg", parent, child)
        for child, parent in parent_by_child.items()
        for i in range(31)
    )
    test = (ImageRecord("test", train[0].filename), ImageRecord("test", "extra.jpg"))
    return CourseData(CourseHierarchy(parents, children, parent_by_child), train, test, {})


def manifests(course):
    return {split.name: split for split in build_course_splits(course, split_seed=SEED)}


def pool_members(course, child):
    ordered = sorted(
        (image.image_id for image in course.train if image.subclass_index == child),
        key=lambda image_id: (
            sha256(f"{SEED}:course:train:{image_id[1]}".encode()).hexdigest(), image_id[1]
        ),
    )
    n = len(ordered) // 10
    return ordered[:n], ordered[n : 2 * n], ordered[2 * n :]


def role_counts(split):
    return Counter(row.cohort or row.role for row in split.rows)


def test_competition_reuses_fit_and_eval_pools_without_labeling_test_images(course):
    split = manifests(course)["competition"]
    assert split.known_superclass_ids == (0, 1, 2)
    assert split.known_subclass_ids == tuple(range(21))
    for child in split.known_subclass_ids:
        val, evaluation, fit = pool_members(course, child)
        assert {row.image.image_id: row.role for row in split.rows
                if row.image.subclass_index == child} == {
            **dict.fromkeys(val, "known_val"), **dict.fromkeys(evaluation + fit, "fit")
        }
    test_rows = [row for row in split.rows if row.role == "test"]
    assert {row.image for row in test_rows} == set(course.test)
    assert all(row.cohort is row.image.superclass_index is row.image.subclass_index is None
               for row in test_rows)


def test_subclass_and_superclass_holdouts_keep_complete_novel_cohorts(course):
    splits = manifests(course)
    seen_holdouts = set()
    for index in range(3):
        split = splits[f"research-child-{index}"]
        held_out = set(range(21)) - set(split.known_subclass_ids)
        assert not held_out & seen_holdouts
        seen_holdouts.update(held_out)
        assert split.known_superclass_ids == (0, 1, 2)
        assert Counter(course.hierarchy.parent_by_subclass[c] for c in held_out) == {0: 2, 1: 2, 2: 2}
        assert {row.image for row in split.rows if row.cohort == "B"} == {
            image for image in course.train if image.subclass_index in held_out
        }
        assert not any(row.cohort == "C" for row in split.rows)

        rotation = splits[f"research-parent-{index}"]
        assert set(rotation.known_superclass_ids) == {0, 1, 2} - {index}
        assert {row.image for row in rotation.rows if row.cohort == "C"} == {
            image for image in course.train if image.superclass_index == index
        }
        assert {row.image for row in rotation.rows if row.cohort == "B"} == {
            row.image for row in splits["research-child-0"].rows
            if row.cohort == "B" and row.image.superclass_index != index
        }


def test_proxy_scores_partition_the_eval_pool_and_follow_fold_hierarchy(course):
    splits = manifests(course)
    previously_novel = set()
    for index in range(3):
        fold = splits[f"competition-dev-{index}"]
        assert len(fold.known_superclass_ids) == 2
        novel_subclasses = {row.image.subclass_index for row in fold.rows if row.cohort == "B"}
        assert previously_novel.isdisjoint(novel_subclasses)
        previously_novel.update(novel_subclasses)
        known_children_in_research_split = splits[f"research-child-{index}"].known_subclass_ids
        expected = {}
        for child, parent in course.hierarchy.parent_by_subclass.items():
            _, evaluation, fit = pool_members(course, child)
            cohort = "C" if parent == index else (
                "A" if child in known_children_in_research_split else "B"
            )
            expected.update({
                image_id: cohort for rank, image_id in enumerate(evaluation)
                if (rank + child) % 3 == index
            })
            assert {row.image.image_id for row in fold.rows
                    if row.role == "fit" and row.image.subclass_index == child} == (
                set(fit) if cohort == "A" else set()
            )
        assert {row.image.image_id: row.cohort for row in fold.rows if row.role == "eval"} == expected


def test_manifest_identity_and_json_are_stable_under_input_reordering(course, tmp_path):
    splits = manifests(course)
    reordered = replace(course, train=course.train[::-1], test=course.test[::-1])
    assert splits == manifests(reordered)
    assert len({split.identity for split in splits.values()}) == len(splits) == 10
    split = splits["research-child-0"]
    path = split.write(tmp_path)
    assert path == manifests(reordered)[split.name].write(tmp_path)
    data = json.loads(path.read_text())
    assert data.pop("identity") == split.identity
    canonical = json.dumps(data, sort_keys=True, separators=(",", ":")).encode()
    assert sha256(canonical).hexdigest() == split.identity
    assert data["known_subclass_ids"] == list(split.known_subclass_ids)
    assert data["rows"][0] == {
        "image_id": list(split.rows[0].image.image_id),
        "role": split.rows[0].role,
        "cohort": split.rows[0].cohort,
        "superclass_index": split.rows[0].image.superclass_index,
        "subclass_index": split.rows[0].image.subclass_index,
    }


def test_release_split_counts_and_fit_validation_and_prompt_isolation():
    config = load_config(Path(__file__).resolve().parents[1] / "configs/course.yaml")
    if not (config.data_root / "train_images.zip").is_file():
        pytest.skip("Course release is local")
    with open_course_data(config.data_root) as course:
        splits = {
            split.name: split for split in build_course_splits(course, split_seed=config.split_seed)
        }

    expected = {
        "research-child-0": {"fit": 4672, "known_val": 558, "A": 558, "B": 500},
        "research-child-1": {"fit": 4754, "known_val": 568, "A": 568, "B": 398},
        "research-child-2": {"fit": 4754, "known_val": 567, "A": 567, "B": 400},
        "research-parent-0": {"fit": 3352, "known_val": 393, "A": 393, "B": 300, "C": 1850},
        "research-parent-1": {"fit": 3058, "known_val": 372, "A": 372, "B": 402, "C": 2084},
        "research-parent-2": {"fit": 2934, "known_val": 351, "A": 351, "B": 298, "C": 2354},
        "competition": {"fit": 5682, "known_val": 606, "test": 11180},
    }
    for name, counts in expected.items():
        assert role_counts(splits[name]) == counts, name
    for index, counts in enumerate(((129, 10, 67), (125, 8, 67), (117, 9, 74))):
        observed = role_counts(splits[f"competition-dev-{index}"])
        assert tuple(observed[cohort] for cohort in "ABC") == counts

    held_out_ids = [{75, 30, 79, 9, 50, 63}, {14, 26, 77, 49, 34, 76}, {16, 24, 12, 7, 3, 33}]
    for index, held_out in enumerate(held_out_ids):
        assert set(range(87)) - set(splits[f"research-child-{index}"].known_subclass_ids) == held_out

    proxy_score_ids = []
    proxy_novel_subclasses = set()
    proxy_child_support = Counter()
    for split in splits.values():
        ids = [row.image.image_id for row in split.rows]
        assert len(set(ids)) == len(ids)
        assert any(row.role == "known_val" for row in split.rows)
        if split.profile == "competition-dev":
            assert len(split.known_superclass_ids) == 2
            proxy_score_ids.extend(row.image.image_id for row in split.rows if row.role == "eval")
            positives = [row.image for row in split.rows if row.cohort == "B"]
            novel_subclasses = {image.subclass_index for image in positives}
            assert proxy_novel_subclasses.isdisjoint(novel_subclasses)
            proxy_novel_subclasses.update(novel_subclasses)
            proxy_child_support.update(
                (row.image.superclass_index, row.cohort)
                for row in split.rows if row.cohort in ("A", "B")
            )
        trained = {row.image.subclass_index for row in split.rows if row.role == "fit"}
        assert trained == set(split.known_subclass_ids)
        for row in split.rows:
            if row.role in ("fit", "known_val"):
                assert row.image.partition == "train"
                assert row.image.superclass_index in split.known_superclass_ids
                assert row.image.subclass_index in split.known_subclass_ids
            if row.cohort in ("B", "C"):
                assert row.image.subclass_index not in split.known_subclass_ids
    assert len(set(proxy_score_ids)) == len(proxy_score_ids) == 606
    assert proxy_child_support == {
        (0, "A"): 111, (0, "B"): 7,
        (1, "A"): 120, (1, "B"): 7,
        (2, "A"): 140, (2, "B"): 13,
    }
