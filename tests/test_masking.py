import json
import random
import subprocess
import sys

from PIL import Image
import pytest
import torch

from src.data.course import ImageRecord


def test_patch_counts_and_nesting():
    from src.masking import visible_patches

    image_id = ("train", "3.jpg")
    masks = [visible_patches(image_id, coverage, 11) for coverage in (0.25, 0.5, 1.0)]
    assert [int(mask.sum()) for mask in masks] == [49, 98, 196]
    assert all(mask.shape == (14, 14) and mask.dtype == torch.bool for mask in masks)
    assert torch.equal(masks[0] & masks[1], masks[0])
    assert torch.equal(masks[1] & masks[2], masks[1])


def test_masks_are_stable_across_row_order_and_processes():
    from src.masking import visible_patches

    records = [
        ImageRecord("train", "3.jpg"),
        ImageRecord("test", "3.jpg"),
        ImageRecord("train", "7.jpg"),
    ]
    random_state = random.getstate()
    observed = {record.image_id: visible_patches(record.image_id, 0.25, 22) for record in records}
    assert random.getstate() == random_state
    for record in reversed(records):
        assert torch.equal(visible_patches(record.image_id, 0.25, 22), observed[record.image_id])
    assert not torch.equal(observed[records[0].image_id], observed[records[1].image_id])
    assert not torch.equal(visible_patches(records[0].image_id, 0.25, 33), observed[records[0].image_id])

    other_process = subprocess.check_output([
        sys.executable, "-c",
        "import json; from src.masking import visible_patches; "
        "print(json.dumps(visible_patches(('train', '3.jpg'), 0.25, 22).tolist()))",
    ], text=True)
    assert json.loads(other_process) == observed[records[0].image_id].tolist()


def test_prepare_image_preserves_full_view_and_fills_only_hidden_pixels():
    from src.masking import prepare_image, visible_patches

    image = Image.new("RGB", (18, 12))
    image.paste((20, 80, 190), (0, 0, 9, 12))
    image.paste((110, 140, 220), (9, 0, 18, 12))
    image_id = ("mock", "sample.jpg")
    expected = image.resize((224, 224), Image.Resampling.BICUBIC)
    full = prepare_image(image, image_id, 1.0, None)
    assert full.dtype == torch.float32
    assert full.shape == (3, 224, 224)
    assert full.mul(255).round().byte().permute(1, 2, 0).contiguous().numpy().tobytes() == expected.tobytes()
    assert torch.equal(full, prepare_image(image, image_id, 1.0, 33))

    visible = visible_patches(image_id, 0.5, 22)
    pixels = visible.repeat_interleave(16, 0).repeat_interleave(16, 1)
    masked = prepare_image(image, image_id, 0.5, 22)
    assert torch.equal(masked[:, pixels], full[:, pixels])
    assert (masked[:, ~pixels] == 0.5).all()


@pytest.mark.parametrize(("coverage", "seed"), [(0.75, 11), (True, 11), (0.25, None)])
def test_invalid_mask_settings_are_rejected(coverage, seed):
    from src.masking import visible_patches

    with pytest.raises(ValueError):
        visible_patches(("mock", "sample.jpg"), coverage, seed)
