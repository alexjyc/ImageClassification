# Run the course experiments on a Compute Engine T4

Use a Linux x86-64 Compute Engine VM with one NVIDIA T4. The course preset uses CUDA and starts with 16 images per feature batch. The Python 3.12 lockfile supplies PyTorch 2.9.1 and its CUDA 12.8 runtime on this platform. The VM supplies the NVIDIA driver. The CPU mock uses `configs/mock.yaml`.

## Connect to a T4 VM

Set the project, zone, and VM name in a local shell. Use your existing VM if it has a T4 and a working driver. To create a VM, use a project with Compute Engine enabled, GPU quota, and billing. The create command provisions billable resources. [Google Cloud N1 GPU setup](https://docs.cloud.google.com/compute/docs/gpus/create-gpu-vm-general-purpose) · [T4 zones](https://docs.cloud.google.com/compute/docs/regions-zones/gpu-regions-zones)

```bash
PROJECT="your-gcp-project"
ZONE="us-east1-d"
VM="nndl-t4"

gcloud compute accelerator-types describe nvidia-tesla-t4 \
  --project="$PROJECT" --zone="$ZONE"

gcloud compute instances create "$VM" \
  --project="$PROJECT" --zone="$ZONE" \
  --machine-type=n1-standard-4 \
  --accelerator=type=nvidia-tesla-t4,count=1 \
  --maintenance-policy=TERMINATE \
  --image-project=ubuntu-os-cloud --image-family=ubuntu-2404-lts-amd64 \
  --boot-disk-size=50GB --boot-disk-type=pd-balanced

gcloud compute ssh "$VM" --project="$PROJECT" --zone="$ZONE"
```

If the organization blocks external VM IPs, add `--no-address` when creating the VM and `--tunnel-through-iap` to the SSH and SCP commands. Set up IAP access for SSH and use Cloud NAT for outbound dependency and checkpoint downloads. [SSH through IAP](https://docs.cloud.google.com/compute/docs/connect/ssh-using-iap) · [Public NAT setup](https://docs.cloud.google.com/nat/docs/set-up-manage-network-address-translation)

On the VM, run `nvidia-smi`. If you created the Ubuntu VM above, install the long-term support driver with Google's installer. If installation reboots the VM, reconnect and rerun the installer to continue. Verify that `nvidia-smi` sees the T4. [Google Cloud driver installation](https://docs.cloud.google.com/compute/docs/gpus/install-drivers-gpu) · [NVIDIA CUDA 12.8 driver compatibility](https://docs.nvidia.com/cuda/archive/12.8.0/cuda-toolkit-release-notes/index.html)

```bash
curl -fsSLo cuda_installer.pyz \
  https://storage.googleapis.com/compute-gpu-installation-us/installer/latest/cuda_installer.pyz
sudo python3 cuda_installer.pyz install_driver --installation-mode=binary --installation-branch=lts
nvidia-smi
```

## Copy the working tree and install the lockfile

From the local repository root, run these commands in the shell where `PROJECT`, `ZONE`, and `VM` are set. The data transfer uses the two ZIPs and CSVs that the course reader accepts.

```bash
gcloud compute ssh "$VM" --project="$PROJECT" --zone="$ZONE" \
  --command='mkdir -p ~/nndl-final-project/data'
gcloud compute scp --recurse --project="$PROJECT" --zone="$ZONE" \
  configs src tests pyproject.toml uv.lock "$VM:nndl-final-project/"
gcloud compute scp --project="$PROJECT" --zone="$ZONE" \
  data/train_images.zip data/test_images.zip data/train_data.csv \
  data/superclass_mapping.csv data/subclass_mapping.csv data/example_test_predictions.csv \
  "$VM:nndl-final-project/data/"
gcloud compute ssh "$VM" --project="$PROJECT" --zone="$ZONE"
```

On the VM, install `uv` and sync the project. [uv installation](https://docs.astral.sh/uv/getting-started/installation/)

```bash
cd ~/nndl-final-project
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
uv sync --locked --python 3.12
uv run --locked python -m pytest -q
```

## Check both backbones on the T4

```bash
nvidia-smi
uv run --locked python -m src.t4_preflight --config configs/course.yaml
```

The preflight loads the configured pretrained checkpoints one at a time, downloading them on first use. It runs a synthetic 224×224 FP32 batch, checks the output shape and finiteness, and prints the peak allocated and reserved CUDA memory for each checkpoint. If a batch runs out of memory, lower `feature_batch_size` in the course config and rerun. Record the verified batch size and device details in the Task 9 smoke-run metadata.

The November 24, 2026 preflight passed over `gcloud compute ssh --tunnel-through-iap` on a Tesla T4 with NVIDIA driver 580.178.04, PyTorch 2.9.1+cu128, and CUDA 12.8. Both checkpoints passed at batch size 16 in FP32.

| Checkpoint | Peak allocated | Peak reserved |
| --- | ---: | ---: |
| Torchvision ViT-B/16 ImageNet-1K | 0.45 GiB | 0.54 GiB |
| OpenCLIP ViT-B/16 OpenAI with QuickGELU | 0.72 GiB | 0.82 GiB |

## Run the real-image smoke test

The smoke command reads `train_images.zip`, `train_data.csv`, and the two class mapping CSVs. It uses full coverage and 50% coverage with the first configured mask seed. Results, predictions, checkpoints, and feature caches go to `results/course/smoke/research-child-0/`.

```bash
uv run --locked --no-dev python -m src.run research-child --config configs/course.yaml --split 0 --smoke
```

Repeat the command to verify cache reuse. The second `run_metadata.json` should record zero JPEG decodes for each backbone, and the result and prediction CSVs should match the first run. Preserve the first metadata file to retain the uncached runtime and memory measurements.

### November 25, 2026 verification

The real-image check ran on a Tesla T4 with 15,360 MiB, driver 580.178.04, PyTorch 2.9.1+cu128, CUDA 12.8, torchvision 0.24.1, and OpenCLIP 3.2.0. The feature batch size was 16. Each trained head used two epochs with a configured batch cap of 256, so each epoch fit all 162 examples in one batch.

| Backbone checkpoint | Cold peak allocated | Cold peak reserved |
| --- | ---: | ---: |
| torchvision ViT-B/16 `IMAGENET1K_V1` | 476 MiB | 588 MiB |
| OpenCLIP ViT-B/16 `openai` with QuickGELU | 786 MiB | 898 MiB |

- Torchvision loaded `vit_b_16-c867db91.pth` with SHA-256 `c867db91d3e12c6cbadabb610d73c24a546bf82d8c03a9fea34f43a712ddb0e9`.
- OpenCLIP loaded `open_clip_model.safetensors` from `timm/vit_base_patch16_clip_224.openai` snapshot `977e3dd0ec55ab8da155f2fbeb6b5f54948b6e3d` with SHA-256 `4b8699299b1e8997753c64b052ba32031449d5d853f55a039148560ee02b820f`.

Split 0 used 162 fit, 162 known-validation, and 174 evaluation images across all three parents. The uncached pass took 36.7 seconds and decoded 834 JPEGs per backbone. The 8.2-second repeat reused all ten feature caches without decoding JPEGs. The result CSV, prediction CSV, and split manifest matched byte-for-byte. The output includes 40 result rows, 6,960 predictions, five reloadable classifier checkpoints, and the cold and warm telemetry under `verification/`.

At the same feature batch size, the Task 10 grid requires 46,968 image forwards per backbone across the three splits and about 229 MiB of raw embeddings across both backbones. Scaling the cold-minus-warm smoke time by the forward count gives a rough 27-minute estimate for image preprocessing and feature extraction. Budget additional time for the larger head-training and scoring workload.

## Run the primary subclass grid

The full run uses the same labeled training files as the smoke test. Run it in the locked CUDA environment.

```bash
uv run --locked --no-dev python -m src.run research-child --config configs/course.yaml --all-splits
```

The run writes a combined `results.csv` under `results/course/research-child/`. Each split directory holds its own results, manifest, five classifier checkpoints, and `scores.csv.gz` with evaluation and known-validation scores. An interrupted run can reuse completed feature caches when rerun with the same configuration and output directory.

After copying the results, rebuild the metrics and write the matched coverage and scoring-scope comparisons.

```bash
python -m src.subclass_report results/course/research-child
```

The November 25, 2026 full grid ran on a Spot Tesla T4 in `us-east1-c` at feature batch size 16. A restart after preemption reused 71 of the 90 feature caches. The first two splits' result CSVs and uncompressed score CSVs matched their original outputs byte-for-byte after the restart. The three splits produced 420 result rows and 655,760 per-image score rows. Both attempts and the file checksums are recorded in `results/course/research-child/verification/`.

## Run the whole-superclass rotations

Run the three rotations with the same labeled training files and locked CUDA environment.

```bash
uv run --locked --no-dev python -m src.run research-parent --config configs/course.yaml --all-splits
```

The run writes 15 rows to `results/course/research-parent/results.csv`. Each rotation keeps its own manifest, classifier checkpoints, and evaluation and known-validation parent scores under its split directory. Every setup uses full coverage and fits its parent MSP threshold on known validation.

The November 25, 2026 T4 run in `us-east1-c` finished in 538.3 seconds at feature batch size 16. All 15 rows reconcile from the 47,600 saved scores. The 18 cache index entries match the frozen fit, validation, and evaluation IDs. The saved CLIP text embeddings match exactly the retained label sets. The run log, cache index, and file checksums are under `results/course/research-parent/verification/`.

## Run proxy probability development

This workflow uses the labeled training release to evaluate generalization to unknown classes, with separate proxy scoring and head-fit partitions. [Project evaluation criteria](../intents.md)

```bash
uv run --locked --no-dev python -m src.run competition-dev --config configs/course.yaml
```

`results/course/competition-dev/` contains the frozen proxy manifests, raw scores, fitted calibrators, held-out reliability metrics, and per-parent child support. `composed_probabilities.csv.gz` records compact numeric class IDs and held-out probability vectors alongside separate marginal and parent-first decisions. The full archive hierarchy has three known parents, while the proxy models have two.

The T4 run in `us-east1-c` took 343.4 seconds at feature batch size 16. It scored 606 proxy images and produced 12,120 probability pairs. File checksums, the staged training-only inventory, and command exit status are under `results/course/competition-dev/verification/`.

## Run full-view archive inference

Stage the verified `test_images.zip` and `example_test_predictions.csv` with the labeled course release. Preserve the three evidence directories from Tasks 10–12. The runner selects the setup using their labeled results, fits the full known hierarchy and reserved-validation gates, then reads the test images at full coverage.

```bash
uv run --locked --no-dev python -m src.run competition --config configs/course.yaml
```

The local outputs go under `results/course/competition/`. `predictions.csv` stores parent-first labels for each archive image. `probabilities.csv.gz` stores numeric-order vectors with four superclass and 88 subclass entries when the pooled calibrators support both levels. The completed run also includes `probabilities.csv`, the uncompressed copy. Both plain CSVs use the same 11,180 archive IDs in filename order. The released example contains 1,197 additional IDs and orders the shared IDs differently.

The resumed T4 run took 155.3 seconds with the fit and validation feature caches already present. The checksummed run metadata and stop record are under `results/course/competition/`. Project accuracy and cross-entropy come from labeled proxy folds. The archive CSVs record inference on unlabeled images. [Project evaluation criteria](../intents.md)

From the local shell, stop the VM when finished. Its persistent disk remains allocated while stopped.

```bash
gcloud compute instances stop "$VM" --project="$PROJECT" --zone="$ZONE"
```
