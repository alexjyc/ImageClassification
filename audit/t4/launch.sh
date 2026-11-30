#!/usr/bin/env bash
set -Eeuo pipefail
cd "$(dirname "$0")"
workspace="$PWD"
existing="$HOME/nndl-task13"
python="$HOME/nndl-task9.n9cYQs/.venv/bin/python"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
mkdir -p logs
phase=setup
finish() {
    status=$?
    printf 'finished_utc=%s boot_id=%s phase=%s exit=%s\n' "$(date -u +%FT%TZ)" "$(cat /proc/sys/kernel/random/boot_id)" "$phase" "$status" > logs/job-exit.pending
    mv logs/job-exit.pending logs/job-exit.txt
}
trap finish EXIT
test ! -e frozen
test ! -e cold
mkdir frozen cold
cp -a stage/audit stage/results frozen/
cp -a stage/configs stage/src stage/pyproject.toml stage/uv.lock cold/
mkdir -p cold/results/course frozen/data cold/data
for profile in research-child research-parent competition-dev; do
    cp -a "stage/results/course/$profile" cold/results/course/
done
for name in train_images.zip test_images.zip train_data.csv superclass_mapping.csv subclass_mapping.csv example_test_predictions.csv; do
    cp "$existing/data/$name" "frozen/data/$name"
    cp "frozen/data/$name" "cold/data/$name"
done
{
    printf 'Staged UTC %s on boot %s\n' "$(date -u +%FT%TZ)" "$(cat /proc/sys/kernel/random/boot_id)"
    nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
    "$python" --version
    "$python" -c 'import torch, torchvision, PIL, numpy; print(torch.__version__, torch.version.cuda, torchvision.__version__, PIL.__version__, numpy.__version__); assert torch.cuda.is_available()'
    (
        cd cold
        printf 'Cold source, evidence, and raw data hashes\n'
        cat ../stage/{source,evidence,data}.sha256
        sha256sum -c ../stage/evidence.sha256 ../stage/data.sha256
        awk '$2 !~ /^audit\// { print }' ../stage/source.sha256 | sha256sum -c -
    )
    (
        cd frozen
        printf 'Independent replay source, frozen archive, and raw data hashes\n'
        cat ../stage/frozen.sha256
        grep '  audit/' ../stage/source.sha256 | sha256sum -c -
        sha256sum -c ../stage/evidence.sha256 ../stage/frozen.sha256 ../stage/data.sha256
        gzip -dc results/course/competition/probabilities.csv.gz > results/course/competition/probabilities.csv
        printf '%s\n' '536a31a82608694852d6a628d006d9a3deaf5d5644922cc31e503de9829e498f  results/course/competition/probabilities.csv' | sha256sum -c -
    )
    printf 'Pretrained backbone weights SHA-256\n'
    printf '%s\n' "c867db91d3e12c6cbadabb610d73c24a546bf82d8c03a9fea34f43a712ddb0e9  $HOME/.cache/torch/hub/checkpoints/vit_b_16-c867db91.pth" | sha256sum -c -
} > logs/t4-staging.log 2>&1

phase=independent
set +e
(
    set -e
    cd frozen
    test ! -e results/course/competition/features
    printf 'Feature cache directory absent at startup UTC %s\n' "$(date -u +%FT%TZ)"
    printf 'Command: %s -u -m audit.archive_checks --root . --raw-device cuda\n' "$python"
    time "$python" -u -m audit.archive_checks --root . --raw-device cuda
    test ! -e results/course/competition/features
) > logs/t4-independent-raw.log 2>&1
independent=$?
printf 'Finished at %s with exit %s\n' "$(date -u +%FT%TZ)" "$independent" >> logs/t4-independent-raw.log

phase=production
(
    set -e
    cd cold
    test ! -e results/course/competition
    printf 'Competition output and feature caches absent at startup UTC %s\n' "$(date -u +%FT%TZ)"
    "$python" -c 'from pathlib import Path; import src.run; assert Path(src.run.__file__).resolve() == Path("src/run.py").resolve(); print("Clean working-tree pipeline", src.run.__file__)'
    printf 'Command: %s -u -m src.run competition --config configs/course.yaml\n' "$python"
    time "$python" -u -m src.run competition --config configs/course.yaml
) > logs/t4-competition-cold.log 2>&1
production=$?
printf 'Finished at %s with exit %s\n' "$(date -u +%FT%TZ)" "$production" >> logs/t4-competition-cold.log

phase=comparison
if [ "$production" -eq 0 ]; then
    "$python" -u compare.py > logs/t4-production-comparison.log 2>&1
    comparison=$?
else
    comparison=125
fi
printf 'independent=%s production=%s comparison=%s\n' "$independent" "$production" "$comparison"
phase=complete
test "$independent" -eq 0 && test "$production" -eq 0 && test "$comparison" -eq 0
