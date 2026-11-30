#!/usr/bin/env bash
set -euo pipefail

source_root=$(cd "$(dirname "$0")/.." && pwd)
clean_root=$(mktemp -d "${TMPDIR:-/tmp}/nndl-clean-audit.XXXXXXXX")
printf 'UTC start %s\nIsolated workspace %s\n' "$(date -u +%FT%TZ)" "$clean_root"
cp -R "$source_root"/{src,tests,configs} "$clean_root/"
cp "$source_root"/{pyproject.toml,uv.lock} "$clean_root/"
find "$clean_root" -type d -name __pycache__ -prune -exec rm -rf {} +
cd "$clean_root"

unset VIRTUAL_ENV PYTHONPATH
export PYTHONNOUSERSITE=1
printf '\nLocked environment\n'
uv sync --locked --python "${1:-3.12}"
.venv/bin/python --version
uv pip check

printf '\nCPU mock with no course files or existing outputs\n'
test ! -e data && test ! -e results
.venv/bin/python -m src.run mock --config configs/mock.yaml
cp -R results/mock mock-first
.venv/bin/python -m src.run mock --config configs/mock.yaml
diff -r mock-first results/mock
.venv/bin/python - <<'PY'
import csv
import json
from pathlib import Path

root = Path('results/mock')
rows = list(csv.DictReader((root / 'results.csv').open()))
metadata = json.loads((root / 'run_metadata.json').read_text())
assert len(rows) == metadata['result_rows'] == 56
print(f'PASS {len(rows)} CPU mock rows. Both complete output trees match byte-for-byte.')
PY

printf '\nCourse inventory from raw ZIPs and CSVs\n'
mkdir data
for name in train_images.zip test_images.zip train_data.csv subclass_mapping.csv superclass_mapping.csv example_test_predictions.csv; do
    ln -s "$source_root/data/$name" "data/$name"
done
.venv/bin/python -m src.run audit-data --config configs/course.yaml | tee course-inventory.json
.venv/bin/python - <<'PY'
import json
from pathlib import Path

inventory = json.loads(Path('course-inventory.json').read_text())
for key, target in {
    'train_images': 6288, 'test_images': 11180, 'known_superclasses': 3,
    'known_subclasses': 87, 'example_extra_ids': 1197, 'example_missing_ids': 0,
}.items():
    assert inventory[key] == target, (key, inventory[key], target)
print('PASS course inventory without extracted image directories.')
PY

printf '\nFull test suite\n'
.venv/bin/python -m pytest -q
printf 'UTC finish %s\n' "$(date -u +%FT%TZ)"
