# Cold T4 verification

Run from the repository root with Python 3.12 and the existing course data and result files. The staged bundle verifies the raw archives already on the T4 against local SHA-256 digests. The VM uses its existing locked Python environment at `~/nndl-task9.n9cYQs/.venv` and the raw data at `~/nndl-task13/data`.

```bash
project=nndl-t4-preflight-261124
zone=us-east1-c
instance=nndl-task10-t4-xny6cm
remote_dir=nndl-audit-t4-$(date -u +%Y%m%dT%H%M%SZ)
bundle=/tmp/"$remote_dir".tar.gz

.venv/bin/python -m audit.t4.prepare "$bundle"
gcloud compute instances start "$instance" --project="$project" --zone="$zone"
gcloud compute ssh "$instance" --project="$project" --zone="$zone" --tunnel-through-iap \
    --command="set -e; mkdir -m 700 ~/$remote_dir; cd ~/$remote_dir; tar -xzf -; nohup ./launch.sh </dev/null > supervisor.log 2>&1 & echo \$! > launch.pid" \
    -- -T < "$bundle"
```

The independent check runs first. It reads all 606 validation JPEGs and all 11,180 test JPEGs directly from the ZIPs using the frozen model. The production command runs in a second directory with no competition output or feature cache. It fits a new head and extracts all fit, validation, and test features. Both runs reuse the pinned pretrained weights.

```bash
gcloud compute ssh "$instance" --project="$project" --zone="$zone" --tunnel-through-iap \
    --command="cd ~/$remote_dir; tail -n 8 logs/t4-independent-raw.log logs/t4-competition-cold.log; cat logs/job-exit.txt"
```

After `job-exit.txt` records `phase=complete exit=0`, retrieve the logs and stop the VM.

```bash
gcloud compute ssh "$instance" --project="$project" --zone="$zone" --tunnel-through-iap \
    --command="cd ~/$remote_dir && tar -czf - logs" -- -T > /tmp/"$remote_dir"-logs.tar.gz
gcloud compute instances stop "$instance" --project="$project" --zone="$zone"
gcloud compute instances describe "$instance" --project="$project" --zone="$zone" \
    --format='table(name,status,lastStopTimestamp)'
```
