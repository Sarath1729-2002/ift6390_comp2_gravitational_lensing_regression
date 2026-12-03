# After the smoke jobs: minutes per epoch of each backbone on your GPUs, and the time a sweep fold (300 epochs)
# and a full fold (1000 epochs) will take. Use it to choose the --time of slurm/submit.sh.
#   python scripts/time_estimate.py
import json
from pathlib import Path

rows = []
for path in sorted(Path("runs/smoke").glob("*/fold0.json")):
    info = json.loads(path.read_text())
    per_epoch = info["minutes"] / info["settings"]["epochs"]
    rows.append((info["name"].split("__")[0], info["gpu"], per_epoch))
print(f"{'config':<50} {'gpu':<28} {'min/epoch':>9} {'sweep fold':>11} {'full fold':>10}")
for name, gpu, per_epoch in sorted(rows, key=lambda r: r[2]):
    print(f"{name:<50} {gpu[:28]:<28} {per_epoch:>9.3f} {per_epoch * 300:>9.0f} m {per_epoch * 1000:>8.0f} m")
if rows:
    worst = max(r[2] for r in rows)
    print(f"\nslowest: sweep fold ~{worst * 300:.0f} min, full fold ~{worst * 1000:.0f} min "
          "(add ~30% margin for the --time limit; 3 epochs include start-up cost, so this is pessimistic)")
