"""Mean and std over seeds of an ablate.py results.csv, per grid point and noise level.

    python scripts/summarize_ablation.py runs/x/results.csv docs/ablation_x.csv
"""

import csv
import statistics
import sys
from collections import defaultdict

src, dst = sys.argv[1:3]
rows = list(csv.DictReader(open(src)))
factors = [k for k in rows[0] if "." in k]
groups = defaultdict(list)
for r in rows:
    groups[(*[r[f] for f in factors], r["t"])].append(r)

with open(dst, "w", newline="") as f:
    out = csv.writer(f)
    out.writerow([*factors, "t", "n_seeds", "PSNR_mean", "PSNR_std", "SSIM_mean", "SSIM_std"])
    for key, rs in sorted(groups.items(), key=lambda kv: (kv[0][:-1], int(kv[0][-1]))):
        p = [float(r["PSNR"]) for r in rs]
        s = [float(r["SSIM"]) for r in rs]
        sd = statistics.stdev if len(rs) > 1 else (lambda _: 0.0)
        out.writerow([*key, len(rs), f"{statistics.mean(p):.3f}", f"{sd(p):.3f}",
                      f"{statistics.mean(s):.4f}", f"{sd(s):.4f}"])
