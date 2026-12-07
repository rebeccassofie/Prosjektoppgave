import sys
from pathlib import Path
import pandas as pd

run_dir = Path(sys.argv[1])          # e.g. experiments/holdout_cv/11.23.26/run1
cv = pd.read_csv(run_dir / "cv_results.csv")

rows = []
for _, r in cv.iterrows():
    lines = Path(r["run_dir"], "history.csv").read_text().splitlines()
    epoch = 0
    for line in lines:
        if not line.strip():         # blank line = end of the per-epoch part
            break
        parts = line.split(",")
        try:
            vals = [float(x) for x in parts]
        except ValueError:           # header line
            continue
        epoch += 1
        rows.append({"modality": r["modality"], "lr": r["lr"], "fold": r["fold"],
                     "epoch": epoch, "train_loss": vals[0], "val_loss": vals[1],
                     "val_bf1": vals[2]})

df = pd.DataFrame(rows)
stats = (df.groupby(["modality", "lr", "epoch"])[["train_loss", "val_loss", "val_bf1"]]
           .agg(["mean", "std"]).round(4))
stats.to_csv(run_dir / "epoch_mean_std.csv")

last = stats.groupby(level=[0, 1]).tail(1)
print(last.to_string())
print("Saved", run_dir / "epoch_mean_std.csv")