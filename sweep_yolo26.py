"""Sweep batch size / learning rate for YOLO26 classification, pick the winner on the VALIDATION set, test it once.

    python sweep_yolo26.py --configs 32:0.0003 32:0.0007 32:0.002 --epochs 10
Each config is BATCH:LR. Results are appended to sweep_results.csv as they finish.
"""
import argparse
import csv
from pathlib import Path

import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--configs", nargs="+", required=True)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--data", default="weather_yolo12")
    parser.add_argument("--model", default="yolo26n-cls.pt")
    args = parser.parse_args()

    from ultralytics import YOLO
    data = str(Path(args.data).resolve())
    summary = Path("sweep_results.csv")
    rows = []
    for config in args.configs:
        batch, lr = int(config.split(":")[0]), float(config.split(":")[1])
        name = f"sweep_b{batch}_lr{lr}"
        YOLO(args.model).train(data=data, epochs=args.epochs, batch=batch, imgsz=224, optimizer="AdamW", lr0=lr,
                               cache="ram", workers=4, device="cpu", seed=42, project=str(Path("runs").resolve()),
                               name=name, exist_ok=True, plots=False, verbose=False)
        table = pd.read_csv(Path("runs") / name / "results.csv")
        table.columns = [c.strip() for c in table.columns]
        best_val = float(table["metrics/accuracy_top1"].max())
        minutes = float(table["time"].iloc[-1]) / 60
        rows.append((batch, lr, best_val, minutes, name))
        new = not summary.exists()
        with open(summary, "a", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["batch", "lr", "best_val_top1", "minutes", "run"])
            w.writerow([batch, lr, f"{best_val:.4f}", f"{minutes:.1f}", name])
        print(f"DONE batch {batch} lr {lr}: best val top-1 {best_val:.4f} ({minutes:.1f} min)", flush=True)

    best = max(rows, key=lambda r: r[2])
    print("\nbatch | lr | best val top-1 | minutes")
    for r in rows:
        print(f"{r[0]:>5} | {r[1]} | {r[2]:.4f} | {r[3]:.1f}{'  <- best' if r is best else ''}")
    metrics = YOLO(Path("runs") / best[4] / "weights" / "best.pt").val(data=data, split="test", imgsz=224, device="cpu")
    print(f"TEST (winner: batch {best[0]}, lr {best[1]}): top-1 {metrics.top1:.4f}")


if __name__ == "__main__":
    main()
