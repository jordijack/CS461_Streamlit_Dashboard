"""CLI: python scripts/run_pipeline.py --data data/raw [--limit 40] [--epochs 2]"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.pipeline import run, summary_table  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/raw")
    ap.add_argument("--out", default="artifacts")
    ap.add_argument("--limit", type=int, default=None, help="random subset of series (smoke test)")
    ap.add_argument("--epochs", type=int, default=30)
    a = ap.parse_args()
    r = run(a.data, a.out, limit=a.limit, max_epochs=a.epochs)
    print(summary_table(r["metrics"]).to_string(index=False))
