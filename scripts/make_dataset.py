"""Write one synthetic world to CSV files.

    python scripts/make_dataset.py --seed 0 --out data

Files
  products.csv          public product attributes
  keywords.csv          keyword -> product mapping (public)
  history.csv.gz        daily bids, clicks, spend, orders, contribution
  truth_keywords.csv    ground truth (true conversion rate, c0, b0, k0): for evaluation only
  truth_products.csv    ground truth product columns (seasonality, true logit)
  config.json           the generator settings
"""
import argparse
import json
from dataclasses import asdict
from pathlib import Path

from bidengine.world import SimConfig, simulate


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="data")
    args = ap.parse_args()

    cfg = SimConfig(seed=args.seed)
    w = simulate(cfg)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    w.public_products().to_csv(out / "products.csv", index=False)
    w.public_keywords().to_csv(out / "keywords.csv", index=False)
    w.history.to_csv(out / "history.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    w.keywords.to_csv(out / "truth_keywords.csv", index=False)
    w.products.to_csv(out / "truth_products.csv", index=False)
    (out / "config.json").write_text(json.dumps(asdict(cfg), indent=2))
    print(f"wrote {len(w.history):,} history rows, {len(w.keywords)} keywords, "
          f"{len(w.products)} products to {out}/")


if __name__ == "__main__":
    main()
