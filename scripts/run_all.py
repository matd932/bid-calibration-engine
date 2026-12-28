"""Run the full validation and write tables and figures to results/.

    python scripts/run_all.py --seeds 20 --out results

Every random draw comes from a seeded numpy Generator, so two runs with the
same arguments give identical files.
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from bidengine.validation import POLICIES, paired_difference, run_monte_carlo, summarise
from bidengine.world import SimConfig

SCENARIOS = [
    # name, config overrides, step cap
    ("abundant data, step cap 3x", {}, 3.0),
    ("abundant data, step cap 10x", {}, 10.0),
    ("sparse data, step cap 3x", {"clicks_median_per_day": 0.08}, 3.0),
    ("sparse data, step cap 10x", {"clicks_median_per_day": 0.08}, 10.0),
]
LABEL = {"status_quo": "keep current bid", "raw": "raw conversion rate",
         "flat_prior": "Bayes, flat prior", "engine_no_gamma": "engine, gamma ignored",
         "engine": "Bayes, ridge prior (engine)",
         "oracle_same_cap": "oracle, same cap", "oracle_free": "oracle, no cap"}


def md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join([df.index.name or ""] + cols) + " |",
             "|" + "---|" * (len(cols) + 1)]
    for idx, row in df.iterrows():
        lines.append("| " + " | ".join([str(idx)] + [f"{v}" for v in row]) + " |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    seeds = range(args.seeds)

    md = [f"# Results ({args.seeds} synthetic worlds per scenario)\n",
          "Profit is the exact expected net profit over a 28-day horizon, in euro per world, "
          "scored with the true response functions. **Gap closed** is "
          "(policy - keep current bid) / (oracle same cap - keep current bid).\n"]
    all_profit, fig_rows = [], []
    first_diag = first_cal = first_cfg = None
    for name, over, cap in SCENARIOS:
        cfg = SimConfig(**over)
        profit, diag, cal = run_monte_carlo(seeds, cfg, cap)
        profit["scenario"] = name
        all_profit.append(profit)
        s = summarise(profit)
        s.index = [LABEL[i] for i in s.index]
        s.index.name = "policy"
        s = s.round({"mean_profit_eur": 0, "gap_closed_mean": 3, "gap_closed_p05": 3, "gap_closed_p95": 3})
        d_raw = paired_difference(profit, "engine", "raw")
        d_gam = paired_difference(profit, "engine", "engine_no_gamma")
        d_flat = paired_difference(profit, "engine", "flat_prior")
        md += [f"## {name}\n", md_table(s), "",
               f"Engine minus raw rule, per world (EUR): mean {d_raw['mean']:.0f}, "
               f"5th-95th percentile {d_raw['p05']:.0f} to {d_raw['p95']:.0f}; "
               f"engine better in {d_raw['share_seeds_a_better']:.0%} of worlds.  ",
               f"Engine minus flat-prior Bayes: mean {d_flat['mean']:.0f}, "
               f"{d_flat['p05']:.0f} to {d_flat['p95']:.0f}; better in "
               f"{d_flat['share_seeds_a_better']:.0%} of worlds.  ",
               f"Engine minus the engine that ignores gamma: mean {d_gam['mean']:.0f}, "
               f"{d_gam['p05']:.0f} to {d_gam['p95']:.0f}; better in "
               f"{d_gam['share_seeds_a_better']:.0%} of worlds.\n"]
        if first_diag is None:
            first_diag, first_cal, first_cfg = diag, cal, cfg
        if name.startswith("sparse data, step cap 10x"):
            sparse_cal = cal
        wide = profit.pivot(index="seed", columns="policy", values="profit")
        gap = (wide["oracle_same_cap"] - wide["status_quo"]).replace(0, np.nan)
        closed = wide.sub(wide["status_quo"], axis=0).div(gap, axis=0)
        for pol in ("raw", "flat_prior", "engine"):
            for v in closed[pol]:
                fig_rows.append({"scenario": name, "policy": LABEL[pol], "gap_closed": v})

    # parameter recovery and prior quality (abundant scenario)
    d = first_diag
    md += ["## Parameter recovery and prior (abundant data)\n",
           md_table(pd.DataFrame({
               "estimate mean": [d.theta_hat.mean(), d.epsilon_hat.mean(), d.gamma_hat.mean(), d.prior_cv_r2.mean(), d.prior_n0.mean()],
               "estimate sd": [d.theta_hat.std(), d.epsilon_hat.std(), d.gamma_hat.std(), d.prior_cv_r2.std(), d.prior_n0.std()],
               "true": [d.theta_true.iloc[0], d.epsilon_true.iloc[0], d.gamma_true.iloc[0], np.nan, np.nan],
           }, index=pd.Index(["theta (CPC to bid)", "epsilon (clicks to CPC)",
                              "gamma (conversion rate to bid)",
                              "prior out-of-sample R2 (held-out products)", "prior strength n0"], name="quantity")).round(3)),
           "",
           f"Share of keywords left unchanged as undecidable: {d.share_no_proposal_engine.mean():.1%}.\n"]

    # calibration
    def cal_table(c):
        t = c.groupby(["policy", "bucket"], observed=True)["covered"].mean().unstack("policy").round(3)
        t.index = [str(i) for i in t.index]
        t.index.name = "clicks in history"
        return t
    md += ["## Coverage of the 90% credible interval for each keyword's conversion rate\n",
           "Share of keywords whose true (season-free) rate falls inside the interval. Target: 0.90.\n",
           "Abundant data:\n", md_table(cal_table(first_cal)), "",
           "Sparse data:\n", md_table(cal_table(sparse_cal)), ""]

    (out / "results.md").write_text("\n".join(md))
    pd.concat(all_profit).to_csv(out / "profit_by_seed.csv", index=False)
    first_diag.to_csv(out / "diagnostics_by_seed.csv", index=False)

    # figure 1: gap closed
    fr = pd.DataFrame(fig_rows)
    fig, axes = plt.subplots(1, len(SCENARIOS), figsize=(14, 3.6), sharey=True)
    order = [LABEL[p] for p in ("raw", "flat_prior", "engine")]
    for ax, (name, _, _) in zip(axes, SCENARIOS):
        sub = fr[fr.scenario == name]
        ax.boxplot([sub[sub.policy == o].gap_closed.to_numpy() for o in order],
                   tick_labels=["raw", "flat", "engine"], showfliers=False)
        ax.set_title(name, fontsize=9)
        ax.axhline(1.0, color="grey", lw=0.8, ls="--")
    axes[0].set_ylabel("share of gap to oracle closed")
    fig.tight_layout()
    fig.savefig(out / "gap_closed.png", dpi=130)
    plt.close(fig)

    print((out / "results.md").read_text())


if __name__ == "__main__":
    main()
