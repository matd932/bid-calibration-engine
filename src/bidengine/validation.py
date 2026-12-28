"""Monte Carlo validation on synthetic worlds with a known truth.

For each seed a new world is drawn. The method sees only the history; the
28-day horizon is then scored with the exact expected net profit under the
true response functions (no sampling noise in the score).

This is a validation against a *simulated* truth. It shows that the method
recovers the parameters and beats simpler rules when the assumed structure
holds. It is not evidence about any real account, and it is not an A/B test.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from .estimation import (
    estimate_response,
    fit_prior,
    keyword_counts,
    seasonal_index,
)
from .policy import oracle_bids, propose_bids
from .world import SimConfig, simulate

POLICIES = ["status_quo", "raw", "flat_prior", "engine_no_gamma", "engine", "oracle_same_cap", "oracle_free"]
DEFAULT_MAX_RATIO = 3.0


def run_seed(cfg: SimConfig, max_ratio: float = DEFAULT_MAX_RATIO) -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    """Run every policy on one world. Returns (profit rows, diagnostics, calibration)."""
    w = simulate(cfg)
    products, keywords = w.public_products(), w.public_keywords()
    n_products = len(products)

    resp = estimate_response(w.history)
    season = seasonal_index(w.history, keywords, n_products)
    kc = keyword_counts(w.history, keywords, season, resp.gamma)
    prior = fit_prior(products, kc, seed=cfg.seed)

    bids = {"status_quo": w.last_bids(),
            "oracle_same_cap": oracle_bids(w, max_ratio),
            "oracle_free": oracle_bids(w)}
    props = {}
    for mode in ("raw", "flat_prior", "engine"):
        props[mode] = propose_bids(
            w.history, products, keywords, w.horizon, resp,
            prior if mode == "engine" else None, mode=mode,
            min_bid=cfg.min_bid, max_bid=cfg.max_bid, max_ratio=max_ratio, seed=cfg.seed + 1,
        )
        bids[mode] = props[mode].bids()

    # ablation: the same engine, but it assumes the conversion rate ignores the bid
    resp0 = replace(resp, gamma=0.0)
    prior0 = fit_prior(products, keyword_counts(w.history, keywords, season), seed=cfg.seed)
    bids["engine_no_gamma"] = propose_bids(
        w.history, products, keywords, w.horizon, resp0, prior0,
        min_bid=cfg.min_bid, max_bid=cfg.max_bid, max_ratio=max_ratio, seed=cfg.seed + 1,
    ).bids()

    rows = []
    for name in POLICIES:
        profit = w.expected_profit(bids[name])
        rows.append({"seed": cfg.seed, "policy": name, "profit": profit.sum()})
    profit = pd.DataFrame(rows)

    # diagnostics --------------------------------------------------------------
    true_cvr = w.keywords["true_cvr"].to_numpy()
    diag = {
        "seed": cfg.seed,
        "theta_hat": resp.theta, "theta_true": cfg.theta,
        "epsilon_hat": resp.epsilon, "epsilon_true": cfg.epsilon,
        "gamma_hat": resp.gamma, "gamma_se": resp.gamma_se, "gamma_true": cfg.gamma,
        "prior_cv_r2": prior.cv_r2, "prior_n0": prior.n0,
        "share_no_proposal_engine": float((props["engine"].table["decision"] == "no_proposal").mean()),
    }

    # calibration of the 90% credible interval of the (season-free) conversion rate
    from scipy.stats import beta as beta_dist

    cal = []
    for mode in ("engine", "flat_prior"):
        p = props[mode].posterior.sort_values("keyword_id")
        lo = beta_dist.ppf(0.05, p["a"], p["b"])
        hi = beta_dist.ppf(0.95, p["a"], p["b"])
        cov = (true_cvr >= lo) & (true_cvr <= hi)
        bucket = pd.cut(p["clicks"].to_numpy(), [-1, 50, 200, 1000, 1e9],
                        labels=["<=50", "51-200", "201-1000", ">1000"])
        d = pd.DataFrame({"seed": cfg.seed, "policy": mode, "bucket": bucket, "covered": cov,
                          "width": hi - lo})
        cal.append(d)
    return profit, diag, pd.concat(cal)


def run_monte_carlo(seeds, base: SimConfig | None = None, max_ratio: float = DEFAULT_MAX_RATIO):
    base = base or SimConfig()
    profits, diags, cals = [], [], []
    for s in seeds:
        p, d, c = run_seed(base.replace(seed=int(s)), max_ratio)
        profits.append(p); diags.append(d); cals.append(c)
    return pd.concat(profits, ignore_index=True), pd.DataFrame(diags), pd.concat(cals, ignore_index=True)


def summarise(profit: pd.DataFrame) -> pd.DataFrame:
    """Profit by policy and the share of the status-quo-to-oracle gap closed."""
    wide = profit.pivot(index="seed", columns="policy", values="profit")[POLICIES]
    gap = (wide["oracle_same_cap"] - wide["status_quo"]).replace(0, np.nan)
    closed = wide.sub(wide["status_quo"], axis=0).div(gap, axis=0)
    out = pd.DataFrame(
        {
            "mean_profit_eur": wide.mean(),
            "gap_closed_mean": closed.mean(),
            "gap_closed_p05": closed.quantile(0.05),
            "gap_closed_p95": closed.quantile(0.95),
        }
    )
    return out


def paired_difference(profit: pd.DataFrame, a: str, b: str) -> dict:
    wide = profit.pivot(index="seed", columns="policy", values="profit")
    d = wide[a] - wide[b]
    return {"mean": d.mean(), "p05": d.quantile(0.05), "p95": d.quantile(0.95),
            "share_seeds_a_better": float((d > 0).mean())}
