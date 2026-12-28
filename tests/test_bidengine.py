import hashlib

import numpy as np
import pandas as pd
import pytest

from bidengine.estimation import (
    Response,
    estimate_response,
    fit_prior,
    keyword_counts,
    posterior_params,
    seasonal_index,
)
from bidengine.policy import bid_for_cpc, optimal_bid_ratio, optimal_cpc, oracle_bids, propose_bids
from bidengine.world import SimConfig, simulate


@pytest.fixture(scope="module")
def world():
    return simulate(SimConfig(seed=0, n_products=30))


def _hash(df: pd.DataFrame) -> str:
    return hashlib.sha256(pd.util.hash_pandas_object(df, index=False).to_numpy().tobytes()).hexdigest()


def test_same_seed_same_world():
    a = simulate(SimConfig(seed=3, n_products=10, history_days=120))
    b = simulate(SimConfig(seed=3, n_products=10, history_days=120))
    c = simulate(SimConfig(seed=4, n_products=10, history_days=120))
    assert _hash(a.history) == _hash(b.history)
    assert _hash(a.history) != _hash(c.history)


def test_optimal_cpc_maximises_x_eps_times_v_minus_x():
    v, eps = 1.7, 3.0
    xs = np.linspace(0.01, v * 0.99, 20001)
    x_star = xs[np.argmax(xs**eps * (v - xs))]
    assert abs(optimal_cpc(v, eps) - x_star) < 1e-3


def test_bid_for_cpc_inverts_the_response():
    theta, b, c = 0.85, 1.2, 0.7
    target = 1.4
    new_bid = bid_for_cpc(target, c, b, theta)
    assert np.isclose(c * (new_bid / b) ** theta, target)


def test_oracle_is_a_local_optimum(world):
    o = oracle_bids(world)
    inside = (o > world.cfg.min_bid * 1.01) & (o < world.cfg.max_bid * 0.99)
    base = world.expected_profit(o)
    for f in (0.8, 0.95, 1.05, 1.25):
        assert np.all(world.expected_profit(o * f)[inside] <= base[inside] + 1e-9)


def test_beta_binomial_update():
    kc = pd.DataFrame({"keyword_id": [0], "product_id": [0], "clicks": [100], "orders_adj": [10.0]})
    p = posterior_params(kc, np.array([0.1]), 50.0)
    assert np.isclose(p["a"].iloc[0], 0.1 * 50 + 10)
    assert np.isclose(p["b"].iloc[0], 0.9 * 50 + 90)
    flat = posterior_params(kc, None, None)
    assert np.isclose(flat["a"].iloc[0], 11) and np.isclose(flat["b"].iloc[0], 91)


def test_response_parameters_are_recovered(world):
    r = estimate_response(world.history)
    assert abs(r.theta - world.cfg.theta) < 0.05
    assert abs(r.epsilon - world.cfg.epsilon) < 0.3


def test_prior_generalises_to_held_out_products(world):
    kw, pr = world.public_keywords(), world.public_products()
    kc = keyword_counts(world.history, kw, seasonal_index(world.history, kw, len(pr)),
                        estimate_response(world.history).gamma)
    prior = fit_prior(pr, kc)
    assert prior.cv_r2 > 0.2
    assert 2 <= prior.n0 <= 5000


def test_proposer_sees_no_ground_truth(world):
    """The proposer works with the public tables only."""
    pr, kw = world.public_products(), world.public_keywords()
    assert not {"true_cvr", "c0", "b0", "k0", "true_logit"} & (set(pr.columns) | set(kw.columns))
    resp = estimate_response(world.history)
    season = seasonal_index(world.history, kw, len(pr))
    prior = fit_prior(pr, keyword_counts(world.history, kw, season, resp.gamma))
    props = propose_bids(world.history, pr, kw, world.horizon, resp, prior, mode="engine")
    t = props.table
    assert len(t) == len(kw)
    assert set(t["decision"]) <= {"propose", "no_proposal"}
    assert np.all(t["proposed_bid"] >= world.cfg.min_bid) and np.all(t["proposed_bid"] <= world.cfg.max_bid)
    # a keyword left unchanged keeps its current bid
    keep = t[t["decision"] == "no_proposal"]
    assert np.allclose(keep["proposed_bid"], keep["current_bid"])


def test_step_cap_is_respected(world):
    pr, kw = world.public_products(), world.public_keywords()
    resp = estimate_response(world.history)
    props = propose_bids(world.history, pr, kw, world.horizon, resp, None, mode="raw", max_ratio=2.0)
    ratio = props.table["proposed_bid"] / props.table["current_bid"]
    assert ratio.max() <= 2.0 + 1e-9 and ratio.min() >= 0.5 - 1e-9


def test_engine_beats_keeping_current_bids(world):
    pr, kw = world.public_products(), world.public_keywords()
    resp = estimate_response(world.history)
    season = seasonal_index(world.history, kw, len(pr))
    prior = fit_prior(pr, keyword_counts(world.history, kw, season, resp.gamma))
    props = propose_bids(world.history, pr, kw, world.horizon, resp, prior, mode="engine")
    assert world.expected_profit(props.bids()).sum() > world.expected_profit(world.last_bids()).sum()


def test_gamma_is_recovered(world):
    r = estimate_response(world.history)
    assert abs(r.gamma - world.cfg.gamma) < 4 * r.gamma_se
    flat = estimate_response(simulate(SimConfig(seed=1, n_products=30, gamma=0.0)).history)
    assert abs(flat.gamma) < 4 * flat.gamma_se


def test_optimal_ratio_maximises_profit_with_gamma():
    resp = Response(theta=0.85, epsilon=3.0, gamma=-0.3)
    v, c = 0.9, 0.6
    r = np.linspace(0.05, 5, 200001)
    k = resp.click_elasticity
    best = r[np.argmax(v * r ** (k + resp.gamma) - c * r ** (k + resp.theta))]
    assert abs(optimal_bid_ratio(v, c, resp) - best) < 1e-3


def test_without_gamma_the_rule_is_the_textbook_one():
    resp = Response(theta=0.85, epsilon=3.0)
    v, c, b = 0.9, 0.6, 1.2
    assert np.isclose(b * optimal_bid_ratio(v, c, resp), bid_for_cpc(optimal_cpc(v, 3.0), c, b, 0.85))


def test_names_are_unique_and_complete():
    w = simulate(SimConfig(seed=0))
    pr, kw = w.public_products(), w.public_keywords()
    assert pr["campaign"].is_unique
    assert kw["keyword"].is_unique
    assert not pr[["portfolio", "campaign"]].isna().any().any()
    assert pr.groupby("category")["portfolio"].nunique().eq(1).all()
