# Bayesian bid optimisation, tested on synthetic data

A reproducible reconstruction of a keyword bid-optimisation method for Amazon
Sponsored Products, validated against a simulated world where the truth is known.

**Everything here is synthetic.** No real product, keyword, price, account or
parameter from any company is used, and the code was written for this
repository. The A/B test that a real deployment would need has **not** been run;
what this repository shows is how the method behaves when its assumptions hold.

## What the method does

For every keyword it proposes a bid (read-only: it returns a table, it never
changes anything):

1. **Data structure.** One product per ad group, so each keyword's conversion
   rate (CVR) can be measured on its own. A daily archive of bids, because a
   bulk export shows only the live bid.
2. **Seasonality.** A month-of-year conversion index per product, shrunk
   towards 1 when a month has few clicks; counts are adjusted by it.
3. **Prior from machine learning.** A ridge regression of product-level CVR on
   price, rating and category (price is the strongest driver), checked on
   held-out whole products. The prior strength comes from the Beta-Binomial
   marginal likelihood.
4. **Bayesian CVR per keyword.** Beta-Binomial update of the prior.
5. **Value per click.** Expected CVR x expected contribution per order, where
   the contribution comes from the empirical CDF of that product's past orders.
   The 5th-95th percentile ratio of the value decides decidability.
6. **Bid response.** Three elasticities, estimated from the weekly bid variation
   in the history: `theta` (paid CPC to bid), `epsilon` (clicks to paid CPC) and
   `gamma` (conversion rate to bid). A negative `gamma` means that the extra
   clicks bought by a higher bid convert less often. It is estimated from orders
   given clicks within each keyword, and comes with its standard error.
7. **Bid.** With `r` = new bid / current bid, `V` = value per click and `C` =
   paid CPC today, profit is proportional to
   `V r^(theta eps + gamma) - C r^(theta eps + theta)`. The best step is
   `r* = [(theta eps + gamma) / (theta eps + theta) * V / C]^(1 / (theta - gamma))`.
   With `gamma = 0` this is the textbook rule, pay `eps / (1 + eps) * V` per
   click. Steps are capped. If the value is too uncertain to decide, the
   keyword is left unchanged ("undecidable, no proposal").

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt -e .
pytest                                                # 13 tests
python scripts/make_dataset.py --seed 0 --out data    # the synthetic dataset
python scripts/run_all.py --seeds 20 --out results    # about 3 minutes
python scripts/train_model.py                         # fit once, save model.bin (pickle)
python scripts/predict.py                             # load model.bin, propose bids
```

All randomness comes from seeded numpy generators. Two runs with the same
arguments give byte-identical files; in a fresh environment with the pinned
`requirements.txt` the dataset and `results/results.md` matched exactly.

## The dataset (`data/`)

| file | content |
|---|---|
| `products.csv`, `keywords.csv` | public attributes, the keyword to product map, and invented portfolio, campaign and keyword names (labels only, not used by the engine) |
| `history.csv.gz` | 730 days x 544 keywords: bid, clicks, spend, orders, contribution |
| `truth_*.csv` | ground truth, for evaluation only |
| `config.json` | generator settings |

## Validation

For each seed a new world is drawn. The method sees only the history; the next
28 days are scored with the exact expected net profit under the true response
functions. "Gap closed" is (policy - keep current bids) / (oracle with the same
step cap - keep current bids). Full tables are in `results/results.md`.

* **Parameters are recovered:** theta 0.851 (true 0.85), epsilon 2.998 (true
  3.0), gamma -0.301 (true -0.30).
* **Ignoring gamma is costly here.** The same engine with `gamma` set to zero
  bids too high: with a 3x step cap it closes 71% of the gap instead of 97%, and
  with a 10x cap it does worse than leaving the bids alone. The size of this
  effect depends on the invented value of `gamma`.
* **Uncertainty is close to calibrated:** the 90% interval covers 86% to 92% of
  the true keyword conversion rates, lowest for keywords with the most clicks.
* **The prior generalises:** out-of-sample R2 about 0.59 on held-out products.
* **With plenty of data the Bayesian layer adds little.** Engine, raw rate and
  flat-prior Bayes all close 95% to 97% of the gap.
* **With sparse data it matters.** In the sparse scenario with a 10x step cap
  the engine closes 89% of the gap against 83% for the raw rate and 80% for
  flat-prior Bayes; it beats the raw rule in 100% of the 20 worlds (mean
  +382 EUR per world, 5th-95th percentile 132 to 673). The flat prior does
  worse than the raw rate: the ML prior is what helps.

![gap closed](results/gap_closed.png)

## Limits

* The generator follows the model's own structure, so recovery of its
  parameters is expected. This is a check of the implementation and of the
  logic, not evidence about a real account.
* `gamma` is one constant for every keyword. In a real account it could differ by
  keyword or by direction of the change, and it would need randomised bid changes.
* No demand drift, no competitor reaction, no budget limits; bids are constant
  over the horizon.
* The empirical-CDF step (item 5) is a simplified interpretation.
* The conversion counts are season-adjusted and can be fractional; the Beta
  update treats them as counts, which is an approximation.
* A randomised trial on real data is the evidence that is still missing.

## Layout

```
src/bidengine/world.py       synthetic world and ground truth
src/bidengine/estimation.py  seasonality, ridge prior, Beta-Binomial, bid response
src/bidengine/policy.py      bid proposals, benchmark policies, oracle
src/bidengine/validation.py  Monte Carlo over worlds
scripts/                     dataset, full validation, train_model.py and predict.py
tests/                       13 tests
```
