# Results (20 synthetic worlds per scenario)

Profit is the exact expected net profit over a 28-day horizon, in euro per world, scored with the true response functions. **Gap closed** is (policy - keep current bid) / (oracle same cap - keep current bid).

## abundant data, step cap 3x

| policy | mean_profit_eur | gap_closed_mean | gap_closed_p05 | gap_closed_p95 |
|---|---|---|---|---|
| keep current bid | 8246.0 | 0.0 | 0.0 | 0.0 |
| raw conversion rate | 74368.0 | 0.978 | 0.963 | 0.987 |
| Bayes, flat prior | 74357.0 | 0.978 | 0.964 | 0.987 |
| Bayes, ridge prior (engine) | 74398.0 | 0.978 | 0.964 | 0.988 |
| oracle, same cap | 75765.0 | 1.0 | 1.0 | 1.0 |
| oracle, no cap | 424243.0 | 5.693 | 2.419 | 18.836 |

Engine minus raw rule, per world (EUR): mean 30, 5th-95th percentile -124 to 127; engine better in 70% of worlds.  
Engine minus flat-prior Bayes: mean 41, -150 to 181; better in 70% of worlds.

## abundant data, step cap 10x

| policy | mean_profit_eur | gap_closed_mean | gap_closed_p05 | gap_closed_p95 |
|---|---|---|---|---|
| keep current bid | 8246.0 | 0.0 | 0.0 | 0.0 |
| raw conversion rate | 243716.0 | 0.951 | 0.926 | 0.975 |
| Bayes, flat prior | 243322.0 | 0.949 | 0.924 | 0.973 |
| Bayes, ridge prior (engine) | 244053.0 | 0.953 | 0.926 | 0.975 |
| oracle, same cap | 253544.0 | 1.0 | 1.0 | 1.0 |
| oracle, no cap | 424243.0 | 1.519 | 1.063 | 2.476 |

Engine minus raw rule, per world (EUR): mean 337, 5th-95th percentile -897 to 1576; engine better in 75% of worlds.  
Engine minus flat-prior Bayes: mean 731, -808 to 2350; better in 80% of worlds.

## sparse data, step cap 3x

| policy | mean_profit_eur | gap_closed_mean | gap_closed_p05 | gap_closed_p95 |
|---|---|---|---|---|
| keep current bid | 1319.0 | 0.0 | 0.0 | 0.0 |
| raw conversion rate | 11333.0 | 0.922 | 0.884 | 0.953 |
| Bayes, flat prior | 11136.0 | 0.903 | 0.847 | 0.935 |
| Bayes, ridge prior (engine) | 11505.0 | 0.939 | 0.915 | 0.964 |
| oracle, same cap | 12122.0 | 1.0 | 1.0 | 1.0 |
| oracle, no cap | 67879.0 | 5.693 | 2.419 | 18.836 |

Engine minus raw rule, per world (EUR): mean 172, 5th-95th percentile 59 to 356; engine better in 95% of worlds.  
Engine minus flat-prior Bayes: mean 369, 191 to 570; better in 95% of worlds.

## sparse data, step cap 10x

| policy | mean_profit_eur | gap_closed_mean | gap_closed_p05 | gap_closed_p95 |
|---|---|---|---|---|
| keep current bid | 1319.0 | 0.0 | 0.0 | 0.0 |
| raw conversion rate | 34995.0 | 0.821 | 0.731 | 0.924 |
| Bayes, flat prior | 34020.0 | 0.79 | 0.677 | 0.914 |
| Bayes, ridge prior (engine) | 36551.0 | 0.871 | 0.799 | 0.956 |
| oracle, same cap | 40567.0 | 1.0 | 1.0 | 1.0 |
| oracle, no cap | 67879.0 | 1.519 | 1.063 | 2.476 |

Engine minus raw rule, per world (EUR): mean 1556, 5th-95th percentile 119 to 3394; engine better in 100% of worlds.  
Engine minus flat-prior Bayes: mean 2531, 416 to 4396; better in 95% of worlds.

## Parameter recovery and prior (abundant data)

| quantity | estimate mean | estimate sd | true |
|---|---|---|---|
| theta (CPC to bid) | 0.851 | 0.002 | 0.85 |
| epsilon (clicks to CPC) | 2.998 | 0.014 | 3.0 |
| prior out-of-sample R2 (held-out products) | 0.588 | 0.085 | nan |
| prior strength n0 | 60.995 | 6.571 | nan |

Share of keywords left unchanged as undecidable: 0.2%.

## Coverage of the 90% credible interval for each keyword's conversion rate

Share of keywords whose true (season-free) rate falls inside the interval. Target: 0.90.

Abundant data:

| clicks in history | engine | flat_prior |
|---|---|---|
| <=50 | 0.93 | 0.877 |
| 51-200 | 0.898 | 0.9 |
| 201-1000 | 0.899 | 0.895 |
| >1000 | 0.886 | 0.886 |

Sparse data:

| clicks in history | engine | flat_prior |
|---|---|---|
| <=50 | 0.899 | 0.913 |
| 51-200 | 0.902 | 0.9 |
| 201-1000 | 0.904 | 0.899 |
| >1000 | 0.872 | 0.856 |
