# Results (20 synthetic worlds per scenario)

Profit is the exact expected net profit over a 28-day horizon, in euro per world, scored with the true response functions. **Gap closed** is (policy - keep current bid) / (oracle same cap - keep current bid).

## abundant data, step cap 3x

| policy | mean_profit_eur | gap_closed_mean | gap_closed_p05 | gap_closed_p95 |
|---|---|---|---|---|
| keep current bid | 6224.0 | 0.0 | 0.0 | 0.0 |
| raw conversion rate | 33554.0 | 0.972 | 0.958 | 0.985 |
| Bayes, flat prior | 33534.0 | 0.971 | 0.956 | 0.985 |
| engine, gamma ignored | 26562.0 | 0.712 | 0.558 | 0.818 |
| Bayes, ridge prior (engine) | 33582.0 | 0.973 | 0.96 | 0.985 |
| oracle, same cap | 34289.0 | 1.0 | 1.0 | 1.0 |
| oracle, no cap | 51353.0 | 1.554 | 1.213 | 2.31 |

Engine minus raw rule, per world (EUR): mean 28, 5th-95th percentile -15 to 102; engine better in 65% of worlds.  
Engine minus flat-prior Bayes: mean 48, -9 to 127; better in 85% of worlds.  
Engine minus the engine that ignores gamma: mean 7020, 3247 to 9948; better in 100% of worlds.

## abundant data, step cap 10x

| policy | mean_profit_eur | gap_closed_mean | gap_closed_p05 | gap_closed_p95 |
|---|---|---|---|---|
| keep current bid | 6224.0 | 0.0 | 0.0 | 0.0 |
| raw conversion rate | 48860.0 | 0.952 | 0.916 | 0.978 |
| Bayes, flat prior | 48796.0 | 0.951 | 0.911 | 0.977 |
| engine, gamma ignored | -41681.0 | -1.203 | -2.184 | -0.483 |
| Bayes, ridge prior (engine) | 48997.0 | 0.956 | 0.925 | 0.978 |
| oracle, same cap | 50774.0 | 1.0 | 1.0 | 1.0 |
| oracle, no cap | 51353.0 | 1.012 | 1.0 | 1.033 |

Engine minus raw rule, per world (EUR): mean 137, 5th-95th percentile -14 to 320; engine better in 90% of worlds.  
Engine minus flat-prior Bayes: mean 201, 13 to 481; better in 95% of worlds.  
Engine minus the engine that ignores gamma: mean 90678, 47761 to 150800; better in 100% of worlds.

## sparse data, step cap 3x

| policy | mean_profit_eur | gap_closed_mean | gap_closed_p05 | gap_closed_p95 |
|---|---|---|---|---|
| keep current bid | 996.0 | 0.0 | 0.0 | 0.0 |
| raw conversion rate | 5075.0 | 0.903 | 0.856 | 0.937 |
| Bayes, flat prior | 4969.0 | 0.878 | 0.823 | 0.918 |
| engine, gamma ignored | 4155.0 | 0.684 | 0.525 | 0.809 |
| Bayes, ridge prior (engine) | 5173.0 | 0.925 | 0.899 | 0.959 |
| oracle, same cap | 5486.0 | 1.0 | 1.0 | 1.0 |
| oracle, no cap | 8217.0 | 1.554 | 1.213 | 2.31 |

Engine minus raw rule, per world (EUR): mean 98, 5th-95th percentile 8 to 178; engine better in 95% of worlds.  
Engine minus flat-prior Bayes: mean 204, 102 to 337; better in 100% of worlds.  
Engine minus the engine that ignores gamma: mean 1018, 571 to 1553; better in 100% of worlds.

## sparse data, step cap 10x

| policy | mean_profit_eur | gap_closed_mean | gap_closed_p05 | gap_closed_p95 |
|---|---|---|---|---|
| keep current bid | 996.0 | 0.0 | 0.0 | 0.0 |
| raw conversion rate | 7072.0 | 0.832 | 0.744 | 0.898 |
| Bayes, flat prior | 6845.0 | 0.797 | 0.685 | 0.881 |
| engine, gamma ignored | -5400.0 | -1.004 | -2.263 | -0.115 |
| Bayes, ridge prior (engine) | 7454.0 | 0.894 | 0.826 | 0.941 |
| oracle, same cap | 8124.0 | 1.0 | 1.0 | 1.0 |
| oracle, no cap | 8217.0 | 1.012 | 1.0 | 1.033 |

Engine minus raw rule, per world (EUR): mean 382, 5th-95th percentile 132 to 673; engine better in 100% of worlds.  
Engine minus flat-prior Bayes: mean 609, 234 to 1062; better in 100% of worlds.  
Engine minus the engine that ignores gamma: mean 12853, 5862 to 30042; better in 100% of worlds.

## Parameter recovery and prior (abundant data)

| quantity | estimate mean | estimate sd | true |
|---|---|---|---|
| theta (CPC to bid) | 0.851 | 0.002 | 0.85 |
| epsilon (clicks to CPC) | 2.998 | 0.014 | 3.0 |
| gamma (conversion rate to bid) | -0.301 | 0.01 | -0.3 |
| prior out-of-sample R2 (held-out products) | 0.588 | 0.086 | nan |
| prior strength n0 | 60.051 | 6.274 | nan |

Share of keywords left unchanged as undecidable: 0.2%.

## Coverage of the 90% credible interval for each keyword's conversion rate

Share of keywords whose true (season-free) rate falls inside the interval. Target: 0.90.

Abundant data:

| clicks in history | engine | flat_prior |
|---|---|---|
| <=50 | 0.924 | 0.848 |
| 51-200 | 0.894 | 0.88 |
| 201-1000 | 0.882 | 0.88 |
| >1000 | 0.863 | 0.859 |

Sparse data:

| clicks in history | engine | flat_prior |
|---|---|---|
| <=50 | 0.899 | 0.901 |
| 51-200 | 0.895 | 0.884 |
| 201-1000 | 0.885 | 0.882 |
| >1000 | 0.856 | 0.88 |
