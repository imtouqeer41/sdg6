# Table 2: Spatial Lag (SAR) Econometric Model & Weight-Matrix Robustness (2024 WQI)

_Maximum-Likelihood SAR estimates and Global Moran's I evaluated on the identical n = 364 connected monitored districts._

| specification | n_districts | rho | total_spillover_multiplier | direct_multiplier | indirect_spillover_multiplier | beta_intercept | beta_log1p_pop_density | beta_urbanization_pct | log_likelihood | aic | lr_test_vs_ols | lr_p_value | morans_i | morans_p_value |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Primary: Queen Contiguity (100m buffer) | 364 | 0.4459 | 1.8047 | 1.0703 | 0.7344 | -0.8126 | 5.9209 | 0.1973 | -1649.32 | 3306.63 | 72.731 | 0.0 | 0.4467 | 0.001 |
| Robustness: k-Nearest Neighbors (k = 4) | 364 | 0.5109 | 2.0445 | 1.0763 | 0.9682 | -5.2871 | 5.8388 | 0.2082 | -1643.3 | 3294.59 | 84.77 | 0.0 | 0.4254 | 0.001 |
| Robustness: k-Nearest Neighbors (k = 6) | 364 | 0.5959 | 2.4746 | 1.0825 | 1.3922 | -11.3788 | 5.7931 | 0.2174 | -1640.47 | 3288.95 | 90.415 | 0.0 | 0.3737 | 0.001 |
