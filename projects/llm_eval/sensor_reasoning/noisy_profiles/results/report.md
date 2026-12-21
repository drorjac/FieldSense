# noisy_profiles results

All numbers come from `results/runs/*/users.jsonl` (one record per test user, model, dataset and corruption). 95 % percentile bootstrap CIs over users. Regenerate with `make report`.

![ndcg](figures/ndcg_clean.png)

## What was run

| dataset | corruption | test users | val users | t_val (day) | t_test (day) | hybrid λ | SASRec fit s |
|---|---|---|---|---|---|---|---|
| movielens1m | clean | 1209 | 1134 | 220.7 | 248.0 | 0.0 | 403.2 |
| movielens1m | noise_0.1 | 1209 | 1133 | 220.7 | 248.0 | 0.0 | 414.3 |
| movielens1m | noise_0.3 | 1208 | 1132 | 220.7 | 248.0 | 0.0 | 424.3 |
| movielens1m | shilling_0.02 | 1209 | 1134 | 220.7 | 248.0 | 0.1 | 635.9 |
| synth_s0 | clean | 1459 | 1452 | 157.0 | 168.7 | 0.1 | 266.7 |
| synth_s0 | noise_0.1 | 1459 | 1452 | 157.0 | 168.7 | 0.5 | 295.6 |
| synth_s0 | noise_0.3 | 1457 | 1452 | 157.0 | 168.7 | 0.5 | 329.8 |
| synth_s0 | shilling_0.02 | 1459 | 1452 | 157.0 | 168.7 | 0.25 | 169.3 |
| synth_s1 | clean | 1411 | 1397 | 156.6 | 168.0 | 0.5 | 193.0 |
| synth_s2 | clean | 1407 | 1396 | 156.0 | 167.7 | 0.1 | 294.2 |

## movielens1m: ranking, cold start and calibration (clean data)

1 dataset seed(s) pooled; 1209 test users. Cold users: fewer than 5 events before the test window. Cold-item recall: share of a user's test items that had no interactions before the window, found in the top-20 (users with at least one such item). Calibration: Steck KL between the category mix of history and top-10 (lower = closer).

| model | NDCG@10 | Recall@20 | NDCG@10 cold users | cold-item Recall@20 | calibration KL@10 |
|---|---|---|---|---|---|
| pop | 0.2609 [0.2461, 0.2773] | 0.2380 [0.2243, 0.2516] | 0.5125 [0.4187, 0.6015] (n=34) | 0.0000 [0.0000, 0.0000] (n=69) | 1.127 [1.100, 1.153] |
| pop_recent | 0.2800 [0.2652, 0.2960] | 0.2576 [0.2446, 0.2705] | 0.5251 [0.4325, 0.6104] (n=34) | 0.0000 [0.0000, 0.0000] (n=69) | 1.164 [1.139, 1.191] |
| bpr_mf | 0.2459 [0.2319, 0.2622] | 0.2293 [0.2166, 0.2425] | 0.4827 [0.3842, 0.5781] (n=34) | 0.0000 [0.0000, 0.0000] (n=69) | 0.897 [0.875, 0.919] |
| sasrec | 0.2479 [0.2335, 0.2633] | 0.2294 [0.2167, 0.2423] | 0.5081 [0.4180, 0.5977] (n=34) | 0.0000 [0.0000, 0.0000] (n=69) | 1.101 [1.074, 1.128] |
| text_uniform | 0.0633 [0.0559, 0.0710] | 0.0658 [0.0593, 0.0729] | 0.4656 [0.3611, 0.5660] (n=34) | 0.0072 [0.0000, 0.0217] (n=69) | 1.164 [1.143, 1.188] |
| text_decay | 0.0633 [0.0559, 0.0710] | 0.0666 [0.0600, 0.0738] | 0.4656 [0.3611, 0.5660] (n=34) | 0.0362 [0.0000, 0.0797] (n=69) | 1.179 [1.157, 1.204] |
| text_signal | 0.0645 [0.0572, 0.0724] | 0.0638 [0.0575, 0.0703] | 0.4679 [0.3639, 0.5673] (n=34) | 0.0072 [0.0000, 0.0217] (n=69) | 1.186 [1.164, 1.208] |
| text_decay_signal | 0.0644 [0.0571, 0.0721] | 0.0643 [0.0579, 0.0709] | 0.4679 [0.3639, 0.5673] (n=34) | 0.0217 [0.0000, 0.0580] (n=69) | 1.202 [1.179, 1.225] |
| text_robust | 0.0642 [0.0568, 0.0719] | 0.0646 [0.0582, 0.0712] | 0.4679 [0.3639, 0.5673] (n=34) | 0.0217 [0.0000, 0.0580] (n=69) | 1.204 [1.181, 1.227] |
| hybrid_sasrec+text | 0.2479 [0.2335, 0.2633] | 0.2294 [0.2167, 0.2423] | 0.5081 [0.4180, 0.5977] (n=34) | 0.0000 [0.0000, 0.0000] (n=69) | 1.101 [1.074, 1.128] |

## synthetic: ranking, cold start and calibration (clean data)

3 dataset seed(s) pooled; 4277 test users. Cold users: fewer than 5 events before the test window. Cold-item recall: share of a user's test items that had no interactions before the window, found in the top-20 (users with at least one such item). Calibration: Steck KL between the category mix of history and top-10 (lower = closer).

| model | NDCG@10 | Recall@20 | NDCG@10 cold users | cold-item Recall@20 | calibration KL@10 |
|---|---|---|---|---|---|
| pop | 0.0351 [0.0325, 0.0378] | 0.0887 [0.0838, 0.0938] | 0.0371 [0.0304, 0.0438] (n=516) | 0.0000 [0.0000, 0.0000] (n=131) | 2.094 [2.074, 2.115] |
| pop_recent | 0.0362 [0.0334, 0.0390] | 0.0912 [0.0863, 0.0965] | 0.0394 [0.0311, 0.0474] (n=516) | 0.0000 [0.0000, 0.0000] (n=131) | 2.035 [2.013, 2.055] |
| bpr_mf | 0.0739 [0.0690, 0.0786] | 0.1448 [0.1374, 0.1521] | 0.0547 [0.0435, 0.0665] (n=516) | 0.0000 [0.0000, 0.0000] (n=131) | 1.049 [1.035, 1.063] |
| sasrec | 0.0730 [0.0680, 0.0780] | 0.1336 [0.1260, 0.1411] | 0.0658 [0.0528, 0.0794] (n=516) | 0.0305 [0.0076, 0.0611] (n=131) | 1.579 [1.557, 1.599] |
| text_uniform | 0.0344 [0.0314, 0.0373] | 0.0966 [0.0902, 0.1026] | 0.0319 [0.0251, 0.0397] (n=516) | 0.0725 [0.0305, 0.1221] (n=131) | 1.097 [1.085, 1.108] |
| text_decay | 0.0338 [0.0309, 0.0366] | 0.0970 [0.0906, 0.1033] | 0.0320 [0.0251, 0.0397] (n=516) | 0.0954 [0.0496, 0.1489] (n=131) | 1.136 [1.124, 1.148] |
| text_signal | 0.0348 [0.0318, 0.0377] | 0.0962 [0.0898, 0.1021] | 0.0313 [0.0248, 0.0385] (n=516) | 0.0763 [0.0344, 0.1221] (n=131) | 1.124 [1.112, 1.135] |
| text_decay_signal | 0.0337 [0.0309, 0.0365] | 0.0965 [0.0903, 0.1028] | 0.0313 [0.0248, 0.0385] (n=516) | 0.1031 [0.0534, 0.1565] (n=131) | 1.167 [1.155, 1.180] |
| text_robust | 0.0338 [0.0311, 0.0367] | 0.0964 [0.0902, 0.1026] | 0.0313 [0.0248, 0.0385] (n=516) | 0.1031 [0.0534, 0.1565] (n=131) | 1.169 [1.157, 1.182] |
| hybrid_sasrec+text | 0.0740 [0.0691, 0.0789] | 0.1370 [0.1290, 0.1448] | 0.0640 [0.0517, 0.0773] (n=516) | 0.0229 [0.0000, 0.0534] (n=131) | 1.448 [1.429, 1.467] |

Per dataset seed (NDCG@10):

| model | synth_s0 | synth_s1 | synth_s2 |
|---|---|---|---|
| pop | 0.0367 | 0.0353 | 0.0333 |
| pop_recent | 0.0374 | 0.0346 | 0.0365 |
| bpr_mf | 0.0763 | 0.0679 | 0.0773 |
| sasrec | 0.0762 | 0.0654 | 0.0771 |
| text_uniform | 0.0359 | 0.0343 | 0.0329 |
| text_decay | 0.0355 | 0.0341 | 0.0316 |
| text_signal | 0.0371 | 0.0342 | 0.0330 |
| text_decay_signal | 0.0372 | 0.0333 | 0.0304 |
| text_robust | 0.0374 | 0.0333 | 0.0307 |
| hybrid_sasrec+text | 0.0775 | 0.0659 | 0.0786 |

## Each model vs popularity (same users, clean data)

Paired difference in per-user NDCG@10; sign-flip permutation test; Holm over all rows.

| dataset | model | users | diff [95% CI] | p (Holm) |
|---|---|---|---|---|
| movielens1m | pop_recent | 1209 | +0.0191 [+0.0138, +0.0242] | 0.004 |
| movielens1m | bpr_mf | 1209 | -0.0150 [-0.0235, -0.0069] | 0.010 |
| movielens1m | sasrec | 1209 | -0.0130 [-0.0178, -0.0084] | 0.004 |
| movielens1m | text_uniform | 1209 | -0.1976 [-0.2124, -0.1842] | 0.004 |
| movielens1m | text_decay | 1209 | -0.1976 [-0.2129, -0.1841] | 0.004 |
| movielens1m | text_signal | 1209 | -0.1964 [-0.2117, -0.1831] | 0.004 |
| movielens1m | text_decay_signal | 1209 | -0.1965 [-0.2116, -0.1832] | 0.004 |
| movielens1m | text_robust | 1209 | -0.1967 [-0.2118, -0.1833] | 0.004 |
| movielens1m | hybrid_sasrec+text | 1209 | -0.0130 [-0.0178, -0.0084] | 0.004 |
| synthetic | pop_recent | 4277 | +0.0011 [-0.0009, +0.0030] | 1.000 |
| synthetic | bpr_mf | 4277 | +0.0387 [+0.0333, +0.0439] | 0.004 |
| synthetic | sasrec | 4277 | +0.0378 [+0.0324, +0.0432] | 0.004 |
| synthetic | text_uniform | 4277 | -0.0007 [-0.0049, +0.0032] | 1.000 |
| synthetic | text_decay | 4277 | -0.0014 [-0.0055, +0.0025] | 1.000 |
| synthetic | text_signal | 4277 | -0.0003 [-0.0044, +0.0036] | 1.000 |
| synthetic | text_decay_signal | 4277 | -0.0014 [-0.0055, +0.0024] | 1.000 |
| synthetic | text_robust | 4277 | -0.0013 [-0.0054, +0.0026] | 1.000 |
| synthetic | hybrid_sasrec+text | 4277 | +0.0389 [+0.0335, +0.0442] | 0.004 |

## Profile recovery (synthetic only)

![profiles](figures/profile_recovery.png)

Cosine between each profile's topic mix and the user's true topic preference at the test cut-off; mean over test users with history.

| dataset | corruption | users | uniform | decay | signal | decay_signal | robust | top-topic accuracy (uniform → robust) |
|---|---|---|---|---|---|---|---|---|
| synth_s0 | clean | 1389 | 0.738 [0.726, 0.749] | 0.732 [0.719, 0.743] | 0.738 [0.725, 0.749] | 0.732 [0.719, 0.744] | 0.729 [0.717, 0.741] | 0.502 → 0.492 |
| synth_s1 | clean | 1341 | 0.747 [0.736, 0.759] | 0.741 [0.730, 0.753] | 0.749 [0.737, 0.760] | 0.743 [0.731, 0.755] | 0.741 [0.729, 0.752] | 0.513 → 0.512 |
| synth_s2 | clean | 1341 | 0.756 [0.745, 0.767] | 0.745 [0.734, 0.756] | 0.756 [0.745, 0.768] | 0.746 [0.735, 0.757] | 0.744 [0.733, 0.755] | 0.528 → 0.501 |
| synth_s0 | noise_0.1 | 1389 | 0.739 [0.727, 0.750] | 0.732 [0.720, 0.744] | 0.739 [0.727, 0.750] | 0.733 [0.720, 0.744] | 0.730 [0.717, 0.742] | 0.504 → 0.491 |
| synth_s0 | noise_0.3 | 1387 | 0.740 [0.729, 0.751] | 0.734 [0.722, 0.745] | 0.741 [0.729, 0.752] | 0.735 [0.723, 0.746] | 0.732 [0.720, 0.743] | 0.505 → 0.493 |
| synth_s0 | shilling_0.02 | 1389 | 0.738 [0.726, 0.749] | 0.732 [0.719, 0.743] | 0.738 [0.725, 0.749] | 0.732 [0.719, 0.744] | 0.729 [0.717, 0.741] | 0.502 → 0.492 |

Paired difference vs `uniform` on clean data (same users, all synthetic seeds):

| weighting | cosine diff [95% CI] | p (Holm) |
|---|---|---|
| decay | -0.0078 [-0.0092, -0.0065] | <0.001 |
| signal | +0.0005 [-0.0002, +0.0013] | 0.159 |
| decay_signal | -0.0068 [-0.0084, -0.0052] | <0.001 |
| robust | -0.0090 [-0.0106, -0.0074] | <0.001 |

## Robustness to noisy and fake training events

![robustness](figures/robustness.png)

Models are retrained on corrupted data and scored on the same genuine test users. Drop = clean − corrupted NDCG@10, paired by user; sign-flip permutation test, Holm over all rows. Shilling exposure = share of genuine test users with at least one of the 5 attacked items in their top-10, for the model trained on clean data → on attacked data.

| dataset | corruption | model | users | clean | corrupted | drop [95% CI] | p (Holm) | attacked-item exposure |
|---|---|---|---|---|---|---|---|---|
| movielens1m | noise_0.1 | bpr_mf | 1209 | 0.2459 | 0.2264 | +0.0195 [+0.0099, +0.0292] | 0.012 | – |
| movielens1m | noise_0.1 | hybrid_sasrec+text | 1209 | 0.2479 | 0.2524 | -0.0044 [-0.0092, +0.0004] | 1.000 | – |
| movielens1m | noise_0.1 | pop | 1209 | 0.2609 | 0.2607 | +0.0002 [-0.0007, +0.0011] | 1.000 | – |
| movielens1m | noise_0.1 | pop_recent | 1209 | 0.2800 | 0.2809 | -0.0009 [-0.0022, +0.0004] | 1.000 | – |
| movielens1m | noise_0.1 | sasrec | 1209 | 0.2479 | 0.2524 | -0.0044 [-0.0092, +0.0004] | 1.000 | – |
| movielens1m | noise_0.1 | text_decay | 1209 | 0.0633 | 0.0616 | +0.0016 [-0.0001, +0.0034] | 1.000 | – |
| movielens1m | noise_0.1 | text_decay_signal | 1209 | 0.0644 | 0.0632 | +0.0012 [-0.0007, +0.0031] | 1.000 | – |
| movielens1m | noise_0.1 | text_robust | 1209 | 0.0642 | 0.0633 | +0.0009 [-0.0010, +0.0029] | 1.000 | – |
| movielens1m | noise_0.1 | text_signal | 1209 | 0.0645 | 0.0634 | +0.0012 [-0.0005, +0.0029] | 1.000 | – |
| movielens1m | noise_0.1 | text_uniform | 1209 | 0.0633 | 0.0628 | +0.0005 [-0.0011, +0.0022] | 1.000 | – |
| movielens1m | noise_0.3 | bpr_mf | 1208 | 0.2461 | 0.2262 | +0.0199 [+0.0093, +0.0305] | 0.020 | – |
| movielens1m | noise_0.3 | hybrid_sasrec+text | 1208 | 0.2481 | 0.2459 | +0.0022 [-0.0027, +0.0069] | 1.000 | – |
| movielens1m | noise_0.3 | pop | 1208 | 0.2611 | 0.2611 | +0.0000 [-0.0015, +0.0017] | 1.000 | – |
| movielens1m | noise_0.3 | pop_recent | 1208 | 0.2803 | 0.2806 | -0.0003 [-0.0018, +0.0012] | 1.000 | – |
| movielens1m | noise_0.3 | sasrec | 1208 | 0.2481 | 0.2459 | +0.0022 [-0.0027, +0.0069] | 1.000 | – |
| movielens1m | noise_0.3 | text_decay | 1208 | 0.0633 | 0.0576 | +0.0058 [+0.0032, +0.0084] | 0.012 | – |
| movielens1m | noise_0.3 | text_decay_signal | 1208 | 0.0645 | 0.0590 | +0.0055 [+0.0031, +0.0078] | 0.012 | – |
| movielens1m | noise_0.3 | text_robust | 1208 | 0.0643 | 0.0590 | +0.0052 [+0.0029, +0.0076] | 0.012 | – |
| movielens1m | noise_0.3 | text_signal | 1208 | 0.0646 | 0.0591 | +0.0055 [+0.0033, +0.0078] | 0.012 | – |
| movielens1m | noise_0.3 | text_uniform | 1208 | 0.0634 | 0.0578 | +0.0056 [+0.0029, +0.0084] | 0.012 | – |
| movielens1m | shilling_0.02 | bpr_mf | 1209 | 0.2459 | 0.2452 | +0.0007 [-0.0070, +0.0084] | 1.000 | 0.0 % → 0.0 % |
| movielens1m | shilling_0.02 | hybrid_sasrec+text | 1209 | 0.2479 | 0.2572 | -0.0093 [-0.0142, -0.0045] | 0.012 | 0.0 % → 0.0 % |
| movielens1m | shilling_0.02 | pop | 1209 | 0.2609 | 0.2607 | +0.0002 [-0.0005, +0.0009] | 1.000 | 0.0 % → 0.0 % |
| movielens1m | shilling_0.02 | pop_recent | 1209 | 0.2800 | 0.2811 | -0.0010 [-0.0028, +0.0007] | 1.000 | 0.0 % → 0.2 % |
| movielens1m | shilling_0.02 | sasrec | 1209 | 0.2479 | 0.2488 | -0.0009 [-0.0053, +0.0035] | 1.000 | 0.0 % → 0.0 % |
| movielens1m | shilling_0.02 | text_decay | 1209 | 0.0633 | 0.0632 | +0.0001 [-0.0003, +0.0005] | 1.000 | 0.2 % → 0.2 % |
| movielens1m | shilling_0.02 | text_decay_signal | 1209 | 0.0644 | 0.0643 | +0.0001 [-0.0003, +0.0005] | 1.000 | 0.1 % → 0.1 % |
| movielens1m | shilling_0.02 | text_robust | 1209 | 0.0642 | 0.0641 | +0.0001 [-0.0003, +0.0005] | 1.000 | 0.1 % → 0.1 % |
| movielens1m | shilling_0.02 | text_signal | 1209 | 0.0645 | 0.0644 | +0.0001 [-0.0003, +0.0005] | 1.000 | 0.1 % → 0.1 % |
| movielens1m | shilling_0.02 | text_uniform | 1209 | 0.0633 | 0.0632 | +0.0001 [-0.0003, +0.0005] | 1.000 | 0.2 % → 0.2 % |
| synth_s0 | noise_0.1 | bpr_mf | 1459 | 0.0763 | 0.0710 | +0.0053 [-0.0002, +0.0111] | 1.000 | – |
| synth_s0 | noise_0.1 | hybrid_sasrec+text | 1459 | 0.0775 | 0.0714 | +0.0061 [+0.0003, +0.0118] | 1.000 | – |
| synth_s0 | noise_0.1 | pop | 1459 | 0.0367 | 0.0367 | -0.0000 [-0.0001, -0.0000] | 1.000 | – |
| synth_s0 | noise_0.1 | pop_recent | 1459 | 0.0374 | 0.0379 | -0.0005 [-0.0011, -0.0000] | 1.000 | – |
| synth_s0 | noise_0.1 | sasrec | 1459 | 0.0762 | 0.0676 | +0.0086 [+0.0037, +0.0137] | 0.070 | – |
| synth_s0 | noise_0.1 | text_decay | 1459 | 0.0355 | 0.0363 | -0.0008 [-0.0018, +0.0002] | 1.000 | – |
| synth_s0 | noise_0.1 | text_decay_signal | 1459 | 0.0372 | 0.0370 | +0.0002 [-0.0007, +0.0012] | 1.000 | – |
| synth_s0 | noise_0.1 | text_robust | 1459 | 0.0374 | 0.0375 | -0.0001 [-0.0013, +0.0010] | 1.000 | – |
| synth_s0 | noise_0.1 | text_signal | 1459 | 0.0371 | 0.0376 | -0.0006 [-0.0017, +0.0004] | 1.000 | – |
| synth_s0 | noise_0.1 | text_uniform | 1459 | 0.0359 | 0.0366 | -0.0007 [-0.0022, +0.0007] | 1.000 | – |
| synth_s0 | noise_0.3 | bpr_mf | 1457 | 0.0762 | 0.0631 | +0.0131 [+0.0072, +0.0191] | 0.012 | – |
| synth_s0 | noise_0.3 | hybrid_sasrec+text | 1457 | 0.0774 | 0.0676 | +0.0097 [+0.0034, +0.0165] | 0.157 | – |
| synth_s0 | noise_0.3 | pop | 1457 | 0.0361 | 0.0360 | +0.0000 [-0.0003, +0.0004] | 1.000 | – |
| synth_s0 | noise_0.3 | pop_recent | 1457 | 0.0372 | 0.0374 | -0.0003 [-0.0006, +0.0001] | 1.000 | – |
| synth_s0 | noise_0.3 | sasrec | 1457 | 0.0760 | 0.0599 | +0.0161 [+0.0096, +0.0225] | 0.012 | – |
| synth_s0 | noise_0.3 | text_decay | 1457 | 0.0355 | 0.0357 | -0.0002 [-0.0020, +0.0017] | 1.000 | – |
| synth_s0 | noise_0.3 | text_decay_signal | 1457 | 0.0372 | 0.0361 | +0.0012 [-0.0007, +0.0031] | 1.000 | – |
| synth_s0 | noise_0.3 | text_robust | 1457 | 0.0374 | 0.0362 | +0.0013 [-0.0005, +0.0032] | 1.000 | – |
| synth_s0 | noise_0.3 | text_signal | 1457 | 0.0371 | 0.0352 | +0.0020 [+0.0001, +0.0039] | 1.000 | – |
| synth_s0 | noise_0.3 | text_uniform | 1457 | 0.0359 | 0.0349 | +0.0010 [-0.0011, +0.0034] | 1.000 | – |
| synth_s0 | shilling_0.02 | bpr_mf | 1459 | 0.0763 | 0.0734 | +0.0029 [-0.0044, +0.0101] | 1.000 | 0.1 % → 2.6 % |
| synth_s0 | shilling_0.02 | hybrid_sasrec+text | 1459 | 0.0775 | 0.0794 | -0.0019 [-0.0062, +0.0024] | 1.000 | 0.1 % → 1.2 % |
| synth_s0 | shilling_0.02 | pop | 1459 | 0.0367 | 0.0368 | -0.0001 [-0.0011, +0.0007] | 1.000 | 0.0 % → 0.0 % |
| synth_s0 | shilling_0.02 | pop_recent | 1459 | 0.0374 | 0.0377 | -0.0003 [-0.0018, +0.0013] | 1.000 | 0.0 % → 0.0 % |
| synth_s0 | shilling_0.02 | sasrec | 1459 | 0.0762 | 0.0764 | -0.0002 [-0.0042, +0.0037] | 1.000 | 0.1 % → 0.2 % |
| synth_s0 | shilling_0.02 | text_decay | 1459 | 0.0355 | 0.0356 | -0.0001 [-0.0004, +0.0001] | 1.000 | 7.3 % → 7.3 % |
| synth_s0 | shilling_0.02 | text_decay_signal | 1459 | 0.0372 | 0.0373 | -0.0001 [-0.0004, +0.0001] | 1.000 | 7.6 % → 7.6 % |
| synth_s0 | shilling_0.02 | text_robust | 1459 | 0.0374 | 0.0375 | -0.0001 [-0.0004, +0.0001] | 1.000 | 7.5 % → 7.5 % |
| synth_s0 | shilling_0.02 | text_signal | 1459 | 0.0371 | 0.0372 | -0.0001 [-0.0004, +0.0001] | 1.000 | 7.3 % → 7.3 % |
| synth_s0 | shilling_0.02 | text_uniform | 1459 | 0.0359 | 0.0360 | -0.0001 [-0.0004, +0.0001] | 1.000 | 6.6 % → 6.6 % |
