# noisy_profiles: results on one page

**Question.** How much of a user's long-term profile can be recovered from sparse, noisy event
streams, and how do standard recommenders hold up when part of the stream is noise or fake?

**Setup.**
- Data:
  - synthetic streams (3 seeds × 4,000 users, 1,200 items, 180 days), with known drifting
    preferences, 15 % accidental clicks and new items released over time;
  - MovieLens-1M (6,040 users, 1.0 M ratings).
- Split: a global time split (train / 10 % validation / 10 % test by event time), checked for
  leakage. Models are trained before `t_val` and scored at `t_test` without refitting.
- Models: popularity (all-time, last 30 days), BPR-MF, SASRec, TF-IDF+SVD text profiles in 5
  weightings, and a SASRec+text hybrid.
- Statistics: 95 % bootstrap CIs over users; sign-flip permutation tests with Holm correction.
- Cost: all local, CPU only, about 1.5 h; $0.

| | synthetic | MovieLens-1M |
|---|---|---|
| best NDCG@10 | BPR-MF / hybrid **0.074** [0.069, 0.079] | pop_recent **0.280** [0.265, 0.296] |
| popularity NDCG@10 | 0.035 [0.033, 0.038] | 0.261 [0.246, 0.277] |
| SASRec NDCG@10 | 0.073 [0.068, 0.078] | 0.248 [0.234, 0.263] |
| text profile NDCG@10 | 0.034 [0.031, 0.037] | 0.063 [0.056, 0.071] |
| SASRec drop at +30 % noise | **−21 %** (p = 0.012) | n.s. |
| BPR-MF drop at +30 % noise | **−17 %** (p = 0.012) | **−8 %** (p = 0.020) |
| users shown an attacked item, BPR-MF, 2 % shilling | 0.1 % → **2.6 %** | 0 % → 0 % |

**Findings.**

1. **CF wins on synthetic data and loses on MovieLens under a strict time split.**
   - Synthetic: BPR-MF and SASRec beat popularity by +0.039 NDCG@10 (p = 0.004).
   - MovieLens-1M: popularity over the last 30 days beats both, by 0.032–0.034.
   - On MovieLens, validation NDCG peaked after 1–2 epochs and fell with more training. I did not
     test other splits, so I cannot say how much of the gap the split protocol causes.
2. **Text profiles cover new items, not accuracy** (synthetic data).
   - They find 7–10 % of the test items that had no earlier interactions; BPR finds 0 % and SASRec
     3 %.
   - Their calibration KL is half of popularity's.
   - Their NDCG equals popularity's.
3. **Uniform click noise hurts the learned models and leaves counts unchanged.**
   - SASRec and BPR lose 17–21 % at +30 % noise on synthetic data, and BPR loses 8 % on MovieLens.
   - Popularity does not move.
4. **Shilling is invisible to accuracy metrics.**
   - A 2 % attack causes no significant NDCG change anywhere.
   - It raises attacked-item exposure 26-fold under BPR-MF on synthetic data.
   - Text profiles cannot be moved by it.
   - On MovieLens, 121 fake users were too few to reach any top-10.
5. **Denoising long-term profiles did not help.**
   - Against ground truth, time decay, decay + signal and robust trimming all slightly reduce the
     cosine to the true preference (−0.007 to −0.009, p < 0.001).
   - Engagement weighting is neutral.
   - A plain average already absorbs uniform noise: 0.738 → 0.740 at 30 % noise.

**Not shown by this work.**
- How these models rank under other splits or with tuning: SASRec and BPR got early stopping and
  nothing else.
- Training-seed variance: one training seed; synthetic results pool 3 data seeds.
- Behaviour against adaptive attackers: one fixed average-attack design.
- Whether the synthetic generator resembles any real log.

Limitations in full: [README § Limitations](README.md#limitations-and-simplifications). Tables:
[`results/report.md`](results/report.md).
