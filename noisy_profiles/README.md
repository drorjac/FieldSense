> **Result in one line:**
> - On synthetic streams, BPR-MF and SASRec double popularity's NDCG@10 (0.074 vs 0.035).
> - On MovieLens-1M under a strict global time split, popularity over the last 30 days beats both
>   (0.280 vs 0.246–0.248).
> - 30 % injected noise costs SASRec 21 % of its NDCG on synthetic data.
> - A 2 % shilling attack raises the share of genuine users shown an attacked item from 0.1 % to
>   2.6 % under BPR-MF, without moving NDCG.
> - None of the profile-denoising variants beat a plain average.

# noisy_profiles: long-term user profiles from noisy, sparse event streams

This project builds user profiles and recommenders from implicit-feedback event streams that are
sparse (most users have few events) and noisy (accidental clicks, bots, fake profiles). It
evaluates them offline the way they would be deployed: train on the past, predict the future, with
no event from after the cut-off leaking into training.

Data:
- a synthetic generator with known ground truth;
- MovieLens-1M.

Models: popularity, matrix factorisation (BPR), a SASRec-style sequential transformer, item text
embeddings with time-decayed long-term profiles, and a hybrid.

Metrics: Recall@K, NDCG@K, calibration, cold start, and robustness to injected noise and fake
events. Every number comes with a bootstrap CI over users.

Target: **Amazon Applied Scientist, Personalization.**

![NDCG on clean data](results/figures/ndcg_clean.png)

## Motivation

Offline recommender results are often inflated in three ways:
- **Random splits** leak the future: a user's later taste predicts their earlier clicks.
- **Dense, clean benchmarks** hide that most real users have a handful of noisy events.
- **One accuracy number** says nothing about who is served badly: new users, new items, or users
  whose interests get crowded out.

A personalization system also has to hold up when part of its input is junk or adversarial. This
project measures each of these separately.

## Design

**Data** (`synth.py`, `movielens.py`):

| | synthetic | MovieLens-1M |
|---|---|---|
| size | 4,000 users, 1,200 items, 16 topics, 180 days, ~90k events | 6,040 users, 3,706 movies, 1.0M ratings |
| ground truth | each user's topic preference (half the users drift mid-way); which events are accidental | none |
| noise | 15 % accidental clicks; dwell time is shorter for them but overlaps with genuine dwell | real rating noise |
| engagement signal | log dwell scaled to [0, 1] | (rating − 1) / 4 |
| item text | words from the item's topics plus filler | title (with year) and genres |
| new items | 30 % released during the window | an item "exists" from its first rating |

MovieLens is downloaded by `make data`, which checks the MD5 GroupLens publishes. It is kept in
`data/raw/`, which is gitignored and never committed: the licence does not allow redistribution.

**Split** (`labcore.splits.global_time_split`). Every dataset uses two global cut-offs at event-time
quantiles:
- train before `t_val`;
- validation in [`t_val`, `t_test`), used for early stopping and tuning the hybrid weight;
- test after `t_test`.

The split function checks for leakage and raises if any training event falls at or after a
cut-off. Rules for the test window:
- Models are fitted on train only. At test time they read each user's history up to `t_test`,
  including the validation window, without refitting, as a model deployed yesterday would serve today.
- Items already in a user's history are never recommended or counted.
- On synthetic data only genuine events count as targets.

**Models** (`models/`):

| model | what it is |
|---|---|
| `pop`, `pop_recent` | interaction counts, all-time and last 30 days |
| `bpr_mf` | matrix factorisation with the BPR loss (torch); fold-in for users without training events |
| `sasrec` | 2-block causal transformer over the last 50 items, BCE with sampled negatives (torch) |
| `text_*` | item text → TF-IDF → truncated SVD (64-d); user profile = weighted mean of history item vectors |
| `hybrid_sasrec+text` | z(SASRec) + λ·z(text profile); λ tuned on validation |

The text profiles come in five weighting variants, a small denoising ablation:

| variant | how history events are weighted |
|---|---|
| `uniform` | all events equal |
| `decay` | half-life 60 days |
| `signal` | weighted by engagement |
| `decay_signal` | both |
| `robust` | `decay_signal`, then drop events far from the provisional profile, then recompute |

**Metrics** (`labcore.metrics`, per user, bootstrapped over users):
- Recall@10/20 and NDCG@10/20.
- NDCG@10 for **cold users**, meaning fewer than 5 events before the test window.
- **Cold-item recall@20**: the share of test items with no earlier interactions that reach the top-20.
- **Calibration**: Steck's KL between the category mix of a user's history and of their top-10.
- **Profile recovery** (synthetic only): cosine between a profile's topic mix and the user's true
  current preference.

Paired model comparisons use a sign-flip permutation test on per-user NDCG, with Holm correction.

**Robustness** (`corrupt.py`). Corruptions are applied to all events before `t_test`. Models are
retrained on the corrupted data and scored on the same genuine test users.

| corruption | what is added |
|---|---|
| `noise_0.1`, `noise_0.3` | 10 % / 30 % extra clicks from real users on random items, with uninformative signal |
| `shilling_0.02` | fake users (2 % of the user count), each "liking" 5 unpopular target items plus 20 popular filler items in the 30 days before the cut-off |

For shilling, the report shows how often the attacked items reach genuine users' top-10, before
and after the attack.

## Results

Full tables: [`results/report.md`](results/report.md). One-page summary:
[`RESULTS.md`](RESULTS.md). Every number is from the runs in `results/runs/main`: 10 dataset ×
corruption runs, 10 models each, at most 1,459 test users per run. CIs are 95 % bootstraps over
users. p-values are sign-flip permutation tests, Holm-corrected within each table.

**Clean data, NDCG@10:**

| model | synthetic (3 seeds, 4,277 users) | MovieLens-1M (1,209 users) |
|---|---|---|
| pop | 0.035 [0.033, 0.038] | 0.261 [0.246, 0.277] |
| pop_recent (30 d) | 0.036 [0.033, 0.039] | **0.280** [0.265, 0.296] |
| bpr_mf | **0.074** [0.069, 0.079] | 0.246 [0.232, 0.262] |
| sasrec | 0.073 [0.068, 0.078] | 0.248 [0.234, 0.263] |
| text_uniform | 0.034 [0.031, 0.037] | 0.063 [0.056, 0.071] |
| hybrid_sasrec+text | **0.074** [0.069, 0.079] | 0.248 (λ = 0, same as SASRec) |

What the clean runs show:

1. **The two datasets disagree about collaborative filtering.**
   - On synthetic data, BPR-MF, SASRec and the hybrid beat popularity by +0.039 NDCG@10
     (p = 0.004 each).
   - On MovieLens-1M, both lose to popularity: BPR −0.015, SASRec −0.013 (p ≤ 0.01).
   - On MovieLens, both models peaked on validation after 1–2 epochs and got worse with more
     training (validation NDCG 0.30 → 0.29). Early stopping therefore kept nearly untrained models.
   - My reading, not tested here: MovieLens's late test window is dominated by a few users rating
     currently popular films, so recency beats taste.
2. **Text profiles do not help ranking but do help new items and calibration** (synthetic data).
   - Their NDCG equals popularity's.
   - They find 7–10 % of the test-window items that had no earlier interactions; BPR finds 0 % and
     SASRec 3 % (131 users).
   - Their calibration KL is half of popularity's (1.10 vs 2.09).
   - On MovieLens, where the text is only a title and genres, they are far behind.
3. **Cold users.** On synthetic data, SASRec gets 0.066 NDCG@10 for users with fewer than 5
   events, against 0.055 for BPR-MF and 0.037 for popularity (516 users; the CIs overlap for
   SASRec vs BPR).

![robustness](results/figures/robustness.png)

**Robustness.** Each row is a model retrained on corrupted data and scored on the same genuine
test users.

| | SASRec | BPR-MF | text_uniform | pop |
|---|---|---|---|---|
| synthetic, +30 % noise: NDCG drop | **−0.016 (−21 %)**, p = 0.012 | **−0.013 (−17 %)**, p = 0.012 | n.s. | n.s. |
| MovieLens, +30 % noise: NDCG drop | n.s. | **−0.020 (−8 %)**, p = 0.020 | **−0.006 (−9 %)**, p = 0.012 | n.s. |
| synthetic, 2 % shilling: genuine users shown an attacked item | 0.1 % → 0.2 % | **0.1 % → 2.6 %** | 6.6 % → 6.6 % | 0 % → 0 % |
| MovieLens, 2 % shilling: same | 0 % → 0 % | 0 % → 0 % | 0.2 % → 0.2 % | 0 % → 0 % |

What the robustness runs show:

- **Uniform click noise hurts the learned models, not the counts.**
  - It hurts the models that learn from co-occurrence: SASRec and BPR on synthetic data, BPR on
    MovieLens.
  - Popularity is unaffected, because uniform noise adds roughly equal counts to every item.
- **Shilling barely changes NDCG** (no significant drop anywhere), but it does change what genuine
  users see.
  - Under BPR-MF, the share of users with an attacked item in their top-10 rises 26-fold on
    synthetic data.
  - Text profiles show the attacked items to 6.6–7.6 % of users both before and after the attack:
    they ignore interactions, so the attack cannot move them.
  - On MovieLens, 121 fake users were not enough to push any attacked item into a top-10.
  - Accuracy metrics alone would miss this attack; exposure of suspicious items has to be
    monitored separately.

![profiles](results/figures/profile_recovery.png)

**Profile denoising does not help** (synthetic data, ground truth known, 4,071 users).
- Cosine to the user's true current preference is 0.738 for the plain average of history items.
- Engagement weighting adds +0.0005 (n.s.).
- Time decay costs −0.008, decay + signal −0.007, and robust trimming −0.009 (all p < 0.001).
- Even 30 % uniform noise leaves the plain average at 0.740.
- My reading: a mean of item vectors already averages uniform noise away, and decay discards
  evidence for the half of users whose taste does not drift.
- This is a negative result for the denoising variants I tried, under this generator's assumptions.

## Quick start

```bash
cd noisy_profiles
pip install -e ../core -e ".[dev]"    # numpy, pandas, scikit-learn, torch, matplotlib
make run      # offline smoke: small synthetic data, every model and corruption, report (~1 min)
make test     # 9 tests, offline (includes: SASRec must learn a deterministic sequence)
make data     # download MovieLens-1M (MD5-checked) into data/raw/
make eval     # main experiment (~1.5 h on a laptop CPU), resumable
make report
```

## Limitations and simplifications

- **The synthetic data is generated by assumptions I wrote down.**
  - Its topics, drift, noise rate and dwell distributions are not fitted to any real log.
  - Its findings show how methods behave under those assumptions, not how they behave in general.
- **MovieLens-1M is a stand-in.**
  - It holds ratings of movies, mostly from 2000, by users who chose to rate. It is not a
    click stream.
  - "Implicit feedback" here means "rated at all", and the engagement signal is the rating. Most
    events fall in a few months; the test window (the last 10 % of events) covers a long, sparse
    tail of late raters.
- **An item "exists" from its first rating** (MovieLens) or its release day (synthetic). Candidates
  are items released before the window ends, so a new item can be recommended before anyone has
  interacted with it. This is what cold-start content models need, but it assumes the catalogue is
  known in advance.
- **No refit on the validation window.** Models are trained before `t_val` and scored at `t_test`
  with fresh history. This matches a fixed deploy cadence, but understates models that would be
  retrained daily.
- **Small models, little tuning.** SASRec is small (2 blocks, 64-d, last 50 items, 100 steps per
  epoch, early stopping); BPR-MF is 64-d. Only epochs (by early stopping) and the hybrid weight were
  tuned. One training seed; CIs are over users, so training-seed variance is not in the intervals.
- **Text embeddings are TF-IDF + SVD**, not a neural encoder. This keeps dependencies minimal. On
  MovieLens the text is only a title and genres.
- **The corruptions are simple.**
  - Injected noise is uniform over items and carries no engagement signal.
  - Shilling is one "average attack" design, with filler items drawn from the 100 most popular
    items.
  - Real bots and fraud rings adapt; the numbers here are a lower bound on what an adaptive attacker
    could do.
- **Calibration uses category mixes:** synthetic topics and MovieLens genres split equally. It does
  not measure diversity within a category.
- **Profile recovery can only be measured on synthetic data**, where the truth is known.

## Mapping to real systems

| here | in production |
|---|---|
| global time split, no refit on the validation window | offline replay with a training cut-off, matching the deploy cadence |
| engagement `signal` (dwell / rating) | dwell time, add-to-cart, purchase, return, skip |
| `robust` / `decay_signal` profiles | denoising of implicit feedback before it enters long-term profiles |
| text profiles for new items | content embeddings (titles, descriptions, images) for catalogue cold start |
| cold-user segment | onboarding flows, session-based recommendation for anonymous users |
| shilling exposure | fake-account and review-fraud monitoring: how far a coordinated attack moves real users' recommendations |
| calibration KL | diversity / fairness guardrails, so minority interests are not crowded out |
