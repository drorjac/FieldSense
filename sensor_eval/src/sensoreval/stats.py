"""Statistics now live in the shared core (labcore.stats); re-exported here for existing imports."""

from labcore.stats import (
    binom_two_sided_half,
    bootstrap_mean_ci,
    brier,
    cluster_bootstrap_mean_ci,
    cohen_kappa,
    ece,
    holm,
    mcnemar_exact,
    paired_bootstrap_diff_ci,
    reliability_bins,
)

__all__ = ["binom_two_sided_half", "bootstrap_mean_ci", "brier", "cluster_bootstrap_mean_ci", "cohen_kappa", "ece",
           "holm", "mcnemar_exact", "paired_bootstrap_diff_ci", "reliability_bins"]
