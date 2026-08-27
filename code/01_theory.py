"""
01_theory.py
============
Theoretical model of news selection from:
  "What is newsworthy? Theory and Evidence"
  American Economic Review: Insights 8(3): 354-73

The model considers a news outlet that chooses which events to cover.
Each event i has a latent newsworthiness score n_i. The outlet covers
event i if n_i >= theta (the coverage threshold). The threshold theta
is determined by the outlet's capacity k relative to the supply of events N:

    theta = F^{-1}(1 - k/N)

where F is the CDF of the newsworthiness distribution.

Key predictions:
  1. Coverage probability Pr(cover | x) is increasing in event characteristics x
  2. Coverage threshold theta rises with news supply N (news floods)
  3. Coverage probability falls with news supply N for a fixed event
  4. The relationship between event magnitude and coverage follows from
     the newsworthiness score's functional form

Outputs: figures/fig_theory_threshold.pdf
         figures/fig_theory_coverage_prob.pdf
         figures/fig_theory_comparative_statics.pdf
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy import stats
import os

# ─── Output directory ──────────────────────────────────────────────────────────
OUT = os.path.join(os.path.dirname(__file__), "..", "output", "figures")
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({
    "figure.dpi": 150,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.family": "serif",
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 13,
})

# ─── Model parameters ─────────────────────────────────────────────────────────
# Newsworthiness score: n_i = alpha * log(m_i) + epsilon_i
# where m_i is event magnitude and epsilon_i ~ logistic(0, 1)
ALPHA = 1.5      # sensitivity of newsworthiness to magnitude
CAPACITY = 0.15  # fraction of events the outlet can cover (k/N baseline)

# ─── Figure 1: Threshold model and coverage probability ───────────────────────
def plot_threshold_model():
    """Illustrate the threshold coverage rule."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    # Left panel: newsworthiness distribution and threshold
    ax = axes[0]
    x = np.linspace(-4, 8, 400)
    pdf = stats.norm.pdf(x, loc=2, scale=1.8)
    threshold = stats.norm.ppf(1 - CAPACITY, loc=2, scale=1.8)

    ax.plot(x, pdf, color="steelblue", lw=2, label="Newsworthiness distribution")
    ax.axvline(threshold, color="crimson", lw=1.8, linestyle="--",
               label=f"Coverage threshold $\\hat{{n}}$")
    ax.fill_between(x, pdf, where=(x >= threshold), alpha=0.25, color="crimson",
                    label="Covered events")
    ax.fill_between(x, pdf, where=(x < threshold), alpha=0.15, color="steelblue",
                    label="Uncovered events")
    ax.set_xlabel("Newsworthiness score $n_i$")
    ax.set_ylabel("Density")
    ax.set_title("(a) Threshold coverage rule")
    ax.legend(fontsize=9, loc="upper left")
    ax.text(threshold + 0.1, 0.005, f"$\\hat{{n}} = {threshold:.2f}$",
            color="crimson", fontsize=9)

    # Right panel: coverage probability as function of event magnitude
    ax = axes[1]
    magnitudes = np.linspace(0.1, 10, 200)
    # n_i = alpha * log(m_i) + eps, eps ~ logistic(0,1)
    # Pr(cover) = Pr(n_i >= theta) = Pr(eps >= theta - alpha*log(m)) = logistic(alpha*log(m) - theta)
    theta = stats.logistic.ppf(1 - CAPACITY)  # threshold in logistic scale
    cov_prob = stats.logistic.cdf(ALPHA * np.log(magnitudes) - theta)

    ax.plot(magnitudes, cov_prob, color="steelblue", lw=2.5)
    ax.axhline(CAPACITY, color="gray", lw=1, linestyle=":", label="Avg coverage rate")
    ax.set_xlabel("Event magnitude $m_i$")
    ax.set_ylabel("Coverage probability $\\Pr(\\text{covered} \\mid m_i)$")
    ax.set_title("(b) Coverage probability vs. magnitude")
    ax.legend(fontsize=9)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 1)

    plt.tight_layout()
    path = os.path.join(OUT, "fig_theory_threshold.pdf")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


# ─── Figure 2: Comparative statics – news supply (news floods/droughts) ───────
def plot_comparative_statics():
    """Show how coverage probability changes with news supply."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    magnitudes = np.linspace(0.1, 10, 300)
    capacities = [0.30, 0.15, 0.07]   # low supply, normal, high supply (flood)
    labels = ["Low news supply (drought)", "Normal supply", "High news supply (flood)"]
    colors = ["#2ca02c", "steelblue", "crimson"]

    # Left: coverage probability curves at different supply levels
    ax = axes[0]
    for cap, lab, col in zip(capacities, labels, colors):
        theta = stats.logistic.ppf(1 - cap)
        cov_prob = stats.logistic.cdf(ALPHA * np.log(magnitudes) - theta)
        ax.plot(magnitudes, cov_prob, lw=2, color=col, label=lab)
    ax.set_xlabel("Event magnitude $m_i$")
    ax.set_ylabel("Coverage probability")
    ax.set_title("(a) News supply shifts coverage threshold")
    ax.legend(fontsize=9)
    ax.set_xlim(0, 10); ax.set_ylim(0, 1)

    # Right: for a given magnitude, coverage prob vs. news supply
    ax = axes[1]
    supply_range = np.linspace(0.02, 0.5, 200)
    for mag, style in [(1.0, "-."), (2.5, "-"), (5.0, "--")]:
        thetas = [stats.logistic.ppf(1 - s) for s in supply_range]
        probs = [stats.logistic.cdf(ALPHA * np.log(mag) - t) for t in thetas]
        ax.plot(supply_range, probs, lw=2, linestyle=style,
                label=f"Magnitude $m={mag}$")
    ax.set_xlabel("News supply (events per unit capacity)")
    ax.set_ylabel("Coverage probability")
    ax.set_title("(b) Coverage falls with news supply")
    ax.legend(fontsize=9)
    ax.set_xlim(0, 0.5); ax.set_ylim(0, 1)

    plt.tight_layout()
    path = os.path.join(OUT, "fig_theory_comparative_statics.pdf")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


# ─── Figure 3: Characterizing the newsworthy ──────────────────────────────────
def plot_newsworthiness_decomposition():
    """Decompose newsworthiness into its components."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    # Newsworthiness = f(magnitude, surprise, proximity, stakes)
    # Illustrate: surprise = |realization - prior|
    rng = np.random.default_rng(42)
    n_events = 1000
    prior_mean = 3.0
    realizations = rng.gamma(3, 1, n_events)
    surprise = np.abs(realizations - prior_mean)
    newsworthiness = 0.6 * np.log1p(realizations) + 0.8 * surprise + rng.normal(0, 0.3, n_events)
    theta = np.percentile(newsworthiness, 85)
    covered = newsworthiness >= theta

    # Left: newsworthiness vs. surprise
    ax = axes[0]
    ax.scatter(surprise[~covered], newsworthiness[~covered], alpha=0.2, s=8,
               color="steelblue", label="Not covered")
    ax.scatter(surprise[covered], newsworthiness[covered], alpha=0.4, s=8,
               color="crimson", label="Covered")
    ax.axhline(theta, color="gray", lw=1.2, linestyle="--", label="Coverage threshold")
    ax.set_xlabel("Surprise (|realization − prior|)")
    ax.set_ylabel("Newsworthiness score")
    ax.set_title("(a) Surprise raises newsworthiness")
    ax.legend(fontsize=9)

    # Right: coverage rate by surprise decile
    ax = axes[1]
    deciles = np.percentile(surprise, np.arange(10, 110, 10))
    bins = np.digitize(surprise, deciles)
    cov_rates = [covered[bins == b].mean() for b in range(1, 11)]
    centers = [np.median(surprise[bins == b]) for b in range(1, 11)]
    ax.bar(range(1, 11), cov_rates, color="steelblue", edgecolor="white", alpha=0.8)
    ax.set_xlabel("Surprise decile")
    ax.set_ylabel("Coverage rate")
    ax.set_title("(b) Coverage rate by surprise decile")
    ax.set_xticks(range(1, 11))
    ax.set_xticklabels([f"D{i}" for i in range(1, 11)], fontsize=8)

    plt.tight_layout()
    path = os.path.join(OUT, "fig_theory_coverage_prob.pdf")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


# ─── Figure 4: Social optimum vs. market equilibrium ─────────────────────────
def plot_welfare():
    """Compare market equilibrium coverage to social optimum."""
    fig, ax = plt.subplots(figsize=(7, 5))

    magnitudes = np.linspace(0.1, 10, 300)
    # Market: maximize profits (audience = covered * readers)
    theta_mkt = stats.logistic.ppf(1 - CAPACITY)
    cov_mkt = stats.logistic.cdf(ALPHA * np.log(magnitudes) - theta_mkt)

    # Social optimum: maximize total social value
    # Social value ∝ magnitude (lives saved, dollars at stake, etc.)
    # Optimal threshold is lower for high-value events, higher for low-value
    # Simplification: optimal threshold weighs social value vs. opportunity cost
    social_value = np.log(magnitudes)
    # Planner covers events where social_value > cost; here we show the
    # gap between market and optimal
    cov_opt = stats.logistic.cdf(ALPHA * np.log(magnitudes) - theta_mkt + 0.4 * np.log(magnitudes))
    cov_opt = np.clip(cov_opt, 0, 1)

    ax.plot(magnitudes, cov_mkt, color="steelblue", lw=2.5, label="Market equilibrium")
    ax.plot(magnitudes, cov_opt, color="crimson", lw=2.5, linestyle="--",
            label="Social optimum")
    ax.fill_between(magnitudes, cov_mkt, cov_opt,
                    where=(cov_opt > cov_mkt), alpha=0.15, color="crimson",
                    label="Under-coverage of high-stakes events")
    ax.fill_between(magnitudes, cov_mkt, cov_opt,
                    where=(cov_opt < cov_mkt), alpha=0.15, color="steelblue",
                    label="Over-coverage of low-stakes events")
    ax.set_xlabel("Event magnitude $m_i$")
    ax.set_ylabel("Coverage probability")
    ax.set_title("Market equilibrium vs. social optimum")
    ax.legend(fontsize=9)
    ax.set_xlim(0, 10); ax.set_ylim(0, 1)

    plt.tight_layout()
    path = os.path.join(OUT, "fig_theory_welfare.pdf")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


# ─── Main ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("Generating theoretical model figures...")
    plot_threshold_model()
    plot_comparative_statics()
    plot_newsworthiness_decomposition()
    plot_welfare()
    print("Done: theoretical figures saved to output/figures/")
