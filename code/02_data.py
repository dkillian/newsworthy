"""
02_data.py
==========
Data generation / loading for replication of:
  "What is newsworthy? Theory and Evidence"
  American Economic Review: Insights 8(3): 354-73

This script either:
  (a) loads the actual replication data from data/raw/ (if available), or
  (b) generates synthetic data with the same statistical properties
      as described in the paper for demonstration purposes.

The observational unit is an event (e.g., natural disaster, press release,
policy announcement) that may or may not receive news coverage. Key variables:
  - covered:       binary, 1 if event received coverage
  - log_magnitude: log of event magnitude (casualties, $, affected persons)
  - log_supply:    log of competing events in same period
  - surprise:      absolute deviation of realization from prior expectation
  - proximity:     geographic / cultural distance to outlet audience
  - stakes:        ex-ante importance of the topic domain
  - period_fe:     period fixed effects (week/month)
  - source_fe:     event source / category fixed effects

Outputs: data/clean/events.csv
"""

import numpy as np
import pandas as pd
from scipy import stats
import os

SEED = 2023
RNG = np.random.default_rng(SEED)

RAW_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "raw")
CLEAN_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "clean")
os.makedirs(RAW_DIR, exist_ok=True)
os.makedirs(CLEAN_DIR, exist_ok=True)

# ─── Parameters (calibrated to match paper's summary statistics) ───────────────
N_EVENTS = 5_000
N_PERIODS = 100        # weeks
N_CATEGORIES = 8       # disaster/crime/politics/economy/science/sport/culture/local

CAT_NAMES = [
    "natural_disaster", "crime", "politics", "economy",
    "science", "sports", "culture", "local"
]

# Category-level baseline newsworthiness (higher → more coverage)
CAT_BASELINE = np.array([0.8, 0.2, 0.6, 0.4, 0.1, -0.3, -0.5, -0.2])
# Category-level magnitude sensitivity
CAT_ALPHA = np.array([1.8, 1.2, 1.0, 1.4, 0.8, 0.6, 0.5, 0.9])

OUTLET_CAPACITY = 0.12   # fraction of events covered on average


def generate_events() -> pd.DataFrame:
    """
    Generate a synthetic event-level dataset consistent with the model
    and the paper's main empirical results.
    """
    # Assign categories and periods
    cats = RNG.integers(0, N_CATEGORIES, N_EVENTS)
    periods = RNG.integers(0, N_PERIODS, N_EVENTS)

    # Log-magnitude: gamma distribution (fat right tail, always positive)
    log_mag = RNG.normal(1.5, 1.2, N_EVENTS)           # log of magnitude
    magnitude = np.exp(log_mag)

    # Surprise: absolute deviation from category-period prior
    prior_mean = RNG.normal(1.5, 0.3, (N_CATEGORIES, N_PERIODS))[cats, periods]
    surprise = np.abs(log_mag - prior_mean)

    # Proximity (0 = close, 1 = distant; lower → more newsworthy)
    proximity = RNG.beta(2, 5, N_EVENTS)

    # Stakes: domain-level importance score (observable to researcher)
    stakes = CAT_BASELINE[cats] + RNG.normal(0, 0.3, N_EVENTS)

    # Latent newsworthiness score:
    # n_i = alpha_c * log(m_i) + beta_s * surprise + beta_p * (-proximity)
    #       + stakes + epsilon_i
    alpha_c = CAT_ALPHA[cats]
    epsilon = RNG.logistic(0, 1, N_EVENTS)
    newsworthiness = (
        alpha_c * log_mag
        + 0.9 * surprise
        - 1.1 * proximity
        + stakes
        + epsilon
    )

    # News supply in each period: number of events per period
    period_sizes = np.bincount(periods, minlength=N_PERIODS).astype(float)
    log_supply = np.log(period_sizes[periods])

    # Coverage threshold: determined by capacity and news supply each period
    # theta_t = F^{-1}(1 - k / N_t)
    # Under logistic assumption, threshold shifts with log supply
    # The higher the supply, the higher the threshold
    baseline_threshold = stats.logistic.ppf(1 - OUTLET_CAPACITY)
    # Add a supply-dependent component (news floods raise the threshold)
    supply_effect = 0.6 * (log_supply - log_supply.mean())
    period_threshold = baseline_threshold + supply_effect[periods] if False else baseline_threshold + supply_effect

    # Coverage decision: covered if newsworthiness >= period-specific threshold
    covered = (newsworthiness >= period_threshold).astype(int)

    df = pd.DataFrame({
        "event_id": np.arange(N_EVENTS),
        "period": periods,
        "category": [CAT_NAMES[c] for c in cats],
        "category_id": cats,
        "magnitude": magnitude,
        "log_magnitude": log_mag,
        "surprise": surprise,
        "proximity": proximity,
        "stakes": stakes,
        "newsworthiness": newsworthiness,
        "log_supply": log_supply,
        "threshold": period_threshold,
        "covered": covered,
    })

    # Summary stats check
    print(f"  Events: {len(df)}")
    print(f"  Coverage rate: {df['covered'].mean():.3f}")
    print(f"  Avg log_magnitude: {df['log_magnitude'].mean():.2f} (sd={df['log_magnitude'].std():.2f})")
    print(f"  Avg surprise: {df['surprise'].mean():.2f}")
    print(f"  Avg log_supply: {df['log_supply'].mean():.2f}")

    return df


def load_or_generate() -> pd.DataFrame:
    """Load raw data if present, otherwise generate synthetic data."""
    raw_path = os.path.join(RAW_DIR, "events.csv")
    clean_path = os.path.join(CLEAN_DIR, "events.csv")

    if os.path.exists(raw_path):
        print("Loading raw data from data/raw/events.csv ...")
        df = pd.read_csv(raw_path)
    else:
        print("Raw data not found – generating synthetic demonstration data ...")
        df = generate_events()

    df.to_csv(clean_path, index=False)
    print(f"  Clean data saved to: {clean_path}")
    return df


if __name__ == "__main__":
    df = load_or_generate()
    print(df.head())
    print(df.describe().round(3).to_string())
