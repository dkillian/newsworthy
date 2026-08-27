"""
04_figures.py
=============
Empirical figures for:
  "What is newsworthy? Theory and Evidence"
  American Economic Review: Insights 8(3): 354-73

Produces:
  fig1_coverage_by_magnitude.pdf   – coverage rate by log-magnitude decile
  fig2_news_supply_effect.pdf      – coverage rate vs. news supply
  fig3_model_fit.pdf               – predicted vs. actual coverage probabilities
  fig4_heterogeneity.pdf           – magnitude sensitivity across categories
  fig5_welfare.pdf                 – distributional implications of coverage

Run after 02_data.py and 03_analysis.py.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import statsmodels.formula.api as smf
from scipy import stats
import os, sys

CLEAN_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "clean")
FIG_DIR = os.path.join(os.path.dirname(__file__), "..", "output", "figures")
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams.update({
    "figure.dpi": 150,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.family": "serif",
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "legend.fontsize": 9,
})

BLUE = "#1f77b4"
RED = "#d62728"
GREEN = "#2ca02c"
ORANGE = "#ff7f0e"


# ─── Figure 1: Coverage rate by log-magnitude decile ─────────────────────────
def fig_coverage_by_magnitude(df: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    # Left: coverage rate by decile
    ax = axes[0]
    df["mag_decile"] = pd.qcut(df["log_magnitude"], 10, labels=range(1, 11))
    decile_stats = (df.groupby("mag_decile", observed=True)["covered"]
                    .agg(["mean", "sem", "count"])
                    .reset_index())
    ax.bar(decile_stats["mag_decile"].astype(int),
           decile_stats["mean"],
           color=BLUE, alpha=0.75, edgecolor="white")
    ax.errorbar(decile_stats["mag_decile"].astype(int),
                decile_stats["mean"],
                yerr=1.96 * decile_stats["sem"],
                fmt="none", color="black", capsize=3, linewidth=1)
    ax.set_xlabel("Log-magnitude decile")
    ax.set_ylabel("Coverage rate")
    ax.set_title("(a) Coverage rate by magnitude decile")
    ax.set_xticks(range(1, 11))
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))

    # Right: coverage probability (logit fit) vs. raw magnitude
    ax = axes[1]
    mod = smf.logit("covered ~ log_magnitude", data=df).fit(disp=False)
    x_range = np.linspace(df["log_magnitude"].min(), df["log_magnitude"].max(), 200)
    pred_prob = mod.predict(pd.DataFrame({"log_magnitude": x_range}))
    ax.plot(np.exp(x_range), pred_prob, color=BLUE, lw=2.5, label="Logit fit")

    # Overlay binned means
    df["mag_bin"] = pd.qcut(df["magnitude"], 20, duplicates="drop")
    bin_stats = df.groupby("mag_bin", observed=True).agg(
        mag_center=("magnitude", "median"),
        cov_rate=("covered", "mean"),
    ).reset_index()
    ax.scatter(bin_stats["mag_center"], bin_stats["cov_rate"], s=30,
               color="black", zorder=5, label="Binned mean")
    ax.set_xlabel("Event magnitude")
    ax.set_ylabel("Coverage probability")
    ax.set_title("(b) Coverage probability vs. magnitude")
    ax.set_xscale("log")
    ax.legend()
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))

    plt.tight_layout()
    path = os.path.join(FIG_DIR, "fig1_coverage_by_magnitude.pdf")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


# ─── Figure 2: News supply (flood/drought) effect ────────────────────────────
def fig_news_supply(df: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    # Left: coverage rate by supply quintile
    ax = axes[0]
    df["supply_q"] = pd.qcut(df["log_supply"], 5, labels=["Q1\n(drought)", "Q2", "Q3",
                                                             "Q4", "Q5\n(flood)"])
    q_stats = (df.groupby("supply_q", observed=True)["covered"]
               .agg(["mean", "sem"]).reset_index())
    colors = [GREEN, "#66c266", BLUE, ORANGE, RED]
    bars = ax.bar(q_stats["supply_q"].astype(str), q_stats["mean"],
                  color=colors, edgecolor="white", alpha=0.85)
    ax.errorbar(q_stats["supply_q"].astype(str), q_stats["mean"],
                yerr=1.96 * q_stats["sem"],
                fmt="none", color="black", capsize=3, linewidth=1)
    ax.set_xlabel("News supply quintile")
    ax.set_ylabel("Coverage rate")
    ax.set_title("(a) Coverage rate falls with news supply")
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))

    # Right: coverage vs. supply, separately for high/low magnitude events
    ax = axes[1]
    df["above_median_mag"] = df["log_magnitude"] > df["log_magnitude"].median()
    df["supply_decile"] = pd.qcut(df["log_supply"], 10, labels=range(1, 11))

    for above, label, color, ls in [(True, "High magnitude", RED, "-"),
                                     (False, "Low magnitude", BLUE, "--")]:
        sub = df[df["above_median_mag"] == above]
        dec_stats = (sub.groupby("supply_decile", observed=True)["covered"]
                     .mean().reset_index())
        ax.plot(dec_stats["supply_decile"].astype(int), dec_stats["covered"],
                marker="o", markersize=4, lw=1.8, color=color, linestyle=ls,
                label=label)
    ax.set_xlabel("Log news supply decile")
    ax.set_ylabel("Coverage rate")
    ax.set_title("(b) Supply effect by event magnitude")
    ax.legend()
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))

    plt.tight_layout()
    path = os.path.join(FIG_DIR, "fig2_news_supply_effect.pdf")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


# ─── Figure 3: Model fit ───────────────────────────────────────────────────────
def fig_model_fit(df: pd.DataFrame):
    """Compare predicted coverage probabilities from structural model to data."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    # Structural logit model
    mod = smf.logit(
        "covered ~ log_magnitude + surprise + proximity + stakes + log_supply",
        data=df
    ).fit(disp=False)
    df["predicted"] = mod.predict()

    # Left: predicted vs. actual (binned)
    ax = axes[0]
    df["pred_decile"] = pd.qcut(df["predicted"], 10, labels=range(1, 11), duplicates="drop")
    bin_stats = df.groupby("pred_decile", observed=True).agg(
        pred_mean=("predicted", "mean"),
        actual_mean=("covered", "mean"),
    ).reset_index()
    ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5, label="45° line")
    ax.scatter(bin_stats["pred_mean"], bin_stats["actual_mean"],
               s=60, color=BLUE, zorder=5)
    ax.set_xlabel("Predicted coverage probability")
    ax.set_ylabel("Actual coverage rate")
    ax.set_title("(a) Model fit: predicted vs. actual")
    ax.legend()
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)

    # Right: residuals by magnitude decile
    ax = axes[1]
    df["residual"] = df["covered"] - df["predicted"]
    df["mag_decile"] = pd.qcut(df["log_magnitude"], 10, labels=range(1, 11))
    res_stats = df.groupby("mag_decile", observed=True)["residual"].agg(["mean", "sem"]).reset_index()
    ax.bar(res_stats["mag_decile"].astype(int), res_stats["mean"],
           color=BLUE, alpha=0.7, edgecolor="white")
    ax.errorbar(res_stats["mag_decile"].astype(int), res_stats["mean"],
                yerr=1.96 * res_stats["sem"],
                fmt="none", color="black", capsize=3)
    ax.axhline(0, color="black", lw=1)
    ax.set_xlabel("Log-magnitude decile")
    ax.set_ylabel("Mean residual")
    ax.set_title("(b) Residuals by magnitude decile")

    plt.tight_layout()
    path = os.path.join(FIG_DIR, "fig3_model_fit.pdf")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


# ─── Figure 4: Heterogeneity across categories ───────────────────────────────
def fig_heterogeneity(df: pd.DataFrame):
    """Magnitude sensitivity and coverage rates across event categories."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    cats = sorted(df["category"].unique())
    coefs, ses, cov_rates = [], [], []
    for cat in cats:
        sub = df[df["category"] == cat]
        try:
            mod = smf.logit("covered ~ log_magnitude + surprise + proximity",
                            data=sub).fit(disp=False)
            coefs.append(mod.params["log_magnitude"])
            ses.append(mod.bse["log_magnitude"])
        except Exception:
            coefs.append(np.nan); ses.append(np.nan)
        cov_rates.append(sub["covered"].mean())

    cat_labels = [c.replace("_", " ").title() for c in cats]
    x = np.arange(len(cats))

    # Left: magnitude coefficient by category
    ax = axes[0]
    ax.barh(x, coefs, xerr=1.96 * np.array(ses),
            color=BLUE, alpha=0.75, edgecolor="white",
            error_kw={"linewidth": 1, "capsize": 3, "color": "black"})
    ax.set_yticks(x)
    ax.set_yticklabels(cat_labels, fontsize=9)
    ax.axvline(0, color="black", lw=1)
    ax.set_xlabel("Logit coefficient on log magnitude")
    ax.set_title("(a) Magnitude sensitivity by category")

    # Right: overall coverage rate by category
    ax = axes[1]
    order = np.argsort(cov_rates)[::-1]
    ax.barh([cat_labels[i] for i in order], [cov_rates[i] for i in order],
            color=BLUE, alpha=0.75, edgecolor="white")
    ax.set_xlabel("Coverage rate")
    ax.set_title("(b) Coverage rate by category")
    ax.xaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))

    plt.tight_layout()
    path = os.path.join(FIG_DIR, "fig4_heterogeneity.pdf")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


# ─── Figure 5: Distributional implications ────────────────────────────────────
def fig_distributional(df: pd.DataFrame):
    """
    Who gets covered? Distributional implications of the coverage rule.
    Shows that coverage is concentrated among high-magnitude events,
    and explores the gap between market coverage and a coverage rule
    that would equalize coverage rates across event categories.
    """
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    # Left: coverage rate by magnitude quartile × category type
    ax = axes[0]
    df["mag_q"] = pd.qcut(df["log_magnitude"], 4,
                           labels=["Q1\n(small)", "Q2", "Q3", "Q4\n(large)"])
    # Pick a subset of categories for clarity
    focus_cats = ["natural_disaster", "politics", "crime", "economy"]
    df_sub = df[df["category"].isin(focus_cats)]
    pivot = df_sub.groupby(["category", "mag_q"], observed=True)["covered"].mean().unstack("mag_q")
    pivot.index = [c.replace("_", " ").title() for c in pivot.index]

    x = np.arange(len(pivot.columns))
    width = 0.18
    colors = [BLUE, RED, GREEN, ORANGE]
    for i, (cat, row) in enumerate(pivot.iterrows()):
        ax.bar(x + i * width, row.values, width, label=cat, color=colors[i], alpha=0.8)
    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels(pivot.columns.tolist(), fontsize=9)
    ax.set_xlabel("Magnitude quartile")
    ax.set_ylabel("Coverage rate")
    ax.set_title("(a) Coverage by magnitude and category")
    ax.legend(fontsize=8, ncol=2)
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))

    # Right: cumulative coverage vs. cumulative magnitude (Lorenz-style)
    ax = axes[1]
    df_sorted = df.sort_values("magnitude", ascending=True)
    cum_events = np.arange(1, len(df_sorted) + 1) / len(df_sorted)
    cum_covered = df_sorted["covered"].cumsum() / df_sorted["covered"].sum()
    cum_magnitude = df_sorted["magnitude"].cumsum() / df_sorted["magnitude"].sum()
    ax.plot(cum_events, cum_covered, color=BLUE, lw=2, label="Coverage (by event rank)")
    ax.plot(cum_events, cum_magnitude, color=RED, lw=2, linestyle="--",
            label="Magnitude share")
    ax.plot([0, 1], [0, 1], "k:", lw=1, label="Equality line")
    ax.fill_between(cum_events, cum_covered, cum_events, alpha=0.1, color=BLUE)
    ax.set_xlabel("Cumulative share of events\n(ranked by magnitude, low to high)")
    ax.set_ylabel("Cumulative share")
    ax.set_title("(b) Coverage concentration by magnitude")
    ax.legend()

    plt.tight_layout()
    path = os.path.join(FIG_DIR, "fig5_welfare.pdf")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


# ─── Main ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    clean_path = os.path.join(CLEAN_DIR, "events.csv")
    if not os.path.exists(clean_path):
        print("Clean data not found. Run 02_data.py first.")
        sys.exit(1)

    df = pd.read_csv(clean_path)
    print(f"Loaded {len(df)} events\n")

    print("Generating empirical figures...")
    fig_coverage_by_magnitude(df)
    fig_news_supply(df)
    fig_model_fit(df)
    fig_heterogeneity(df)
    fig_distributional(df)
    print("\nAll figures saved to output/figures/")
