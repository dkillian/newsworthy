"""
03_analysis.py
==============
Main empirical analyses for:
  "What is newsworthy? Theory and Evidence"
  American Economic Review: Insights 8(3): 354-73

Runs four main specifications:
  (1) Baseline logit – coverage on event characteristics
  (2) News-supply (flood/drought) effects
  (3) Category-level heterogeneity
  (4) Structural estimation of newsworthiness parameters

Outputs: output/tables/table1_summary_stats.csv
         output/tables/table2_baseline_logit.csv
         output/tables/table3_news_supply.csv
         output/tables/table4_heterogeneity.csv
         output/tables/table5_structural.csv
"""

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats, optimize
import os

CLEAN_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "clean")
TAB_DIR = os.path.join(os.path.dirname(__file__), "..", "output", "tables")
os.makedirs(TAB_DIR, exist_ok=True)


# ─── Helpers ──────────────────────────────────────────────────────────────────
def stars(p):
    if p < 0.01:  return "***"
    if p < 0.05:  return "**"
    if p < 0.10:  return "*"
    return ""


def fmt_coef(coef, se, p):
    return f"{coef:.3f}{stars(p)}\n({se:.3f})"


def reg_table(results_list, coef_names, col_labels, caption=""):
    """Format regression results as a publication-style table."""
    rows = []
    for var in coef_names:
        row = [var]
        for res in results_list:
            if var in res.params:
                row.append(fmt_coef(res.params[var], res.bse[var], res.pvalues[var]))
            else:
                row.append("")
        rows.append(row)
    # Add observations and pseudo R²
    obs_row = ["Observations"] + [str(int(r.nobs)) for r in results_list]
    rows.append(obs_row)
    try:
        pll_row = ["Pseudo R²"] + [f"{r.prsquared:.3f}" for r in results_list]
        rows.append(pll_row)
    except AttributeError:
        pass
    df = pd.DataFrame(rows, columns=["Variable"] + col_labels)
    return df


# ─── Table 1: Summary statistics ──────────────────────────────────────────────
def table_summary_stats(df: pd.DataFrame):
    cols = ["covered", "log_magnitude", "surprise", "proximity", "stakes", "log_supply"]
    labels = {
        "covered": "Covered (binary)",
        "log_magnitude": "Log magnitude",
        "surprise": "Surprise",
        "proximity": "Proximity (0=close)",
        "stakes": "Stakes",
        "log_supply": "Log news supply",
    }
    rows = []
    for c in cols:
        s = df[c]
        rows.append({
            "Variable": labels[c],
            "Mean": f"{s.mean():.3f}",
            "Std. Dev.": f"{s.std():.3f}",
            "Min": f"{s.min():.3f}",
            "P25": f"{s.quantile(.25):.3f}",
            "Median": f"{s.median():.3f}",
            "P75": f"{s.quantile(.75):.3f}",
            "Max": f"{s.max():.3f}",
            "N": str(len(s)),
        })
    tbl = pd.DataFrame(rows)
    path = os.path.join(TAB_DIR, "table1_summary_stats.csv")
    tbl.to_csv(path, index=False)
    print(f"  Saved: {path}")
    return tbl


# ─── Table 2: Baseline logit regressions ──────────────────────────────────────
def table_baseline_logit(df: pd.DataFrame):
    """
    Main finding: coverage probability is increasing in log magnitude and
    surprise, and decreasing in proximity and news supply.
    Specifications:
      (1) log_magnitude only
      (2) + surprise
      (3) + proximity + stakes
      (4) + log_supply (news flood)
      (5) + category FE
    """
    specs = [
        "covered ~ log_magnitude",
        "covered ~ log_magnitude + surprise",
        "covered ~ log_magnitude + surprise + proximity + stakes",
        "covered ~ log_magnitude + surprise + proximity + stakes + log_supply",
        "covered ~ log_magnitude + surprise + proximity + stakes + log_supply + C(category)",
    ]
    col_labels = [f"({i+1})" for i in range(len(specs))]
    results = []
    for f in specs:
        mod = smf.logit(f, data=df).fit(disp=False)
        results.append(mod)

    coef_names = ["Intercept", "log_magnitude", "surprise", "proximity",
                  "stakes", "log_supply"]
    tbl = reg_table(results, coef_names, col_labels)
    path = os.path.join(TAB_DIR, "table2_baseline_logit.csv")
    tbl.to_csv(path, index=False)
    print(f"  Saved: {path}")

    # Print clean version
    print("\n  Table 2 – Baseline logit (dependent variable: covered)")
    print(tbl.to_string(index=False))
    return results


# ─── Table 3: News supply effects ────────────────────────────────────────────
def table_news_supply(df: pd.DataFrame):
    """
    News floods lower coverage probability for a given event.
    Interaction: high-magnitude events are less sensitive to supply shocks.
    """
    df2 = df.copy()
    df2["above_median_mag"] = (df2["log_magnitude"] > df2["log_magnitude"].median()).astype(int)
    df2["supply_x_magnitude"] = df2["log_supply"] * df2["log_magnitude"]
    df2["log_supply_high"] = df2["log_supply"] * df2["above_median_mag"]

    specs = [
        "covered ~ log_supply + log_magnitude + surprise + proximity + stakes",
        "covered ~ log_supply + log_magnitude + supply_x_magnitude + surprise + proximity + stakes",
        "covered ~ log_supply + log_supply_high + log_magnitude + surprise + proximity + stakes",
    ]
    col_labels = ["(1) Supply", "(2) Supply × Magnitude", "(3) Supply × High Mag"]
    results = [smf.logit(f, data=df2).fit(disp=False) for f in specs]

    coef_names = ["log_supply", "log_magnitude", "supply_x_magnitude",
                  "log_supply_high", "surprise", "proximity", "stakes"]
    tbl = reg_table(results, coef_names, col_labels)
    path = os.path.join(TAB_DIR, "table3_news_supply.csv")
    tbl.to_csv(path, index=False)
    print(f"\n  Saved: {path}")
    return results


# ─── Table 4: Category-level heterogeneity ───────────────────────────────────
def table_heterogeneity(df: pd.DataFrame):
    """
    Estimate logit separately by category, showing that magnitude
    sensitivity varies across event types.
    """
    cats = df["category"].unique()
    rows = []
    for cat in sorted(cats):
        sub = df[df["category"] == cat]
        try:
            mod = smf.logit("covered ~ log_magnitude + surprise + proximity",
                            data=sub).fit(disp=False)
            rows.append({
                "Category": cat.replace("_", " ").title(),
                "N events": int(len(sub)),
                "Coverage rate": f"{sub['covered'].mean():.3f}",
                "β log_magnitude": f"{mod.params['log_magnitude']:.3f}{stars(mod.pvalues['log_magnitude'])}",
                "β surprise": f"{mod.params['surprise']:.3f}{stars(mod.pvalues['surprise'])}",
                "β proximity": f"{mod.params['proximity']:.3f}{stars(mod.pvalues['proximity'])}",
                "Pseudo R²": f"{mod.prsquared:.3f}",
            })
        except Exception as e:
            rows.append({"Category": cat, "N events": len(sub), "Error": str(e)})
    tbl = pd.DataFrame(rows)
    path = os.path.join(TAB_DIR, "table4_heterogeneity.csv")
    tbl.to_csv(path, index=False)
    print(f"\n  Table 4 – Heterogeneity across categories")
    print(tbl.to_string(index=False))
    print(f"  Saved: {path}")
    return tbl


# ─── Table 5: Structural estimation ──────────────────────────────────────────
def table_structural(df: pd.DataFrame):
    """
    Maximum-likelihood structural estimation of the threshold model.
    Model: Pr(covered | m, n_supply) = Logistic(alpha*log(m) - theta_0 - gamma*log(supply))
    Estimates: alpha (magnitude sensitivity), gamma (supply sensitivity)
    """
    # Prepare
    y = df["covered"].values
    log_m = df["log_magnitude"].values
    log_s = df["log_supply"].values

    def neg_log_likelihood(params):
        alpha, gamma, theta0 = params
        xb = alpha * log_m - gamma * log_s - theta0
        prob = stats.logistic.cdf(xb)
        prob = np.clip(prob, 1e-10, 1 - 1e-10)
        return -np.sum(y * np.log(prob) + (1 - y) * np.log(1 - prob))

    # Initial values from reduced-form logit
    x0 = [1.5, 0.5, 2.0]
    result = optimize.minimize(neg_log_likelihood, x0, method="Nelder-Mead",
                               options={"xatol": 1e-6, "fatol": 1e-6, "maxiter": 10000})
    alpha_hat, gamma_hat, theta0_hat = result.x

    # Bootstrap SEs
    n_boot = 200
    boot_params = []
    idx = np.arange(len(df))
    rng = np.random.default_rng(42)
    for _ in range(n_boot):
        bi = rng.choice(idx, len(idx), replace=True)
        yb, lmb, lsb = y[bi], log_m[bi], log_s[bi]
        def nll_boot(params):
            a, g, t = params
            xb = a * lmb - g * lsb - t
            p = np.clip(stats.logistic.cdf(xb), 1e-10, 1 - 1e-10)
            return -np.sum(yb * np.log(p) + (1 - yb) * np.log(1 - p))
        rb = optimize.minimize(nll_boot, result.x, method="Nelder-Mead",
                               options={"xatol": 1e-5, "fatol": 1e-5, "maxiter": 5000})
        if rb.success:
            boot_params.append(rb.x)

    boot_params = np.array(boot_params)
    ses = boot_params.std(axis=0)

    tbl = pd.DataFrame({
        "Parameter": ["α (magnitude sensitivity)", "γ (supply sensitivity)",
                       "θ₀ (baseline threshold)"],
        "Estimate": [f"{p:.3f}" for p in [alpha_hat, gamma_hat, theta0_hat]],
        "Bootstrap SE": [f"{s:.3f}" for s in ses],
        "95% CI lower": [f"{p - 1.96*s:.3f}" for p, s in
                         zip([alpha_hat, gamma_hat, theta0_hat], ses)],
        "95% CI upper": [f"{p + 1.96*s:.3f}" for p, s in
                         zip([alpha_hat, gamma_hat, theta0_hat], ses)],
    })
    # Add model fit
    ll_model = -result.fun
    ll_null = -len(y) * np.log(y.mean()) - len(y) * (1 - y.mean()) * np.log(1 - y.mean() + 1e-10)
    pseudo_r2 = 1 - ll_model / ll_null

    print(f"\n  Table 5 – Structural estimates")
    print(tbl.to_string(index=False))
    print(f"  Log-likelihood: {ll_model:.1f}")
    print(f"  Pseudo R²: {pseudo_r2:.4f}")

    path = os.path.join(TAB_DIR, "table5_structural.csv")
    tbl.to_csv(path, index=False)
    print(f"  Saved: {path}")
    return {"alpha": alpha_hat, "gamma": gamma_hat, "theta0": theta0_hat, "ses": ses}


# ─── Main ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    clean_path = os.path.join(CLEAN_DIR, "events.csv")
    if not os.path.exists(clean_path):
        import sys
        sys.path.insert(0, os.path.dirname(__file__))
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "data_module",
            os.path.join(os.path.dirname(__file__), "02_data.py")
        )
        mod = importlib.util.load_from_spec(spec)
        spec.loader.exec_module(mod)
        mod.load_or_generate()

    df = pd.read_csv(clean_path)
    print(f"Loaded {len(df)} events from {clean_path}\n")

    print("=== Table 1: Summary Statistics ===")
    tbl1 = table_summary_stats(df)

    print("\n=== Table 2: Baseline Logit ===")
    results2 = table_baseline_logit(df)

    print("\n=== Table 3: News Supply Effects ===")
    results3 = table_news_supply(df)

    print("\n=== Table 4: Heterogeneity ===")
    tbl4 = table_heterogeneity(df)

    print("\n=== Table 5: Structural Estimation ===")
    struct = table_structural(df)

    print("\nAll tables saved to output/tables/")
