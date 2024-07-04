# %%
import pymc as pm
import arviz as az

import pandas as pd

from pathlib import Path

# %%
bids_dir = Path("/data/project/mb_monash/bids/")
gs_dir = bids_dir / "derivatives" / "analysis" / "global_signal"

# %%
parcel = 100
gs_included = False
fit_events = True
lag = 0
# %%
fname = (
    gs_dir
    / f"parcel_{parcel}"
    / f"gs_{gs_included}"
    / f"fit_events_{fit_events}"
    / f"lag_{lag}"
    / f"gs_global_per_mental_lag_{lag}_parcel_{parcel}_gs_{gs_included}_fit_events_{fit_events}.csv"
)

df = pd.read_csv(fname)
# %%
subj_ID_indx, subj_ID = pd.factorize(df["subj_ID"])
run_ID_indx, run_ID = pd.factorize(df["run_ID"])
report_indx, report = pd.factorize(df["report"])
# %%
with pm.Model() as model:

    intercept_sigma = pm.Exponential("intercept_sigma", 1)
    intercept = pm.Normal("intercept", mu=0, sigma=intercept_sigma)

    subj_intercept_sigma = pm.Exponential("subj_intercept_sigma", 1)
    subj_intercept = pm.Normal(
        "subj_intercept", mu=0, sigma=subj_intercept_sigma, shape=len(subj_ID)
    )

    b1_sigma = pm.Exponential("b1_sigma", 1)
    b1 = pm.Normal("b1", mu=0, sigma=b1_sigma, shape=len(report))

    subj_id = pm.intX(pm.Data("subj_id", subj_ID_indx))
    report_id = pm.intX(pm.Data("report_id", report_indx))

    mu = intercept + subj_intercept[subj_ID_indx] + b1[report_id]

    lambda_ = pm.Deterministic("lambda_", pm.math.invlogit(mu))

    obs = pm.Gamma("obs", alpha=1, beta=lambda_, observed=df["gs_norm"].values)

    trace = pm.sample(5000, tune=5000, target_accept=0.99)
# %%
