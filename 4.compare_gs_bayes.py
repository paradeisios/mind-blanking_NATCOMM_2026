#%%
import bambi as bmb
import arviz as az

from pathlib import Path
import pandas as pd

# %%
bids_dir = Path("/data/project/mb_monash/bids/")
gs_dir = bids_dir / "derivatives" / "analysis" / "without_subcortical_fsl"/ "global_signal" 

# %%
lags = [0,1,2]
parcels = [100]
fit_events = [True,False]
gs_opt  = [False]

# %%
lag = 0
parcel = 100
fit = True
gs = False

df = pd.read_csv(gs_dir / 
                f"parcel_{parcel}" / 
                f"gs_{gs}" / 
                f"fit_events_{fit}" / 
                f"lag_{lag}" / 
                f"gs_global_per_mental_lag_{lag}_parcel_{parcel}_gs_{gs}_fit_events_{fit}.csv")
# %%

wald_nh = bmb.Model("gs_norm ~ 0 + report + (1|subj_ID)", df, family="wald", link="log")
fit_wald_nh = wald_nh.fit(tune=2000, target_accept=0.9, idata_kwargs={"log_likelihood": True})

gamma_nh = bmb.Model("gs_norm ~ 0 + report + (1|subj_ID)", df, family="gamma", link="log")
fit_gamma_nh = gamma_nh.fit(tune=2000, target_accept=0.9, idata_kwargs={"log_likelihood": True})

wald_nh_maximal = bmb.Model("gs_norm ~ 0 + report + (1|subj_ID) + (1|run_ID) + (report|subj_ID) + (report|run_ID)", df, family="wald", link="log")
fit_wald_nh_maximal = wald_nh_maximal.fit(tune=2000, target_accept=0.9, idata_kwargs={"log_likelihood": True})

gamma_nh_maximal = bmb.Model("gs_norm ~ 0 + report + (1|subj_ID) + (1|run_ID) + (report|subj_ID) + (report|run_ID)", df, family="gamma", link="log")
fit_gamma_nh_maximal = gamma_nh_maximal.fit(tune=2000, target_accept=0.9, idata_kwargs={"log_likelihood": True})


models = {"wald_nh": fit_wald_nh, 
          "gamma_nh": fit_gamma_nh, 
          "wald_nh_maximal" : fit_wald_nh_maximal, 
          "gamma_nh_maximal": fit_gamma_nh_maximal}

az.plot_compare(az.compare(models))

# %%
priors = {
    "1|subj_ID": bmb.Prior("Normal", mu=0, sigma=bmb.Prior("HalfNormal", sigma=.5)),
    "1|run_ID": bmb.Prior("Normal", mu=0, sigma=bmb.Prior("HalfNormal", sigma=.5)),
    "report|subj_ID": bmb.Prior("Normal", mu=0, sigma=bmb.Prior("HalfNormal", sigma=.5)),
    "report|run_ID": bmb.Prior("Normal", mu=0, sigma=bmb.Prior("HalfNormal", sigma=.5)),
}
gamma_max = bmb.Model("gs_abs ~ 0 + report + (1|subj_ID) + (report|subj_ID) +  (1|run_ID) + (report|run_ID)", 
                             df, 
                             family="gamma", 
                             link="log",
                             priors=priors)

fit_gamma_max = gamma_max.fit(tune=2000,draws=2000, target_accept=0.95, idata_kwargs={"log_likelihood": True})
# %%
