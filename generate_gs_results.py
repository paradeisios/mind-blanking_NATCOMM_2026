# %%
from pathlib import Path
import itertools

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import ptitprince as pt
from statannotations.Annotator import Annotator

from utils.lists.list_parcel import parcels
from utils.lists.list_lags import lags
from utils.lists.list_gs import gs_opt
from utils.lists.list_fit import fit_opt
from utils.io import load_and_clean_gs_data

# %%
color_dict = {
    x: sns.color_palette("colorblind")[ii]
    for ii, x in enumerate(
        ["ONTASK", "MINDWANDER", "MINDBLANK", "ExAlert", "ExSleepy", "Alert", "Sleepy"]
    )
}

# %%
bids_dir = Path("/data/project/mb_monash/bids/")
global_signal_dir = (
    bids_dir / "derivatives" / "analysis" / "with_subcortical" / "global_signal"
)
figure_dir = (
    bids_dir
    / "derivatives"
    / "analysis"
    / "with_subcortical"
    / "figures"
    / "global_signal"
)

# %%
parcel = 100
lag = 0
gs = False
fit = False

# %%
data_fname = (
    global_signal_dir
    / f"parcel_{parcel}"
    / f"gs_{gs}"
    / f"fit_events_{fit}"
    / "results"
    / f"dataframe_amp_parcel-{parcel}_gs-{gs}_fit-events-{fit}_lag-{lag}.csv"
)

pval_fname = (
    global_signal_dir
    / f"parcel_{parcel}"
    / f"gs_{gs}"
    / f"fit_events_{fit}"
    / "results"
    / f"results_amp_parcel-{parcel}_gs-{gs}_fit-events-{fit}_lag-{lag}.csv"
)

data_df = pd.read_csv(data_fname)
pval_df = pd.read_csv(pval_fname)


# %%
color_dict = {
    x: sns.color_palette("colorblind")[ii]
    for ii, x in enumerate(
        ["ONTASK", "MINDWANDER", "MINDBLANK", "ExAlert", "ExSleepy", "Alert", "Sleepy"]
    )
}
alert_order = ["ExAlert", "Alert", "Sleepy", "ExSleepy"]
mental_order = ["ONTASK", "MINDWANDER", "MINDBLANK"]

# %%
f, a = plt.subplots(1, 2, figsize=(12, 5))
plt.subplots_adjust(left=0.1, right=0.95, wspace=0.1)

alert_plot_dict = {
    "data": data_df.groupby(["subj_ID", "alert.state"])["global_signal_amplitude"]
    .mean()
    .reset_index(),
    "x": "alert.state",
    "y": "global_signal_amplitude",
    "order": alert_order,
}

mental_plot_dict = {
    "data": data_df.groupby(["subj_ID", "mental.state"])["global_signal_amplitude"]
    .mean()
    .reset_index(),
    "x": "mental.state",
    "y": "global_signal_amplitude",
    "order": mental_order,
}

####################################################################################################
####################################################################################################
####################################################################################################

pt.RainCloud(
    **alert_plot_dict,
    ax=a[0],
    edgecolor="white",
    jitter=1,
    bw=1,
    width_viol=1,
    palette=color_dict,
)
sns.pointplot(**alert_plot_dict, color="black", ax=a[0])

pt.RainCloud(
    **mental_plot_dict,
    ax=a[1],
    edgecolor="white",
    jitter=1,
    bw=1,
    width_viol=1,
    palette=color_dict,
)
sns.pointplot(**mental_plot_dict, color="black", ax=a[1])

a[0].set_xlabel("")
a[0].set_ylabel("Global Signal Amplitude", fontsize=14)
a[0].tick_params(axis="both", labelsize=14)
a[0].set_xlim(a[0].get_xlim()[0] - 0.3, a[0].get_xlim()[1] - 0.3)

a[1].set_xlabel("")
a[1].set_ylabel("")
a[1].set_xticklabels(["ONTASK", "OFFTASK", "BLANK"])
a[1].tick_params(axis="both", labelsize=14)
a[1].set_xlim(a[1].get_xlim()[0] - 0.3, a[1].get_xlim()[1] - 0.3)


####################################################################################################
####################################################################################################
####################################################################################################


alert_pvals_df = pval_df[
    ~pval_df["contrast"].str.contains(":")
    & pval_df["contrast"].str.contains("|".join(alert_order))
]
alert_pairs = [
    (x.split(" - ")[0], x.split(" - ")[1]) for x in alert_pvals_df["contrast"].values
]
alert_pvals = alert_pvals_df["p.value"].values

annotator = Annotator(a[0], alert_pairs, **alert_plot_dict)
annotator.configure(test=None, text_format="simple", hide_non_significant=True)
annotator.set_pvalues(alert_pvals)
annotator.annotate()


mental_pvals_df = pval_df[
    ~pval_df["contrast"].str.contains(":")
    & pval_df["contrast"].str.contains("|".join(mental_order))
]
mental_pairs = [
    (x.split(" - ")[0], x.split(" - ")[1]) for x in mental_pvals_df["contrast"].values
]
mental_pvals = mental_pvals_df["p.value"].values


annotator = Annotator(a[0], mental_pairs, **mental_plot_dict)
annotator.configure(test=None, text_format="simple", hide_non_significant=True)
annotator.set_pvalues(mental_pvals)
annotator.annotate()

# %%
f.tight_layout()

pairs = [(x.split(" - ")[0], x.split(" - ")[1]) for x in pvals_df["contrast"].values]

annotator = Annotator(a, pairs, **plot_dict)
annotator.configure(
    test=None, text_format="simple", hide_non_significant=True, fontsize=15
)
pvals = [
    x["p.value"] if (x["p.value"] < 0.05) and (x["panov"] < 0.05) else 1
    for _, x in pvals_df.iterrows()
]
annotator.set_pvalues(pvals)
annotator.annotate()
a.set_xlabel("")
a.set_xticklabels(["EXALERT", "ALERT", "SLEEPY", "EXSLEEPY"])
a.tick_params(axis="both", which="major", labelsize=14)
current_xlim = a.get_xlim()
a.set_xlim(current_xlim[0] - 0.3, current_xlim[1])
a.set_ylabel("Global Signal Amplitude", fontsize=15)
# %%
for item in items:

    order = (
        ["ONTASK", "MINDWANDER", "MINDBLANK"]
        if item == "mental"
        else ["ExAlert", "Alert", "Sleepy", "ExSleepy"]
    )
    xticks = (
        ["ONTASK", "OFFTASK", "BLANK"]
        if item == "mental"
        else ["EXALERT", "ALERT", "SLEEPY", "EXSLEEPY"]
    )

    for parcel in parcels:

        f, axes = plt.subplots(3, 4, figsize=(16, 8))
        axes = axes.flatten()

        combinations = list(itertools.product(lags, gs_opt, fit_opt))

        for ii, (lag, gs, fit) in enumerate(combinations):

            a = axes[ii]

            fit = True if fit == "yes" else False
            gs = True if gs == "yes" else False

            print(lag, gs, fit)

            df = load_and_clean_gs_data(global_signal_dir, parcel, gs, fit, item)

            pvals_file = list(
                global_signal_dir.glob(
                    f"**/results_amp-per-{item}_parcel-{parcel}_gs-{gs}_fit-events-{fit}_lag-{lag}.csv"
                )
            )[0]

            pvals_df = pd.read_csv(pvals_file)

            plot_df = (
                df.groupby(["subj_ID", "state"])["mean_gs_amp"].mean().reset_index()
            )
            plot_dict = {
                "data": plot_df,
                "x": "state",
                "y": "mean_gs_amp",
                "order": order,
            }

            sns.stripplot(**plot_dict, color="black", ax=a, alpha=0.5)
            sns.pointplot(**plot_dict, color="black", ax=a)
            sns.violinplot(
                **plot_dict,
                linecolor="black",
                ax=a,
                linewidth=2,
            )

            pairs = [
                (x.split(" - ")[0], x.split(" - ")[1])
                for x in pvals_df["contrast"].values
            ]

            annotator = Annotator(a, pairs, **plot_dict)
            annotator.configure(
                test=None, text_format="simple", hide_non_significant=True, fontsize=12
            )
            pvals = [
                x["p.value"] if (x["p.value"] < 0.05) and (x["panov"] < 0.05) else 1
                for _, x in pvals_df.iterrows()
            ]
            annotator.set_pvalues(pvals)
            annotator.annotate()
            a.set_xlabel("")

            if not ii % 4:
                a.set_ylabel("GS Amplitude", size=12)
            else:
                a.set_ylabel("GS Amplitude")
            a.set_xticklabels(xticks)
            a.tick_params(axis="both", which="major", labelsize=12)
            a.set_title(f"Lag:{lag}, Parcel : {parcel}, GS: {gs}, Fit: {fit}")

        f.tight_layout()

        out_dir = figure_dir / f"parcel_{parcel}"
        out_dir.mkdir(exist_ok=True, parents=True)
        f.savefig(out_dir / f"item-{item}_parcel-{parcel}_gs-figure.png", dpi=300)


# %%
