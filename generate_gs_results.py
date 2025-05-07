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
color_dict = {
    x: sns.color_palette("colorblind")[ii]
    for ii, x in enumerate(
        ["ONTASK", "MINDWANDER", "MINDBLANK", "ExAlert", "ExSleepy", "Alert", "Sleepy"]
    )
}
alert_order = ["ExAlert", "Alert", "Sleepy", "ExSleepy"]
mental_order = ["ONTASK", "MINDWANDER", "MINDBLANK"]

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
annotator.configure(
    test=None, text_format="simple", hide_non_significant=True, fontsize=15
)
annotator.set_pvalues(mental_pvals)
annotator.annotate()

f.savefig(
    figure_dir / f"figure_gs_parcel-{parcel}_gs-{gs}_fit-events-{fit}.png",
    dpi=300,
    bbox_inches="tight",
)
f.savefig(
    figure_dir / f"figure_gs_parcel-{parcel}_gs-{gs}_fit-events-{fit}.pdf",
    format="pdf",
    dpi=300,
    bbox_inches="tight",
)

# %%
####################################################################################################
combinations = list(itertools.product(parcels, gs_opt, fit_opt))

for parcel, gs, fit in combinations:

    gs = True if gs == "yes" else False
    fit = True if fit == "yes" else False

    f, a = plt.subplots(3, 2, figsize=(12, 15))
    plt.subplots_adjust(left=0.1, right=0.95, wspace=0.1)

    for lag in lags:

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

        alert_plot_dict = {
            "data": data_df.groupby(["subj_ID", "alert.state"])[
                "global_signal_amplitude"
            ]
            .mean()
            .reset_index(),
            "x": "alert.state",
            "y": "global_signal_amplitude",
            "order": alert_order,
        }

        mental_plot_dict = {
            "data": data_df.groupby(["subj_ID", "mental.state"])[
                "global_signal_amplitude"
            ]
            .mean()
            .reset_index(),
            "x": "mental.state",
            "y": "global_signal_amplitude",
            "order": mental_order,
        }

        pt.RainCloud(
            **alert_plot_dict,
            ax=a[lag, 0],
            edgecolor="white",
            jitter=1,
            bw=1,
            width_viol=1,
            palette=color_dict,
        )
        sns.pointplot(**alert_plot_dict, color="black", ax=a[lag, 0])

        pt.RainCloud(
            **mental_plot_dict,
            ax=a[lag, 1],
            edgecolor="white",
            jitter=1,
            bw=1,
            width_viol=1,
            palette=color_dict,
        )
        sns.pointplot(**mental_plot_dict, color="black", ax=a[lag, 1])

        a[lag, 0].set_xlabel("")
        a[lag, 0].set_ylabel(f"Global Signal Amplitude: Lag {lag}", fontsize=14)
        a[lag, 0].tick_params(axis="both", labelsize=14)
        a[lag, 0].set_xlim(a[lag, 0].get_xlim()[0] - 0.3, a[lag, 0].get_xlim()[1] - 0.3)

        a[lag, 1].set_xlabel("")
        a[lag, 1].set_ylabel("")
        a[lag, 1].set_xticklabels(["ONTASK", "OFFTASK", "BLANK"])
        a[lag, 1].tick_params(axis="both", labelsize=14)
        a[lag, 1].set_xlim(a[lag, 1].get_xlim()[0] - 0.3, a[lag, 1].get_xlim()[1] - 0.3)

        ####################################################################################################
        ####################################################################################################
        ####################################################################################################

        alert_pvals_df = pval_df[
            ~pval_df["contrast"].str.contains(":")
            & pval_df["contrast"].str.contains("|".join(alert_order))
        ]
        alert_pairs = [
            (x.split(" - ")[0], x.split(" - ")[1])
            for x in alert_pvals_df["contrast"].values
        ]
        alert_pvals = alert_pvals_df["p.value"].values

        annotator = Annotator(a[lag, 0], alert_pairs, **alert_plot_dict)
        annotator.configure(test=None, text_format="simple", hide_non_significant=True)
        annotator.set_pvalues(alert_pvals)
        annotator.annotate()

        mental_pvals_df = pval_df[
            ~pval_df["contrast"].str.contains(":")
            & pval_df["contrast"].str.contains("|".join(mental_order))
        ]
        mental_pairs = [
            (x.split(" - ")[0], x.split(" - ")[1])
            for x in mental_pvals_df["contrast"].values
        ]
        mental_pvals = mental_pvals_df["p.value"].values

        annotator = Annotator(a[lag, 1], mental_pairs, **mental_plot_dict)
        annotator.configure(
            test=None, text_format="simple", hide_non_significant=True, fontsize=15
        )
        annotator.set_pvalues(mental_pvals)
        annotator.annotate()

    f.suptitle(f"Parcel: {parcel}, Regress GS: {gs}, Fit Events: {fit}", fontsize=20)
    f.tight_layout()
# %%
