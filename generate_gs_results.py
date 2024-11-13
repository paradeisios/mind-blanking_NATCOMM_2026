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
from utils.lists.list_items import items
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
item = "alert"

# %%
df = load_and_clean_gs_data(global_signal_dir, parcel, gs, fit, item, lag)

pvals_file = list(
    global_signal_dir.glob(
        f"**/results_amp-per-{item}_parcel-{parcel}_gs-{gs}_fit-events-{fit}_lag-{lag}.csv"
    )
)[0]

pvals_df = pd.read_csv(pvals_file)

# %%
order = ["ExAlert", "Alert", "Sleepy", "ExSleepy"]

f, a = plt.subplots(figsize=(10, 8))

plot_dict = {
    "data": df,
    "x": "state",
    "y": "global_signal_amplitude",
    "order": order,
}
pt.RainCloud(
    **plot_dict,
    ax=a,
    edgecolor="white",
    jitter=1,
    bw=1,
    width_viol=1,
    palette=color_dict,
)
sns.pointplot(**plot_dict, color="black", ax=a)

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
a.set_ylabel("Global Signal Amplitude", fontsize=15)
a.tick_params(axis="both", which="major", labelsize=15)
a.set_xticklabels(["EXALERT", "ALERT", "SLEEPY", "EXSLEEPY"])

current_xlim = a.get_xlim()
a.set_xlim(current_xlim[0] - 0.25, current_xlim[1] - 0.3)
# %%
for item in ["alert"]:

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

            df = load_and_clean_gs_data(global_signal_dir, parcel, gs, fit, item, lag)

            pvals_file = list(
                global_signal_dir.glob(
                    f"**/results_amp-per-{item}_parcel-{parcel}_gs-{gs}_fit-events-{fit}_lag-{lag}.csv"
                )
            )[0]

            pvals_df = pd.read_csv(pvals_file)

            plot_dict = {
                "data": df.groupby(["subj_ID", "state"])["global_signal_amplitude"]
                .mean()
                .reset_index(),
                "x": "state",
                "y": "global_signal_amplitude",
                "order": order,
            }

            sns.pointplot(**plot_dict, color="black", ax=a)
            sns.violinplot(
                **plot_dict, linecolor="black", ax=a, linewidth=2, palette=color_dict
            )

            # pairs = [
            #     (x.split(" - ")[0], x.split(" - ")[1])
            #     for x in pvals_df["contrast"].values
            # ]

            # annotator = Annotator(a, pairs, **plot_dict)
            # annotator.configure(
            #     test=None, text_format="simple", hide_non_significant=True, fontsize=12
            # )
            # pvals = [
            #     x["p.value"] if (x["p.value"] < 0.05) and (x["panov"] < 0.05) else 1
            #     for _, x in pvals_df.iterrows()
            # ]
            # annotator.set_pvalues(pvals)
            # annotator.annotate()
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
interaction_df = pd.read_csv(global_signal_dir / "interactions.csv")

f, a = plt.subplots(figsize=(7, 5))
plot_dict = {
    "data": interaction_df,
    "x": "alert.state",
    "y": "global_signal_amplitude",
    "hue": "mental.state",
    "order": order,
}

sns.pointplot(**plot_dict, palette=color_dict, ax=a)

a.set_xlabel("")
a.set_ylabel("Global Signal Amplitude", fontsize=14)
a.tick_params(axis="both", which="major", labelsize=14)
a.set_xticklabels(["EXALERT", "ALERT", "SLEEPY", "EXSLEEPY"])

current_xlim = a.get_xlim()
a.set_xlim(current_xlim[0] + 0.25, current_xlim[1] - 0.3)


recode_dict = {"MINDBLANK": "BLANK", "ONTASK": "ONTASK", "MINDWANDER": "OFFTASK"}
handles, labels = a.get_legend_handles_labels()
new_labels = [recode_dict[label] for label in labels]
a.legend(
    handles=handles, labels=new_labels, title=None, loc="upper left", prop={"size": 13}
)
# %%
