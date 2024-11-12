# %%
from pathlib import Path
import ptitprince as pt

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from statannotations.Annotator import Annotator

# %%
bids_dir = Path("/data/project/mb_monash/bids/")
behavioral_dir = bids_dir / "derivatives" / "behavioral"
figure_dir = (
    bids_dir
    / "derivatives"
    / "analysis"
    / "with_subcortical"
    / "figures"
    / "behavioral"
)

# %%
f, a = plt.subplots(1, 2, figsize=(12, 4))

for ii, state in enumerate(["mental", "alert"]):

    order = (
        ["MINDBLANK", "MINDWANDER", "ONTASK"]
        if state == "mental"
        else ["ExSleepy", "Sleepy", "Alert", "ExAlert"]
    )

    xticks = (
        ["BLANK", "OFFTASK", "ONTASK"]
        if state == "mental"
        else ["EXSLEEPY", "SLEEPY", "ALERT", "EXALERT"]
    )

    prop_df = pd.read_csv(
        behavioral_dir / "dataframes" / f"behavioral_{state}_state_proportions.csv"
    )
    pvals_df = pd.read_csv(
        behavioral_dir / "results" / f"results_{state}_state_proportions.csv"
    )

    plot_dict = {
        "data": prop_df,
        "x": f"{state}_state",
        "y": "props",
        "order": order,
    }

    pt.RainCloud(
        **plot_dict,
        ax=a[ii],
        edgecolor="white",
        jitter=1,
        bw=1,
        width_viol=1,
    )
    sns.pointplot(**plot_dict, color="black", ax=a[ii])

    pairs = [
        (x.split(" - ")[0], x.split(" - ")[1]) for x in pvals_df["contrast"].values
    ]

    annotator = Annotator(a[ii], pairs, **plot_dict)
    annotator.configure(
        test=None, text_format="simple", hide_non_significant=True, fontsize=15
    )
    pvals = [
        x["p.value"] if (x["p.value"] < 0.05) and (x["p.model"] < 0.05) else 1
        for _, x in pvals_df.iterrows()
    ]
    annotator.set_pvalues(pvals)
    annotator.annotate()
    a[ii].set_xlabel("")
    if ii == 0:
        a[ii].set_ylabel("Proportion of reponses", fontsize=18)
    else:
        a[ii].set_ylabel("")
    a[ii].set_xticklabels(xticks)
    a[ii].tick_params(axis="both", which="major", labelsize=15)
    a[ii].set_yticks([0, 0.5, 1])

    current_xlim = a[ii].get_xlim()
    a[ii].set_xlim(current_xlim[0] - 0.3, current_xlim[1])

# %%
f, a = plt.subplots(1, 2, figsize=(12, 4))

for ii, state in enumerate(["mental", "alert"]):

    order = (
        ["MINDBLANK", "MINDWANDER", "ONTASK"]
        if state == "mental"
        else ["ExSleepy", "Sleepy", "Alert", "ExAlert"]
    )

    xticks = (
        ["BLANK", "OFFTASK", "ONTASK"]
        if state == "mental"
        else ["EXSLEEPY", "SLEEPY", "ALERT", "EXALERT"]
    )

    rt_df = pd.read_csv(
        behavioral_dir / "dataframes" / f"behavioral_rt_{state}_states.csv"
    )
    pvals_df = pd.read_csv(
        behavioral_dir / "results" / f"results_rt_{state}_states.csv"
    )

    plot_dict = {
        "data": rt_df,
        "x": f"{state}_state",
        "y": f"{state}_rt",
        "order": order,
    }

    pt.RainCloud(
        **plot_dict,
        ax=a[ii],
        edgecolor="white",
        jitter=1,
        bw=1,
        width_viol=1,
    )

    sns.pointplot(**plot_dict, color="black", ax=a[ii])

    pairs = [
        (x.split(" - ")[0], x.split(" - ")[1]) for x in pvals_df["contrast"].values
    ]

    annotator = Annotator(a[ii], pairs, **plot_dict)
    annotator.configure(
        test=None, text_format="simple", hide_non_significant=True, fontsize=15
    )
    pvals = [
        x["p.value"] if (x["p.value"] < 0.05) and (x["p.model"] < 0.05) else 1
        for _, x in pvals_df.iterrows()
    ]
    annotator.set_pvalues(pvals)
    annotator.annotate()
    a[ii].set_xlabel("")
    if ii == 0:
        a[ii].set_ylabel("Reaction time (s)", fontsize=18)
    else:
        a[ii].set_ylabel("")
    a[ii].set_xticklabels(xticks)
    a[ii].tick_params(axis="both", which="major", labelsize=15)

    current_xlim = a[ii].get_xlim()
    a[ii].set_xlim(current_xlim[0] - 0.3, current_xlim[1])

# %%
