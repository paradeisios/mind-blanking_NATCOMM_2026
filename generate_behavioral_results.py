# %%
from pathlib import Path
import ptitprince as pt

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from statannotations.Annotator import Annotator

# %%
color_dict = {
    x: sns.color_palette("colorblind")[ii]
    for ii, x in enumerate(
        ["ONTASK", "MINDWANDER", "MINDBLANK", "ExAlert", "ExSleepy", "Alert", "Sleepy"]
    )
}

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
f, a = plt.subplots(1, 2, figsize=(11, 4))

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
        palette=color_dict,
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
        a[ii].set_ylabel("Proportion of reponses", fontsize=15)
    else:
        a[ii].set_ylabel("")
    a[ii].set_xticklabels(xticks)
    a[ii].tick_params(axis="both", which="major", labelsize=14)
    a[ii].set_yticks([0, 0.5, 1])

    current_xlim = a[ii].get_xlim()
    a[ii].set_xlim(current_xlim[0] - 0.3, current_xlim[1])

# %%
f, a = plt.subplots(1, 2, figsize=(11, 4))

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
        palette=color_dict,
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
        a[ii].set_ylabel("Reaction time (s)", fontsize=15)
    else:
        a[ii].set_ylabel("")
    a[ii].set_xticklabels(xticks)
    a[ii].tick_params(axis="both", which="major", labelsize=14)

    current_xlim = a[ii].get_xlim()
    a[ii].set_xlim(current_xlim[0] - 0.3, current_xlim[1])

# %%
report_df = pd.read_csv(behavioral_dir / "dataframes" / "reports.csv")
order = ["ExSleepy", "Sleepy", "Alert", "ExAlert"]

report_prop_dfs = []

for (sub, run), sub_run_df in report_df.groupby(["sub", "run"]):

    total_rep = sub_run_df.shape[0]

    for mental in report_df["mental"].unique():

        for alert in report_df["alert"].unique():

            sub_run_report_df = sub_run_df.query(
                "mental == @mental and alert == @alert"
            )

            props = sub_run_report_df.shape[0] / total_rep

            report_prop_dfs.append(
                pd.DataFrame(
                    [
                        {
                            "sub": sub,
                            "run": run,
                            "mental": mental,
                            "alert": alert,
                            "props": props,
                        }
                    ]
                )
            )
report_prop_df = pd.concat(report_prop_dfs)

# %%
f, a = plt.subplots(figsize=(6, 4))
plot_dict = {
    "data": report_prop_df,
    "x": "alert",
    "y": "props",
    "hue": "mental",
    "order": order,
}

sns.pointplot(**plot_dict, ax=a, palette=color_dict)

a.set_ylabel("Proportion of responses", fontsize=15)
a.tick_params(axis="both", which="major", labelsize=15)
a.set_xlabel("")
a.legend(title=None, loc="upper left")
a.set_ylim([-0.01, 0.4])
a.set_yticks([0, 0.1, 0.2, 0.3])
a.set_xlim([-0.2, 3.2])

recode_dict = {"MINDBLANK": "BLANK", "ONTASK": "ONTASK", "MINDWANDER": "OFFTASK"}
handles, labels = a.get_legend_handles_labels()
new_labels = [recode_dict[label] for label in labels]
a.legend(
    handles=handles, labels=new_labels, title=None, loc="upper left", prop={"size": 13}
)


# %%
f, a = plt.subplots(1, 2, figsize=(10, 4))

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
    prop_df["run"] = prop_df["run"].astype(str)

    plot_dict = {
        "data": prop_df,
        "x": "run",
        "y": "props",
        "hue": f"{state}_state",
        # "order" : order
    }

    sns.pointplot(**plot_dict, ax=a[ii], palette=color_dict)
    a[ii].legend(title=None, loc="upper right")
    if ii == 0:
        a[ii].set_ylabel("Proportion of responses", fontsize=15)
    else:
        a[ii].set_ylabel("")
    a[ii].set_xlabel("Run", fontsize=15)
    a[ii].tick_params(axis="both", which="major", labelsize=15)
    a[ii].set_ylim([-0.02, 0.8])

    if state == "mental":
        recode_dict = {
            "MINDBLANK": "BLANK",
            "ONTASK": "ONTASK",
            "MINDWANDER": "OFFTASK",
        }
        handles, labels = a[ii].get_legend_handles_labels()
        new_labels = [recode_dict[label] for label in labels]
        a[ii].legend(
            handles=handles,
            labels=new_labels,
            title=None,
            prop={"size": 13},
        )
    a[ii].set_ylim([0, 0.9])
    a[ii].set_yticks([0, 0.2, 0.4, 0.6, 0.8])

# %%
