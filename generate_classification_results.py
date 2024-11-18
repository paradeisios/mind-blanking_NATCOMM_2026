# %%
import pickle
from pathlib import Path

import arviz as az
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from scipy import stats

from utils.io import prepare_classification_dataset, vector_to_matrix, load_order_file
from utils.ml_helper import (
    calculate_confidence_interval,
    get_shap_magnitude,
    generate_importance_df,
    remap_networks,
)
from utils.pattern_helper import reorder_patterns

# %%
bids_dir = Path("/data/project/mb_monash/bids/")
pattern_dir = bids_dir / "derivatives" / "analysis" / "with_subcortical" / "patterns"
classification_dir = (
    bids_dir / "derivatives" / "analysis" / "with_subcortical" / "classification"
)
atlas_dir = bids_dir / "derivatives" / "atlas" / "schaefer_2018" / "with_subcortical"

figure_dir = (
    bids_dir
    / "derivatives"
    / "analysis"
    / "with_subcortical"
    / "figures"
    / "classification"
)
figure_dir.mkdir(parents=True, exist_ok=True)
# %%
lag = 0
gs = False
fit = False
parcel = 100

# %%
dfs = []
for state in ["mental", "alert"]:
    for sample in ["in", "out"]:
        for model in ["brf", "dummy"]:

            print(state, sample, model)

            score_fname = (
                classification_dir
                / f"parcel_{parcel}"
                / f"gs_{gs}"
                / f"fit_events_{fit}"
                / f"sample_{sample}"
                / "scores"
                / f"item-{state}_sample-{sample}_model-{model}_parcel-{parcel}_gs-{gs}_fit-events-{fit}_lag-{lag}_scores.csv"
            )

            scores_df = pd.read_csv(score_fname)

            if state == "mental":
                target = "Mind-Blank"
            elif state == "alert":
                target == "Sleepy"
            else:
                raise NameError

            pretty_dict = {}
            pretty_dict["Target"] = "Blank" if state == "mental" else "Sleepy"
            pretty_dict["Sample"] = "Known" if sample == "in" else "Unknown"
            pretty_dict["Model"] = "BRF" if model == "brf" else "Dummy"
            for score in ["recall", "precision", "f1", "roc_auc", "balanced_accuracy"]:
                mean_score = np.round(scores_df[f"test_{score}"].mean(), 2)
                ci_score = np.round(
                    calculate_confidence_interval(scores_df[f"test_{score}"]), 2
                )
                pretty_dict[score.replace("_", " ").capitalize()] = (
                    f"{mean_score}, [{ci_score[0]},{ci_score[1]}]"
                )

            dfs.append(pd.DataFrame([pretty_dict]))

res = pd.concat(dfs)
print(res)

# %%
X = ["conn.*"]
X_types = {x.split(".")[0]: [x] for x in X}

# %%
for sample in ["in", "out"]:
    for state in ["mental", "alert"]:

        best_model_path = (
            classification_dir
            / f"parcel_{parcel}"
            / f"gs_{gs}"
            / f"fit_events_{fit}"
            / f"sample_{sample}"
            / "estimators"
            / f"item-{state}_sample-{sample}_model-brf_parcel-{parcel}_gs-{gs}_fit-events-{fit}_lag-{lag}_estimator.pkl"
        )

        with open(best_model_path, "rb") as f:
            best_model = pickle.load(f)

        df, pos_label = prepare_classification_dataset(
            pattern_dir=pattern_dir, parcel=parcel, gs=gs, fit=fit, item=state, lag=lag
        )

        magnitude = get_shap_magnitude(
            df=df, pos_label=pos_label, model=best_model, X=X, X_types=X_types
        )

        shap_matrix = vector_to_matrix(magnitude, parcel, add_subcortical=True)
        order = load_order_file(atlas_dir, parcel, add_subcortical=True)
        ordered_pattern, lims, inds, plot_names = reorder_patterns(shap_matrix, order)
        shap_df = generate_importance_df(pattern=ordered_pattern, lims=lims)
        shap_df["Networks"] = shap_df["Networks"].apply(remap_networks)

        score_fname = (
            classification_dir
            / f"parcel_{parcel}"
            / f"gs_{gs}"
            / f"fit_events_{fit}"
            / f"sample_{sample}"
            / "scores"
            / f"item-{state}_sample-{sample}_model-brf_parcel-{parcel}_gs-{gs}_fit-events-{fit}_lag-{lag}_scores.csv"
        )
        dummy_fname = (
            classification_dir
            / f"parcel_{parcel}"
            / f"gs_{gs}"
            / f"fit_events_{fit}"
            / f"sample_{sample}"
            / "scores"
            / f"item-{state}_sample-{sample}_model-dummy_parcel-{parcel}_gs-{gs}_fit-events-{fit}_lag-{lag}_scores.csv"
        )

        model_csv = pd.read_csv(score_fname)
        dummy_csv = pd.read_csv(dummy_fname)
        model_scores = model_csv["test_balanced_accuracy"]
        dummy_scores = dummy_csv["test_balanced_accuracy"]
        model_diff_perc = np.round((model_scores > dummy_scores).mean(), 2)

        f, a = plt.subplots(1, 3, figsize=(14, 4))
        f.subplots_adjust(top=0.82, wspace=0.2)
        hdi = az.hdi(model_scores.values)
        kde_x, kde_y = sns.kdeplot(model_scores, ax=a[0]).get_lines()[0].get_data()
        mean_kde_value = stats.gaussian_kde(model_scores.values)(model_scores.mean())
        a[0].fill_between(kde_x, kde_y, where=(kde_x > 0), color="blue", alpha=0.3)
        a[0].hlines(y=2, xmin=hdi[0], xmax=hdi[1], color="black", lw=2)
        a[0].scatter(
            model_scores.mean(),
            mean_kde_value,
            color="red",
            s=300,
            marker="*",
            zorder=4,
        )
        a[0].set_title(f"Per fold BRF > DUMMY = {model_diff_perc}", fontsize=15)
        y_jitter = np.random.normal(1, 0.1, size=len(model_scores.values))
        a[0].scatter(model_scores.values, y_jitter, color="red", alpha=0.4, s=50)
        a[0].set_xlabel("Balanced Accuracy", fontsize=15)
        a[0].set_ylabel("")

        a[0].annotate(
            "a",
            xy=(-0.1, 1.05),
            xycoords="axes fraction",
            annotation_clip=False,
            size="xx-large",
            fontweight="bold",
        )

        heatmap = sns.heatmap(
            shap_matrix,
            ax=a[1],
            cbar=True,
            square=True,
            cbar_kws={"orientation": "horizontal", "shrink": 0.7},
        )
        a[1].set_yticks(list(inds.values()), plot_names)
        a[1].set_xticks(list(inds.values()), plot_names)
        a[1].xaxis.tick_top()
        cbar = heatmap.collections[0].colorbar
        cbar.ax.xaxis.set_major_formatter(ticker.FormatStrFormatter("%.1e"))
        cbar.set_ticks([cbar.vmin, cbar.vmax])  # Only min and max values
        cbar.ax.set_xticks(cbar.get_ticks())
        cbar.ax.tick_params(labelsize=14)
        cbar.ax.set_position(
            [
                cbar.ax.get_position().x0,
                0.15,
                cbar.ax.get_position().width,
                cbar.ax.get_position().height,
            ]
        )

        a[1].set_aspect("auto")
        a[1].set_title("Matrix of SHAP values", fontsize=15, y=1.22)
        current_pos = a[1].get_position()
        a[1].set_position(
            [
                current_pos.x0,
                current_pos.y0 - 0.1,
                current_pos.width,
                current_pos.height,
            ]
        )

        a[1].annotate(
            "b",
            xy=(-0.1, 1.26),
            xycoords="axes fraction",
            annotation_clip=False,
            size="xx-large",
            fontweight="bold",
        )

        sns.barplot(
            x="SHAP",
            y="Networks",
            data=shap_df.head(10),
            ax=a[2],
        )
        a[2].set_ylabel("")
        a[2].set_xticks(
            [0, shap_df.head(10)["SHAP"].min(), shap_df.head(10)["SHAP"].max()]
        )
        a[2].xaxis.set_major_formatter(ticker.FormatStrFormatter("%.1e"))
        a[2].set_xlabel("mean(|SHAP value|)\n(impact on output magnitude)", fontsize=15)
        a[2].spines[["right", "top"]].set_visible(False)
        a[2].annotate(
            "c",
            xy=(-0.1, 1.05),
            xycoords="axes fraction",
            annotation_clip=False,
            size="xx-large",
            fontweight="bold",
        )

        target = "BLANK" if state == "mental" else "SLEEPY"
        grouping = "Known" if sample == "in" else "Unknown"
        f.suptitle(
            f"Classification of {target} -- Model: Balanced Random Forest, Sample = {grouping}",
            fontsize=15,
        )

        f.savefig(
            figure_dir / f"classify_{state}_sample_{sample}.png",
            dpi=300,
            bbox_inches="tight",
        )
        f.savefig(
            figure_dir / f"classify_{state}_sample_{sample}.pdf",
            format="pdf",
            dpi=300,
            bbox_inches="tight",
        )


# %%
