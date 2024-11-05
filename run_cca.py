# %%
from pathlib import Path

import pandas as pd
import scipy.io as sio
from sklearn.cross_decomposition import CCA

from utils.io import load_mat_patterns

# %%


def rename_columns(col):
    # Extract the indices after "from_" and "to_"
    parts = col.split("_")
    return f"t{parts[-3]}{parts[-1]}"


# %%
raw_dir = Path("/data/project/mb_monash/raw/")

bids_dir = Path("/data/project/mb_monash/bids/")
pattern_dir = bids_dir / "derivatives" / "analysis" / "with_subcortical" / "patterns"
kmeans_dir = bids_dir / "derivatives" / "analysis" / "with_subcortical" / "kmeans"
cca_dir = bids_dir / "derivatives" / "analysis" / "with_subcortical" / "cca"

cca_dir.mkdir(parents=True, exist_ok=True)

# %%
cluster = [3, 4, 5, 6, 7]
fit_events = [False]
gs_opt = [False]
parcels = [100]
metric_names = ["manhattan", "euclidean", "cosine"]

cluster = 4
fit = False
gs = False
parcel = 100
metric = "manhattan"

# %%
patterns = load_mat_patterns(pattern_dir, parcel, gs, fit)

df = pd.DataFrame(
    patterns["patterns"],
    columns=[f"conn_{x}" for x in range(patterns["patterns"].shape[1])],
)
df["subject"] = patterns["subj_pointer"]
df["run"] = patterns["run_pointer"]


# %%
kmeans_file = (
    kmeans_dir
    / f"parcel_{parcel}"
    / f"gs_{gs}"
    / f"fit_events_{fit}"
    / f"kmeans_metric-{metric}_cluster-{cluster}_parcel-{parcel}_gs-{gs}_fit-events-{fit}.mat"
)

kmeans = sio.loadmat(kmeans_file, simplify_cells=True)

df["labels"] = kmeans["sorted_labels"]
# %%
markov_dfs = []

for group, conn_df in df.groupby(["subject", "run"]):

    sequence = conn_df["labels"].values

    states = sorted(set(sequence))
    transition_counts = {f"prob_from_{i}_to_{j}": 0 for i in states for j in states}

    # Count the transitions
    for current_state, next_state in zip(sequence[:-1], sequence[1:]):
        transition_counts[f"prob_from_{current_state}_to_{next_state}"] += 1

    # Convert counts to probabilities by normalizing
    transition_probabilities = {}
    for i in states:
        # Get the total transitions from state i
        total_transitions_from_i = sum(
            transition_counts[f"prob_from_{i}_to_{j}"] for j in states
        )

        if total_transitions_from_i > 0:
            # Normalize the counts to get probabilities
            for j in states:
                transition_probabilities[f"prob_from_{i}_to_{j}"] = (
                    transition_counts[f"prob_from_{i}_to_{j}"]
                    / total_transitions_from_i
                )
        else:
            # No transitions from state i, so probability is zero for all transitions
            for j in states:
                transition_probabilities[f"prob_from_{i}_to_{j}"] = 0.0

    # Convert the dictionary to a pandas dataframe (one row as vector)
    markov_df = pd.DataFrame([transition_probabilities])
    markov_df[["sub", "run"]] = group
    markov_dfs.append(markov_df)
# %%
markov_df = pd.concat(markov_dfs)
markov_df = markov_df.fillna(0)
markov_df = markov_df.sort_values(by=["sub", "run"])
# %%
sw_fname = raw_dir / "MW_MRI_SW_Behav_PerProbe.csv"
sw_df = pd.read_csv(sw_fname)

for subject in sw_df["SubID"].unique():
    subj_id = subject.split("MWMRI")[-1]
    for run in range(1, 5):
        file = Path(
            f"/data/project/mb_monash/raw/Timing2/fulldesignmat_s{subj_id}_Block{run}.csv"
        )
        block_df = pd.read_csv(file)


# %%


frontal = [
    "Fp1",
    "Fp2",
    "F3",
    "F4",
    "F7",
    "F8",
    "Fz",
    "AF3",
    "AF4",
    "AF7",
    "AF8",
    "F1",
    "F2",
    "Fpz",
]
middle = [
    "C3",
    "C4",
    "Cz",
    "FC1",
    "FC2",
    "CP1",
    "CP2",
    "FC5",
    "FC6",
    "CP5",
    "CP6",
    "C1",
    "C2",
    "FC3",
    "FC4",
    "CP3",
    "CP4",
    "C5",
    "C6",
    "TP9",
    "TP10",
    "FT7",
    "FT8",
    "TP7",
    "TP8",
    "FT9",
    "FT10",
    "CPz",
]
back = [
    "P3",
    "P4",
    "O1",
    "O2",
    "Pz",
    "Oz",
    "POz",
    "PO3",
    "PO4",
    "P1",
    "P2",
    "P5",
    "P6",
    "PO7",
    "PO8",
]

# %%

sw_dfs = []
for group, tmp_df in sw_df.groupby(["SubID", "Block"]):

    frontal_df = tmp_df.query("Elec in @frontal").fillna(0)
    middle_df = tmp_df.query("Elec in @middle").fillna(0)
    back_df = tmp_df.query("Elec in @back").fillna(0)

    res = {
        # Frontal region
        "front_amp": frontal_df["SW_amplitude"].mean(),
        "front_freq": frontal_df["SW_frequency"].mean(),
        "front_down": frontal_df["SW_downslope"].mean(),
        "front_up": frontal_df["SW_upslope"].mean(),
        # Middle region
        "middle_amp": middle_df["SW_amplitude"].mean(),
        "middle_freq": middle_df["SW_frequency"].mean(),
        "middle_down": middle_df["SW_downslope"].mean(),
        "middle_up": middle_df["SW_upslope"].mean(),
        # Back region
        "back_amp": back_df["SW_amplitude"].mean(),
        "back_freq": back_df["SW_frequency"].mean(),
        "back_down": back_df["SW_downslope"].mean(),
        "back_up": back_df["SW_upslope"].mean(),
    }

    res["sub"] = f"sub-{group[0].replace('MWMRI','')}"
    res["run"] = group[1]

    sw_dfs.append(pd.DataFrame([res]))

sw_df = pd.concat(sw_dfs)

# %%
merged_df = markov_df.merge(sw_df, on=["run", "sub"], how="inner")

X = merged_df[transition_counts.keys()]
Y = merged_df[[x for x in res.keys() if x not in ["sub", "run"]]]

X_mc = (X - X.mean()) / (X.std())
Y_mc = (Y - Y.mean()) / (Y.std())

X_mc.columns = [rename_columns(col) for col in X_mc.columns]

# CCA Object and Model Fitting
ca = CCA()
X_c, Y_c = ca.fit_transform(X_mc, Y_mc)

cc_res = pd.DataFrame(
    {
        "CCX_1": X_c[:, 0],
        "CCY_1": Y_c[:, 0],
        "CCX_2": X_c[:, 1],
        "CCY_2": Y_c[:, 1],
    }
)
# %%
import seaborn as sns
import matplotlib.pyplot as plt


f, a = plt.subplots(1, 2, figsize=(15, 5))
sns.scatterplot(x="CCX_1", y="CCY_1", data=cc_res, ax=a[0])
sns.scatterplot(x="CCX_2", y="CCY_2", data=cc_res, ax=a[1])
for i in range(2):
    a[i].grid(True)

a[0].set_xlabel("Dynamic Transitions Latent Variable")
a[0].set_ylabel("Phenomenological Latent Variable")
# %%
f, a = plt.subplots(1, 2, figsize=(20, 5), sharey=True)
sns.set_context("talk", font_scale=0.7)

dfx = pd.DataFrame(
    {"Weight": ca.x_weights_[:, 0], "Transition": X_mc.columns.to_list()}
)
dfy = pd.DataFrame(
    {"Weight": ca.y_weights_[:, 0], "Behavioural": Y_mc.columns.to_list()}
)

sns.barplot(
    x="Transition",
    y="Weight",
    data=dfx,
    ax=a[0],
    order=dfx.sort_values("Weight", ascending=False).Transition,
)
sns.barplot(
    x="Behavioural",
    y="Weight",
    data=dfy,
    ax=a[1],
    order=dfy.sort_values("Weight", ascending=False).Behavioural,
)


# %%

ccX_df = X_mc.copy()
ccX_df["CCX_1"] = X_c[:, 0]
ccX_df["CCX_2"] = X_c[:, 1]

corr_X_df = ccX_df.corr(method="pearson")

ccY_df = Y_mc.copy()
ccY_df["CCY_1"] = Y_c[:, 0]
ccY_df["CCY_2"] = Y_c[:, 1]

corr_Y_df = ccY_df.corr(method="pearson")

row = [f"t{i}{j}" for i in [0, 1, 2, 3, 4] for j in [0, 1, 2, 3, 4]]

f, a = plt.subplots(2, figsize=(10, 8))
dfx = pd.DataFrame({"Correlation": corr_X_df.loc[row, "CCX_1"], "Transition": row})
dfy = pd.DataFrame(
    {
        "Correlation": corr_Y_df.loc[
            [x for x in res.keys() if x not in ["sub", "run"]], "CCY_1"
        ],
        "SW": [x for x in res.keys() if x not in ["sub", "run"]],
    }
)


sns.barplot(
    x="Transition",
    y="Correlation",
    data=dfx,
    order=dfx.sort_values("Correlation", ascending=False).Transition,
    ax=a[0],
)

sns.barplot(
    x="SW",
    y="Correlation",
    data=dfy,
    order=dfy.sort_values("Correlation", ascending=False).SW,
    ax=a[1],
)


f.tight_layout()
# %%

ccX_df = X_mc.copy()
ccX_df["CCX_1"] = X_c[:, 0]
ccX_df["CCX_2"] = X_c[:, 1]

corr_X_df = ccX_df.corr(method="pearson")

ccY_df = Y_mc.copy()
ccY_df["CCY_1"] = Y_c[:, 0]
ccY_df["CCY_2"] = Y_c[:, 1]

corr_Y_df = ccY_df.corr(method="pearson")

row = [f"t{i}{j}" for i in [0, 1, 2, 3, 4] for j in [0, 1, 2, 3, 4]]

f, a = plt.subplots(2, figsize=(10, 8))
dfx = pd.DataFrame({"Correlation": corr_X_df.loc[row, "CCX_2"], "Transition": row})
dfy = pd.DataFrame(
    {
        "Correlation": corr_Y_df.loc[
            [x for x in res.keys() if x not in ["sub", "run"]], "CCY_2"
        ],
        "SW": [x for x in res.keys() if x not in ["sub", "run"]],
    }
)


sns.barplot(
    x="Transition",
    y="Correlation",
    data=dfx,
    order=dfx.sort_values("Correlation", ascending=False).Transition,
    ax=a[0],
)

sns.barplot(
    x="SW",
    y="Correlation",
    data=dfy,
    order=dfy.sort_values("Correlation", ascending=False).SW,
    ax=a[1],
)

# %%
