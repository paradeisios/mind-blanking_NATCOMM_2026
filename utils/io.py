import pandas as pd
import numpy as np
import scipy.io as sio

# import h5py


def get_pattern_dataset(parcel, pattern_dir, gs, fit):
    files = (pattern_dir / f"parcel_{parcel}" / f"gs_{gs}" / f"fit_events_{fit}").glob(
        f"sub-*_parcel_{parcel}_gs_{gs}_fit_events_{fit}_patterns.csv.gz"
    )
    df = pd.concat(
        [pd.read_csv(file, compression="gzip", low_memory=False) for file in files]
    )
    return df


def make_events_array(lag_file):

    df = pd.read_csv(lag_file)
    old_array = df["event"].values

    return old_array


def extend_events(df, events_column, how_many=6, lag=0, extend=0):

    where_probe = df.query(f'{events_column} != "-1"')

    extended_array = np.repeat("-1", df.shape[0]).astype(object)
    time_array = np.repeat("-1", df.shape[0]).astype(object)

    for ii, row in where_probe.iterrows():

        if int(row["index"]) < how_many:
            pass
        else:
            start = ii - how_many + lag
            end = ii + lag + extend

            extended_array[start:end] = row[events_column]
            time_array[start:end] = list(range(-how_many + 1, extend + 1, 1))

    return extended_array, time_array


# def make_pattern_dataset(pattern_dir, parcel, gs, fit):

#     h5_subject_files = list(
#         pattern_dir.glob(
#             f"**/sub-*_parcel-{parcel}_gs-{gs}_fit-events-{fit}_patterns.h5"
#         )
#     )

#     data_dict = {
#         "alert_pointer": [],
#         "mental_pointer": [],
#         "patterns": [],
#         "run_pointer": [],
#         "subj_pointer": [],
#     }

#     for ii, fname in enumerate(h5_subject_files):
#         print(f"{ii} / {len(list(h5_subject_files))}")
#         with h5py.File(fname, "r") as h5f:
#             for key in data_dict.keys():
#                 data_dict[key].append(h5f[key][()])

#     for key in data_dict.keys():
#         data_dict[key] = np.concatenate(data_dict[key], axis=0)

#     out_dir = pattern_dir / f"parcel_{parcel}" / f"gs_{gs}" / f"fit_events_{fit}"
#     out_dir.mkdir(parents=True, exist_ok=True)

#     out_name = (
#         out_dir / f"patterns_parcel-{parcel}_gs-{gs}_fit-events-{fit}_patterns.h5"
#     )

#     with h5py.File(out_name, "w") as h5f:
#         for key, value in data_dict.items():
#             if isinstance(value, np.ndarray):
#                 h5f.create_dataset(key, data=value, compression="gzip")


def clean_subject_patterns(pattern_dir, parcel, gs, fit):

    pattern_fname = (
        pattern_dir
        / f"parcel_{parcel}"
        / f"gs_{gs}"
        / f"fit_events_{fit}"
        / f"patterns_parcel-{parcel}_gs-{gs}_fit-events-{fit}_patterns.h5"
    )

    if not pattern_fname.exists():
        raise FileNotFoundError(f"The file '{pattern_fname}' does not exist.")

    h5_subject_files = list(
        pattern_dir.glob(
            f"**/sub-*_parcel-{parcel}_gs-{gs}_fit-events-{fit}_patterns.h5"
        )
    )

    for file in h5_subject_files:
        file.unlink()


def load_mat_patterns(pattern_dir, parcel, gs, fit, rest=False):

    mat_subject_files = list(
        pattern_dir.glob(
            f"**/sub-*_parcel-{parcel}_gs-{gs}_fit-events-{fit}_patterns.mat"
        )
    )

    if rest:
        data_dict = {
            "patterns": [],
            "subj_pointer": [],
        }

    else:
        data_dict = {
            "alert_pointer": [],
            "mental_pointer": [],
            "patterns": [],
            "run_pointer": [],
            "subj_pointer": [],
        }

    for file in mat_subject_files:
        mat = sio.loadmat(file)
        for key in data_dict.keys():
            if key == "mental_pointer" or key == "alert_pointer":
                data_dict[key].append([x[0] for x in mat[key][0]])
            elif key == "subj_pointer" or key == "run_pointer":
                data_dict[key].append(mat[key][0])
            else:
                data_dict[key].append(mat[key])

        for key in data_dict.keys():
            if len(data_dict[key]) != 38:
                raise ValueError(
                    f"Expected array of 38 items, instead key={key}, gs={gs}, fit={fit} yielded {len(data_dict[key])} items"
                )

        for key in data_dict.keys():
            data_dict[key] = np.concatenate(data_dict[key], axis=0)

        len_patterns = data_dict["patterns"].shape[0]

        for key in data_dict.keys():
            if data_dict[key].shape[0] != len_patterns:
                raise ValueError(
                    f"Pattern shape = {data_dict['patterns'].shape}, {key} shape = {data_dict[key]} = {data_dict[key].shape[0] }"
                )

    return data_dict


def load_gs_data(global_signal_dir, parcel, gs, fit, item):
    gs_files = global_signal_dir.glob(
        f"parcel_{parcel}/gs_{gs}/fit_events_{fit}/sub-*_run-*_amp-per-{item}_parcel-{parcel}_gs-{gs}_fit-events-{fit}.csv"
    )
    df = pd.concat([pd.read_csv(file) for file in gs_files])
    return df


def load_and_clean_gs_data(global_signal_dir, parcel, gs, fit, item, lag):

    df = load_gs_data(global_signal_dir, parcel, gs, fit, item)
    df = df.reset_index()
    extended_array, _ = extend_events(
        df=df, events_column="report", how_many=6, lag=lag, extend=0
    )
    df["state"] = extended_array
    # df["mean_gs_amp"] = df[[str(x) for x in range(parcel + 19)]].mean(axis=1)
    filtered_df = df.query("state != '-1'")

    filtered_df = filtered_df.replace({"NORECALL": "MINDBLANK"})

    return filtered_df


def prepare_classification_dataset(pattern_dir, parcel, gs, fit, item, lag):

    # load dataset dictionary
    data_dict = load_mat_patterns(pattern_dir, parcel, gs, fit)

    # convert to dataframe for easier manipulation
    df = pd.DataFrame(
        data_dict["patterns"],
        columns=[f"conn_{x}" for x in range(data_dict["patterns"].shape[1])],
    ).reset_index()

    # add the various indices
    df["report"] = data_dict[f"{item}_pointer"]
    df["report"] = df["report"].str.split("_", expand=True)[0]
    df["subj_id"] = data_dict["subj_pointer"]
    df["id"] = pd.factorize(df["subj_id"])[0]

    # add a labels column that includes the preprobe period
    extended_array, _ = extend_events(df=df, events_column="report", lag=lag)
    df["labels"] = extended_array

    # filter rest period
    df = df.query("labels != '-1'")

    # group labels indices for classification and return the positive label
    if item == "mental":
        df = df.replace({"labels": {"NORECALL": "MINDBLANK"}})
        pos_label = "MINDBLANK"
    elif item == "alert":
        df = df.replace({"labels": {"ExAlert": "Alert", "ExSleepy": "Sleepy"}})
        pos_label = "Sleepy"
    else:
        raise ValueError(f"Expected 'mental' or 'alert', got {item}")

    return df, pos_label


def load_order_file(atlas_dir, parcel, add_subcortical=True):

    atlas_fname = (
        atlas_dir
        / f"tpl-MNI152NLin2009cAsym_atlas-Schaefer2018_desc-{parcel}Parcels7Networks_dseg.tsv"
    )

    atlas_df = pd.read_csv(atlas_fname, sep="\t")

    if add_subcortical:
        subcort_atlas_fname = atlas_dir / "lut_cortsubcort.txt"
        column_names = ["index", "name", "a", "b", "c", "d"]

        subcort_df = pd.read_csv(
            subcort_atlas_fname, sep="\s+", header=None, names=column_names
        )
        subcort_df["index"] = subcort_df["index"] + parcel
        subcort_df["name"] = subcort_df["name"].apply(lambda x: "Subcort_" + x)

        atlas_df = pd.concat(
            [atlas_df[["name", "index"]], subcort_df[["name", "index"]]]
        )

    return atlas_df


def vector_to_matrix(patterns, parcel, add_subcortical=True):

    parcel += 19 if add_subcortical else parcel

    idx = np.where(np.tril(np.ones((parcel, parcel)), k=-1))
    patts = np.zeros((parcel, parcel))
    patts[idx] = patterns
    patts = patts + patts.T

    return patts


def load_distance_csv(distance_dir, parcel, gs, fit, metric, cluster):

    distance_fname = (
        distance_dir
        / f"parcel_{parcel}"
        / f"gs_{gs}"
        / f"fit_events_{fit}"
        / f"distances_metric-{metric}_cluster-{cluster}_parcel-{parcel}_gs-{gs}_fit-events-{fit}.tsv.gz"
    )

    distance_df = pd.read_csv(distance_fname, sep="\t")
    distance_df["alert"] = distance_df["alert"].str.split("_", expand=True)[0]
    distance_df["mental"] = distance_df["mental"].str.split("_", expand=True)[0]
    distance_df = distance_df.replace({"NORECALL": "MINDBLANK"})

    return distance_df
