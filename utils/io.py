import pandas as pd
import numpy as np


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

        start = ii - how_many + lag
        end = ii + lag + extend

        extended_array[start:end] = row["report"]
        time_array[start:end] = list(range(-how_many + 1, extend + 1, 1))

    return extended_array, time_array
