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


def make_events_array(lag_file, how_many=6, lag=0):

    df = pd.read_csv(lag_file)
    old_array = df["event"].values

    where_probe = df.query('event != "-1"')

    new_array = np.repeat("-1", df.shape[0]).astype(object)

    for ii, row in where_probe.iterrows():
        new_array[ii - how_many + lag : ii + lag] = row["event"]

    return new_array, old_array
