import pandas as pd


def get_pattern_dataset(parcel, pattern_dir, gs, fit):
    files = (pattern_dir / f"parcel_{parcel}" / f"gs_{gs}" / f"fit_events_{fit}").glob(
        f"sub-*_parcel_{parcel}_gs_{gs}_fit_events_{fit}_patterns.csv.gz"
    )
    df = pd.concat(
        [pd.read_csv(file, compression="gzip", low_memory=False) for file in files]
    )
    return df
