def filter_confound_file(confounds, res_dir, gs=False):

    import string
    import random
    import pandas as pd
    import numpy as np

    df = pd.read_csv(confounds, sep="\t")
    mot_outliers = [x for x in df.columns if "motion_outlier" in x]
    realign_params = (
        [f"rot_{x}" for x in ["x", "y", "z"]]
        + [f"trans_{x}" for x in ["x", "y", "z"]]
        + [f"rot_{x}_derivative1" for x in ["x", "y", "z"]]
        + [f"trans_{x}_derivative1" for x in ["x", "y", "z"]]
    )
    csf = ["c_comp_cor_{:02d}".format(x) for x in range(5)]
    wm = ["w_comp_cor_{:02d}".format(x) for x in range(5)]

    if gs:
        vars = df[wm + csf + realign_params + mot_outliers + ["gs"]].values
    else:
        vars = df[wm + csf + realign_params + mot_outliers].values

    letters = string.ascii_lowercase
    name = "".join(random.choice(letters) for i in range(6))
    out_name = res_dir / "tmp" / name
    out_name.mkdir(exist_ok=True, parents=True)
    np.savetxt(out_name / f"{confounds.split('_')[3]}_desmat.txt", vars)

    confound_txt = str(out_name / f"{confounds.split('_')[3]}_desmat.txt")
    return confound_txt
