networks = ["Default", "DorsAttn", "SalVentAttn", "Cont", "Limbic", "SomMot", "Vis"]
plot_names = [
    "Default",
    "Dorsal",
    "Ventral",
    "Control",
    "Limbic",
    "Somatomotor",
    "Visual",
]


# %%
for parcel in parcels:

    pattern_file = out_dir / f"Patterns_parcel_{parcel}.mat"
    data = sio.loadmat(pattern_file)
    conn_patterns = data["Patterns"]
    conn_patterns[np.isnan(conn_patterns)] = 0

    for cluster in clusters:

        print(f"Working on parcel {parcel}, cluster {cluster}")
        kmeans = KMeans(
            n_clusters=cluster, n_init=500, max_iter=200, random_state=state
        ).fit(conn_patterns.T)
        with open(out_dir / f"kmeans_model_parcel_{parcel}_k_{cluster}.pkl", "wb") as f:
            pickle.dump(kmeans, f)


# %%
import matplotlib.pyplot as plt
import seaborn as sns


for parcel in parcels:
    for cluster in clusters:

        with open(
            out_dir / f"kmeans_model_parcel_{parcel}_k_{cluster}.pkl", "rb"
        ) as model:
            kmeans = pickle.load(model)

        order_file = (
            atlas_dir
            / f"tpl-MNI152NLin2009cAsym_atlas-Schaefer2018_desc-{parcel}Parcels7Networks_dseg.tsv"
        )
        order = pd.read_csv(order_file, sep="\t")

        # create connectivity matrixes
        idx = np.where(np.tril(np.ones((parcel, parcel)), k=-1))
        patts = np.zeros((parcel, parcel, cluster))
        for i in range(cluster):
            patts[:, :, i][idx] = kmeans.cluster_centers_[i, :]
            patts[:, :, i] = patts[:, :, i] + patts[:, :, i].T

        # fix ordering
        new_order = []
        inds = {}
        curr = 0
        lims = {}
        for network in networks:
            new = order["name"].loc[order["name"].str.contains(network)].index.values
            new_order.append(new)
            inds[network] = int(len(new) / 2) + curr
            lims[network] = [curr, len(new) + curr]
            curr += len(new)
        new_order = np.concatenate(new_order)

        cents = np.zeros_like(patts)
        for i in range(cluster):
            cents[:, :, i] = patts[new_order, :, i][:, new_order]

        stability_order = np.array(
            [np.std(cents[:, :, i]) for i in range(cents.shape[2])]
        )

        # plot matrixes
        f, a = plt.subplots(1, cluster, figsize=(20, 5))

        for i, order in enumerate(stability_order.argsort()[::-1]):
            sns.heatmap(
                cents[:, :, order],
                cmap="RdBu_r",
                ax=a[i],
                vmin=-1,
                vmax=1,
                square=True,
                cbar=False,
            )
            a[i].set_yticks(list(inds.values()), plot_names)
            a[i].set_xticks(list(inds.values()), plot_names)

            a[i].tick_params(axis="both", which="major", labelsize=12)

            a[i].set_xticklabels(a[i].get_xticklabels(), rotation=45)
            a[i].set_yticklabels(a[i].get_yticklabels(), rotation=15)

            # add square boxes to track networks
            for network in lims.keys():
                a[i].hlines(
                    lims[network][0],
                    lims[network][0],
                    lims[network][1],
                    color="k",
                    linewidth=2,
                )
                a[i].hlines(
                    lims[network][1],
                    lims[network][0],
                    lims[network][1],
                    color="k",
                    linewidth=2,
                )
                a[i].vlines(
                    lims[network][0],
                    lims[network][0],
                    lims[network][1],
                    color="k",
                    linewidth=2,
                )
                a[i].vlines(
                    lims[network][1],
                    lims[network][0],
                    lims[network][1],
                    color="k",
                    linewidth=2,
                )

        f.suptitle(f"Parcel={parcel}, k={cluster}", fontsize=20)
        f.tight_layout()
# %%
