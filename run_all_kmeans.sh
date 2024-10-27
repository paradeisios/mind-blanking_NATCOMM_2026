NJOBS=2

parcels=`python ./utils/lists/list_parcel.py`
gs=`python ./utils/lists/list_gs.py`
fit=`python ./utils/lists/list_fit.py`
clusters=$(python ./utils/lists/list_clusters.py)
metrics=$(python ./utils/lists/list_metrics.py)

n_metrics=`echo $metrics | wc -w`
n_clusters=`echo $clusters | wc -w`
n_parcels=`echo $parcels | wc -w`
n_gs=`echo $gs | wc -w`
n_fit=`echo $fit | wc -w`

echo "This will queue kmeans for ${n_clusters} clusters across ${n_metrics} metrics with ${n_parcels} parcels, ${n_gs} gs options, ${n_fit} fit options."
echo "Are you sure? Press y or Y to continue."

read -n 1 -r
echo

echo "Starting work at $(date --iso-8601=minutes)"


for metric in $metrics; do
    for cluster in $clusters; do
        parallel -j $NJOBS --joblog kmeans_job.log --resume --resume-failed --tag --delay 0 python run_kmeans.py --parcel={1} --gs={2} --fit={3} --metric=$metric  --cluster=$cluster ::: $parcels ::: $gs ::: $fit
        rm -f kmeans_job.log
    done
done


echo "Finished work at $(date --iso-8601=minutes)"
