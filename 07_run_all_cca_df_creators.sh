NJOBS=50

parcels=`python ./utils/lists/list_parcel.py`
gs=`python ./utils/lists/list_gs.py`
fit=`python ./utils/lists/list_fit.py`
clusters=`python ./utils/lists/list_clusters.py`
metrics=`python ./utils/lists/list_metrics.py`
lags=`python ./utils/lists/list_lags.py`

n_metrics=`echo $metrics | wc -w`
n_clusters=`echo $clusters | wc -w`
n_parcels=`echo $parcels | wc -w`
n_gs=`echo $gs | wc -w`
n_fit=`echo $fit | wc -w`
n_lags=`echo $lags | wc -w`

echo "This will queue kmeans for ${n_clusters} clusters across ${n_metrics} metrics with ${n_parcels} parcels, ${n_gs} gs options, ${n_fit} fit options, ${n_lags} lag options."
echo "Are you sure? Press y or Y to continue."

read -n 1 -r
echo


if [[ $REPLY =~ ^[Yy]$ ]]
then
    
    echo "Starting work at $(date --iso-8601=minutes)"
    parallel -j $NJOBS --joblog ./jobs/cca_df.log  --resume --resume-failed --tag --delay 0 python run_cca_df_creator.py --parcel={1} --gs={2} --fit={3} --metric={4}  --cluster={5} --lag={6} ::: $parcels ::: $gs ::: $fit ::: $metrics ::: $clusters ::: $lags
    echo "Finished work at $(date --iso-8601=minutes)"

fi