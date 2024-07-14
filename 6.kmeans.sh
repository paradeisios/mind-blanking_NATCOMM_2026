NJOBS=10

clusters=`python list_clusters.py`
parcels=`python list_parcel.py`
fits=`python list_fit.py`
gs=`python list_gs.py`

n_clusters=`echo $clusters | wc -w`
n_parcels=`echo $parcels | wc -w`
n_fit=`echo $fits | wc -w`
n_gs=`echo $gs | wc -w`

echo "This will queue ${n_clusters} clusters across ${n_parcels} parcels, ${n_fit} fits and ${n_gs} gs."
echo "Are you sure? Press y or Y to continue."

read -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]
then
    parallel -j $NJOBS --joblog kmeans_job.log --resume --resume-failed --tag --delay 1 python 6.kmeans.py  --cluster={1}  --parcel={2} --fit={3} --gs={4} ::: $clusters ::: $parcels ::: $fits ::: $gs

fi
