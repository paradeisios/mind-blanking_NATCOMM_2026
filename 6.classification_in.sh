NJOBS=16

lags=`python list_lags.py`
clusters=`python list_clusters.py`

n_lags=`echo $lags | wc -w`
n_clusters=`echo $clusters | wc -w`


echo "This will queue ${n_clusters} clusters with ${n_lags} lags each."
echo "Are you sure? Press y or Y to continue."

read -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]
then
    parallel -j $NJOBS --joblog classification_in_job.log --resume --resume-failed --tag --delay 1 python 6.classification_in.py  --cluster={1}  --lag={2} ::: $clusters ::: $lags

fi

