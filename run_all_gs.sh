NJOBS=15

subjects=`python ./utils/lists/list_subject.py`
parcels=`python ./utils/lists/list_parcel.py`
gs=`python ./utils/lists/list_gs.py`
fit=`python ./utils/lists/list_fit.py`
state=`python ./utils/lists/list_items.py`

n_subjects=`echo $subjects | wc -w`
n_parcels=`echo $parcels | wc -w`
n_gs=`echo $gs | wc -w`
n_fit=`echo $fit | wc -w`
n_state=`echo $state | wc -w`

echo "This will queue ${n_subjects} subjects with ${n_parcels} parcels, ${n_gs} gs options, ${n_fit} fit options and ${n_state} states."
echo "Are you sure? Press y or Y to continue."

read -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]
then
    echo "Starting work at $(date --iso-8601=minutes)"
    parallel -j $NJOBS --joblog ./jobs/job_gs.log --resume --resume-failed --tag --delay 0 python run_gs.py --subject={1}  --parcel={2} --gs={3} --fit={4} --state={5} ::: $subjects ::: $parcels ::: $gs ::: $fit ::: $state
    echo "Finished work at $(date --iso-8601=minutes)"
fi