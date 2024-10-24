parcels=$(python list_parcel.py)
fits=$(python list_fit.py)
gs_opt=$(python list_gs.py)
lags=$(python list_lags.py)
models=$(python list_models.py)

for parcel in $parcels; do
    for gs in $gs_opt; do
        for fit in $fits; do
            for lag in $lags; do
                for model in $models; do

                echo "Parcel=$parcel, GS=$gs, Fit events=$fit, Lag=$lag, Model=$model" 

                python run_mental_in_sample.py --parcel $parcel --gs $gs --fit $fit --lag $lag --model $model
                python run_mental_out_sample.py --parcel $parcel --gs $gs --fit $fit --lag $lag --model $model
                python run_alert_in_sample.py --parcel $parcel --gs $gs --fit $fit --lag $lag --model $model
                python run_alert_out_sample.py --parcel $parcel --gs $gs --fit $fit --lag $lag --model $model

                done
            done 
        done
    done
done