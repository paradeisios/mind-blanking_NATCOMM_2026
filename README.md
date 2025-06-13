## Codes to replicate "fMRI hyperconnectivity during MB and low vigilance is characterized by the presence of SW-like activity"

Wakefulness is typically assumed to be contentful; yet, moments in which individuals cannot report their thoughts challenge this notion. Mind blanking (MB) is a mental state during wakefulness in which no reportable content is available. How it is possible to be awake yet have nothing in mind remains a critical issue in the study of spontaneous thought. Previous research has linked MB episodes to EEG slow-wave-like activity and fMRI hyperconnectivity—both cortical events typically associated with reduced arousal. In the present study, we aim to provide categorization of ongoing fluctuations in mental content and self-reported vigilance using concomitant EEG-fMRI recordings and experience sampling during task engagement. First, we show that MB report frequency increases as participants report increased levels of sleepiness, linking mental states to experienced vigilance. Then, we observed that fMRI scans around MB reports are characterized by increased global signal amplitude, linking MB to low cortical arousal. When we examined how the time-varying functional connectome organizes around mental state and vigilance reports, we found that connectivity around MB reports was similar to patterns of anticorrelations, while sleepiness was linked to a high coherence hyperconnected fMRI pattern. A significant interaction linked MB to high coherence only during alertness. Finally, we found that the functional connectomes proximal to the hyperconnected pattern were characterized by the presence of SW-like activity. Collectively, we provide a more nuanced account of the neurophysiological underpinnings of MB, showing that the neuronal correlates of MB can vary across vigilance states. At the same time, we elaborate on the mechanistic counterparts of MB by bridging EEG and fMRI, paving the way for a generative model of spontaneous mentation, where distinct cortical events can permit (or hinder) mental reportability.

## Project Description

## Execution Options

The `envs` folder contains all the `conda` environments used to develop the code. Please note that

`fmriprep-env.yml` is used for

1.  `01_run_fmriprep_plus.sh`

`monash-env.yml` is used for

1.  `02_run_denoising.sh`
2.  `03_run_all_gs.sh`
3.  `04_run_all_patterns.sh`
4.  `07_run_all_cca_df_creators.sh`
5.  `stats/run_all_coupling_stats.sh`
6.  `stats/run_all_gs_stats.sh`

`pycluster-env.yml` is used for

1.  `05_run_all_kmeans.sh`
2.  `05_run_all_neurobehavioral_coupling.sh`

`cca-env` is used for

1.  `stats/run_all_cca_stats.sh`

**PLEASE MIND TO CHANGE THE NUMBER OF NJOBS AT THE TOP OF THE `.sh` FILES TO ACCOMODATE YOUR COMPUTER CAPACITY**

Each analysis comes with a python `.py` script that executes the analysis across one set of parameters and one `.sh` file that executes one analysis across all possible permutations.

You can find all analysis parametrization in `utils/lists`.

Example of `.py` execution

```
mamba activate monash-env
python run_patterns.py --subject sub-205 --parcel 100 --gs no --fit no
```

Example of `.sh` execution

```
mamba activate monash-env
bash run_all_patterns.sh
```

## Publication

The associated preprint can be found at:

The published manuscript can be found at:

## Contact

- Corresponding author: [a.demertzi@uliege.be](a.demertzi@uliege.be)
- Development: [paradeisios.boulakis@uliege.be](paradeisios.boulakis@uliege.be)
