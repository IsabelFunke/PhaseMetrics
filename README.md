# Evaluation Metrics for Surgical Phase Recognition

This repository provides scripts and functions to compute the most common evaluation metrics for the task of 
surgical phase recognition on the [Cholec80](http://camma.u-strasbg.fr/datasets) benchmark.
Further supported temporal segmentation benchmarks are [AutoLaparo](https://autolaparo.github.io/) and 
[SAR-RARP50](https://rdr.ucl.ac.uk/projects/SAR-RARP50_Segmentation_of_surgical_instrumentation_and_Action_Recognition_on_Robot-Assisted_Radical_Prostatectomy_Challenge/191091).

These metrics include:

- Accuracy
- Precision, Recall, Jaccard, and F1
- Edit score and F1@k to measure the quality of computed segments, as implemented 
[here](https://github.com/colincsl/TemporalConvolutionalNetworks).
- For Cholec80: A Python implementation of the **relaxed** evaluation metrics, which were used in many recent 
publications, such as [TMRNet](https://github.com/YuemingJin/TMRNet/tree/main/code/eval/result/matlab-eval).

## MultiBypass140

This branch contains adjustments to evaluate on the MultiBypass140 benchmark, considering either steps or phases.
Before running the evaluation script, you may need to create the .csv annotation files at `MultiBypass140/labels/csv`
by running `create_helper_files.py`. Please adjust the `ROOT_DIR` constant in `create_helper_files.py` if necessary.

## Reference paper

A detailed definition of all implemented evaluation metrics along with an overview of previously published 
evaluation results on the Cholec80 dataset is provided in our [technical report](https://arxiv.org/abs/2305.13961).

## Implementation details

- Input and output files are simple, human-readable .yaml files.
- For each metric, the script will calculate mean, standard deviation over videos, standard deviation over phases, 
if applicable, and standard deviation over experimental runs, if the predictions of several experimental runs are provided.
- Implementation is based on numpy and [sklearn.metrics](https://scikit-learn.org/stable/index.html).
- Custom implementation of handling undefined values when calculating phase-wise video-wise metrics
(Precision, Recall, Jaccard, or F1)
	- Strategy A: Set undefined values to NaN and exclude them from following calculations 
(by using, e.g., np.nanmean and np.nanstd)
	- Strategy B: Similar to A. Additionally, if a phase is missing in the video annotation, set the Precision, Jaccard, 
and F1 scores for this video and the missing phase to NaN even if they may *not* be undefined.
- Despite some shortcomings of the original scripts for calculating the **relaxed** evaluation metrics 
(see our [technical report](https://arxiv.org/abs/2305.13961) for a detailed discussion), our code matches the original implementation 1:1.

## Format of the evaluation report

Based on the provided phase predictions, the script `eval.py` generates an evaluation report, `eval.yaml`. 
This .yaml file basically presents a Python dictionary that stores all evaluation metrics in a structured way. 
All values range between 0 and 1 because we do not multiply by 100 %.

In general, the report contains one entry for each evaluation metric, which comprises the overall mean at key `'mean'`, 
standard deviation over videos at key `'std_V'`, standard deviation over phases, if applicable, at key `'std_P'`, 
and standard deviation over experimental runs, if predictions for multiple runs are provided, at key `'std_R'`.
Furthermore, the phase-wise video-wise metrics are reported for both strategies for handling missing phases 
(`'A'` or `'B'`) and also for each phase `p` individually, where `0 <= p < C`. For these metrics, we additionally 
report the mean over phase-wise means at key  `'mean_P'`.

To conform with the original MATLAB script, we report the mean and standard deviation over videos for relaxed accuracy 
and the mean over phase-wise means and the standard deviation over phases for relaxed jaccard, relaxed precision, and relaxed recall.

The following table summarizes how the evaluation metrics, defined in our [technical report](https://arxiv.org/abs/2305.13961), 
correspond to the values in the generated evaluation report:

<img src="resources/phase_metrics.png" alt="You should see a list of the reported evaluation metrics here." width="75%" height="75%">

## Citation

If the provided code is useful for your research, please consider citing:

```
@article{funke2023metrics,
  title={Metrics Matter in Surgical Phase Recognition},
  author={Funke, Isabel and Rivoir, Dominik and Speidel, Stefanie},
  journal={arXiv preprint},
  doi={10.48550/arXiv.2305.13961},
  url={https://arxiv.org/abs/2305.13961},
  year={2023}
}
```

## Usage

### Installation

```
pip install git+https://gitlab.com/nct_tso_public/phasemetrics.git@package
```

### Computing evaluation metrics

After installation, you can call the `phasemetrics_eval` command to generate the [evaluation report](#format-of-the-evaluation-report).
The following commandline parameters are specified:

```
  --experiment EXPERIMENT
                        The experiment to evaluate.
  --eval_data {Cholec80,AutoLaparo,SAR-RARP50}
                        The dataset used for evaluation.
  --datasplit DATASPLIT
                        The data split to use. 
                        For Cholec80, known data splits are 32-8-40, 40-40, 40-20-20, and 40-8-32. 
                        For AutoLaparo, known data splits are 10-4-7 and 14-7. 
                        For SAR-RARP50, known data splits are 35-5-10.
  --results_root RESULTS_ROOT
                        Where to look for the predictions, stored at <results_root/experiment/datasplit>.
  --data_root DATA_ROOT
                        Where to look for the folder with phase annotations. 
                        For Cholec80, the folder at 'data_root' is supposed to contain Cholec80's 'phase_annotations' folder. 
                        For AutoLaparo, it is supposed to contain AutoLaparo's 'labels' folder. 
                        For SAR-RARP50, it is supposed to contain SAR-RARP50's 'video_*' folders.
  --out_dir OUT_DIR     Where to store the evaluation report. Optional.
  --run RUN             The experimental run to evaluate. Optional.
  --fps FPS             Temporal resolution of the predictions. Should be set to 10 on SAR-RARP50.
```

The `phasemetrics_eval` utility expects to find the predictions obtained from several experimental runs 
(i.e. repetitions of the same experiment) for a method / experiment in .yaml files named `predictions.yaml`, 
which are stored in the following folder structure:

```
<results_root>
    <experiment>
        <datasplit>
            <run_0>
                predictions.yaml
            <run_1>
                predictions.yaml
            ...
            <run_m>
                predictions.yaml
```
The names for the experiment and the run / repetition folders can be chosen arbitrarily. 
Note that at least one run subdirectory needs to be found, even if only one single experimental run was performed.

Each file `predictions.yaml` is a dictionary that stores, for each video in the test set, the sequence of predicted 
phase labels (integers between 0 and C-1, where C is the number of phases) as a list. 
The key for the video number x is `"{:02d}".format(x)`, where `1 <= x <= N` and N is the overall number of videos in the dataset. 
In addition, information about the prediction frequency (usually 1 frame per second) needs to be stored at key `"fps"`. 
Using pyyaml, such a .yaml file can be easily generated in Python:

```
import yaml

predictions = {
	"41": [0, 0, 0, 1, 1, 1, ...],
	"42": [1, 1, 1, 1, 1, 1, ...],
	"43": [0, 1, 0, 1, 0, 1, ...],
	...
}
predictions["fps"] = 1
yaml.safe_dump(predictions, stream=open("predictions.yaml", 'w'), default_flow_style=True)
```

By default, the generated evaluation report is stored at `<results_root>/<experiment>/<datasplit>/eval.yaml`.
