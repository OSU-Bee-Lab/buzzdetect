## Known shortcomings

We have observed that this model tends to produce false positives under the following circumstances:

1.  A combination of steady tonal noise (e.g., the hum of distant traffic, the drone of a jet plane, a train horn) **and** transient, high-pitched broadband noise (e.g., wind rustling leaves, footsteps crunching gravel). We do **not** observe a high rate of false positives from these sounds in isolation.
2.  Human speech when it is distant, brief, higher in pitch, and changing in tone. For example, a female voice far off from the recorder. We do not observe false positives from clear speech (the `human` neuron detects these events very well).
3.  Extremely loud tonal events, such as a propeller plane passing very close overhead.

In our observations, this model scores clear buzzes much higher than background noise. Ambient noise tends to produce activations a little below -2. Clear buzzes score around +1.5. While a threshold of 0 serves as a good starting place, we recommend fine-tuning your results using [SeeNote](https://github.com/lukehearon/seenote).

`ambient_scraping` and `mech_quadcopter` did not have enough data to center the activations at 0, so the threshold at which to call these events is uncertain.

## Metrics @0.5% FPR

The following table summarizes model performance for detecting insect flight buzzes with the `ins_buzz` neuron in various real-world passive monitoring deployments. Each row represents results from a single recorder in a single crop, with an even subsample of audio analyzed across an entire day\*.

\*Audio from watermelon and chicory only covered from 6 am to 10 pm

### By deployment

| Deployment | Sensitivity,<br>excluding quiet buzzes | Sensitivity,<br>all buzzes | Precision |
|------------------|-----------------:|-----------------:|-----------------:|
| Mustard | 58.6% | 54.6% | 97.7% |
| Soybean | 51.7% | 49.3% | 94.0% |
| Pumpkin | 62.2% | 42.6% | 77.6% |
| Watermelon | 73.5% | 48.1% | 78.5% |
| Chicory | 82.9% | 42.4% | 85.2% |
| **Mean** | 65.8% | 47.4% | 86.6% |

#### Considerations

- In our annotations, "quiet" buzzes are only faintly audible and may not clearly register on a spectrogram. They may not be perceptible to those without a trained ear.
- Precision is partially a function of the amount of buzzing at the site, causing deployments with a greater amount of pollinator activity to have an inherently higher precision even when false positive rate is the same.
- Sensitivity is partially a function of background noise and of the type of pollinators present, causing quieter environments with louder insects to have inherently higher sensitivity.

### By loudness

Here, results are summarized across the deployments above.

| Loudness | Sensitivity | Range across deployments |
|----------|------------:|-------------------------:|
| Quiet    |       22.8% |           10.6% to 33.4% |
| Normal   |       79.9% |           75.6% to 82.5% |
| Loud     |       87.6% |           71.1% to 98.2% |