## Metrics @0.5% FPR

The following table summarizes model performance for detecting insect flight buzzes with the `ins_buzz` neuron in various real-world passive monitoring deployments. Each row represents results from a single recorder in a single crop, with an even subsample of audio analyzed across an entire day.

### Note: distilled model

This lightweight model was distilled from a larger model that was trained on these same deployments used to test it. As such, these scores are optimistic and should only serve as a general guide. We estimate that the true sensitivity is \~12 percentage points less than the scores shown here.

### By deployment

| Deployment | Sensitivity,<br>excluding quiet buzzes | Sensitivity,<br>all buzzes | Precision |
|------------------|-----------------:|-----------------:|-----------------:|
| Mustard | 81.8% | 76.8% | 98.4% |
| Soybean | 68.4% | 64.0% | 95.4% |
| Pumpkin | 68.8% | 47.7% | 80.2% |
| Watermelon | 80.7% | 52.8% | 74.1% |
| Chicory | 96.5% | 61.8% | 84.7% |
| Apple | 50.0% | 34.1% | 65.7% |
| Blueberry | 37.3% | 23.9% | 72.2% |
| Sunflower | 69.3% | 49.0% | 96.6% |
| **Mean** | 69.1% | 51.3% | 83.4% |

#### Considerations

- In our annotations, "quiet" buzzes are only faintly audible and may not clearly register on a spectrogram. They may not be perceptible to those without a trained ear.
- Precision is partially a function of the amount of buzzing at the site, causing deployments with a greater amount of pollinator activity to have an inherently higher precision even when false positive rate is the same.
- Sensitivity is partially a function of background noise and of the type of pollinators present, causing quieter environments with louder insects to have inherently higher sensitivity.

### By loudness

Here, results are summarized across the deployments above.

| Loudness | Sensitivity | Range across deployments |
|----------|------------:|-------------------------:|
| Quiet    |       25.3% |           10.2% to 49.2% |
| Normal   |       81.5% |           57.3% to 96.4% |
| Loud     |       93.3% |          66.7% to 100.0% |