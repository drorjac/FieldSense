# cml_rain_mapping: 2-D rain maps from link attenuation with machine learning

Student project (B.Sc., 2026-27): build a two-dimensional rain map from the attenuation of
commercial microwave links (CMLs) with a learned model, trained against weather radar, and compare
it with the classical maps (IDW, GMZ) on storm events the model never saw, against radar and gauges.

This folder is the students' entry point. The two notebooks below go from zero (what a link measures)
to the current state of the project's starting code in [`learned_2d`](../learned_2d/). They are
about the data and worked examples; the model itself is the project's work.

## Intro notebooks

Two notebooks, run in order. Each takes under a minute on a laptop once the data are downloaded
(the first run of 01 downloads about 60 MB; the first run of 02 builds the project dataset in about 2 minutes).

| notebook | parts |
|---|---|
| [01 data and maps](notebooks/01_data_and_maps.ipynb) | 1. the project in one page: physics, words, block diagram, repository map, environment check, reading list; 2. the datasets (OpenMRG, OpenRainER, OpenMesh, Amsterdam PWS, the Dutch network) and simulated storms; 3. one link from RSL/TSL to rain: quality control, wet/dry (two methods), baseline, wet antenna (three models), checked against radar and a gauge; 4. from one link to the network: all links' time series, a links-by-hours image, links on the map hour by hour, error by link length, network mean vs a single link; 5. what a rain map is: grids, rates and amounts, a link on the grid, simulated truth vs links vs radar |
| [02 maps, scores and learning](notebooks/02_maps_scores_and_learning.ipynb) | 1. the project dataset (27 storms, split by event), single-link, IDW and GMZ maps, and the work plan's scores (precision, recall, CSI, RMSE, gauge event totals); 2. a tiny U-Net trained for 10 epochs and scored the same way; GNN, KED and diffusion priors as options |

## Work plan stages and where to read

| stage | read / run |
|---|---|
| 1. background | notebook 01; [`tutorials/02`](../../../tutorials/02_cml_signal_to_rain.ipynb) (links), [`04`](../../../tutorials/04_weather_radar.ipynb) (radar), [`05`](../../../tutorials/05_2d_rain_maps.ipynb) (classical maps) |
| 2. environment and data | notebook 01, parts 1-2; [`docs/getting_started.md`](../../../docs/getting_started.md), [`docs/data.md`](../../../docs/data.md), [`examples/`](../../../examples/) |
| 3. data processing | notebook 01, parts 3-4; notebook 02, part 1; [`learned_2d/01_dataset`](../learned_2d/notebooks/01_dataset.ipynb) |
| 4. classical methods | notebook 02, part 1; [`learned_2d/02_baselines`](../learned_2d/notebooks/02_baselines.ipynb) (adds kriging); [`tutorials/11`](../../../tutorials/11_dry_maps_and_link_weights.ipynb) (dry areas) |
| 5-7. models | notebook 02, part 2; [`learned_2d/03_minimal_unet`](../learned_2d/notebooks/03_minimal_unet.ipynb); [`tutorials/08`](../../../tutorials/08_learned_nowcasting.ipynb) (a U-Net trained properly) |
| 8. evaluation | notebook 02's scores; [`learned_2d/04_simulated_truth`](../learned_2d/notebooks/04_simulated_truth.ipynb) (is scoring against radar fair?); [`tutorials/10`](../../../tutorials/10_simulated_rain_testbed.ipynb) |

## Setup

From the repository root:

```bash
pip install -e ".[opensense,notebooks]"
pip install torch                     # notebook 02, part 2
jupyter lab projects/maps/cml_rain_mapping/notebooks/
```

Data never goes into git: downloads go to `~/data/cml/`, everything the code produces to `data/outputs/`.

## Ground rules

- A piece of code that more than one notebook needs goes into `core/` with a test, not into a notebook.
- Keep test events out of every choice (model, hyperparameters, thresholds) until the final evaluation.
- Radar is the training target, not the truth; gauges are never an input.
