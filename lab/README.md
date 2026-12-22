# From a single risk score to a service schedule

[Explore the heatmap](https://rockyzl.github.io/civilian-fleet-inspection-triage/#risk) · [Compare policies](https://rockyzl.github.io/civilian-fleet-inspection-triage/#planning) · [Validation](https://rockyzl.github.io/civilian-fleet-inspection-triage/#matrices)

## Reproduce the measurements

On Linux with Python 3.12, run these commands from the repository root. The archive of forecasts includes numeric arrays, split decisions and scored cases. No cloud credentials, trained weights or raw NASA download are needed to check the saved run.

```sh
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r lab/requirements.txt
.venv/bin/python lab/check.py
.venv/bin/python lab/rescore.py
.venv/bin/python lab/replay_saved.py
.venv/bin/python render_demo.py
```

- [check.py](check.py) verifies inventories and recalculates errors and job constraints from the exported tables.
- [rescore.py](rescore.py) reconstructs the five scored tables from the archived arrays and the previously exported outcomes. This checks calculation consistency on known data.
- [replay_saved.py](replay_saved.py) solves the optimization again and checks the 70 scenario totals and the primary schedule against [plans.json](results/plans.json). Solver versions can break ties differently.
- [render_demo.py](../render_demo.py) combines the measured tables, the original walk-through and the new controls into one portable HTML file. It checks that each official test case matches by engine, cycle and outcome.

## How to read the data

The [NASA FD001 simulation](https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data) has one operating condition and one fault type. Cycle counts measure engine use. Each trajectory has its own clock. The original experiment and this follow-up used the same public benchmark. Treat the analysis as exploratory.

| Population | How a prediction was made | What to compare |
|---|---|---|
| [Training](results/training.csv) | 80 complete runs, 854 scoring checkpoints | In-sample error |
| [Validation](results/validation.csv) | 20 separate engines, 252 scoring checkpoints | Choice of first CNN filter width |
| [Test after fitting on 80](results/test80.csv) | One final observation per official test engine | Compare the same fitted models on different engines |
| [Test after refitting on 100](results/official.csv) | Same 100 official test engines, one observation each | Forecast errors and the T-series heatmap |
| [Grouped replay](results/oof.csv) | 1,106 checkpoints on complete histories, each group of 50 predicted by models fit only to the other group | Rolling decisions and the A/B heatmap |

At training time each example contains age and 12 observed cycles of 15 sensors. The target is the final cycle minus current age. From cycle 15 we sample every five cycles until just before failure. The 80-engine fit uses 3,031 overlapping examples. The 100-engine refit uses 3,863. Evaluation on complete histories uses every tenth cycle from age 100 onward while running. Each engine has equal weight in the reported prediction errors. The original point and classification models retain their earlier sampling rule, including terminal observations.

We predict a distribution over 81 intervals from 1 through 400 cycles. The first two intervals cover 1–2 and 3–5, with five-cycle intervals thereafter. We sum the mass through a deadline to estimate cumulative risk. Mean life uses bin midpoints. In the [forest and CNN implementation](forecast.py), a 160-tree forest averages normalized leaf histograms. The two-layer 1D CNN reads the ordered signals, pools local responses and adds age. Validation selected width five over three by mean Brier score across the six deadlines from 5 to 30 cycles. Each CNN trained for 16 epochs. For a control we shuffled time inside each window, moved all channels together and retrained. The two-cycle endpoint was descriptive.

## Which job gets a slot?

The [optimizer](planner.py) uses binary decisions for engine and visit. The two fleets independently have 9, 9 and 10 technician-hours and four slots at each visit. Parts have separate fleet limits. There is at most one job per engine. At planning time, F(t) is the probability of failure within t more cycles. For service d cycles from now and a remaining horizon H, the chance of reaching an urgent case in time is F(H) minus F(d). The coverage policy maximizes the sum of these chances. The cost policy multiplies each chance by the assigned failure loss and subtracts the expected preventive fee weighted by survival to the visit.

The primary scenario starts at age 150 with 93 active engines. Fixed policies plan all visits once. Rolling policies update readings at ages 160 and 170 and can reassign unexecuted jobs without cost. Completed service is assumed immediately effective through age 180. Labor, parts, fees and failure penalties are synthetic. Ages 120 and 180 start separate overlapping scenarios. The 20 other cost assignments reuse the same forecasts and machines. See [costs.csv](results/costs.csv).

## Optional model refit

The optional training code uses additional CPU packages. Use an unused output path and supply the pinned ZIP via FD001_ZIP or use the download from the original benchmark in data/cmapss-pinned.zip. Preprocessing reads only the training and test sensor files. Keep the scored tables separate from model selection. A later refit can differ across machines and library versions.

```sh
uv pip install --python .venv/bin/python torch==2.9.1+cpu --index https://download.pytorch.org/whl/cpu
uv pip install --python .venv/bin/python -r lab/requirements-fit.txt
mkdir -p .local
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONHASHSEED=0 .venv/bin/python lab/forecast.py .local/refit
.venv/bin/python lab/trace_example.py .local/refit .local/trace.json
```

The included [trace](trace.json) shows the strongest first-layer response for engine T-056. The saved evaluation arrays allow an offline replay without loading any model checkpoint.
