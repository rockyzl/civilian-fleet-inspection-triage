# Civilian Fleet Inspection Triage · measured results

## What was reproduced

The prototype combines an equipment-health snapshot with a simulated enterprise work queue. A planner ranks inspection candidates, checks a finite labor budget and part availability, and can trace work orders to part and supplier records. The cases are NASA simulation outputs; priority, part codes, supplier links and planning budgets are demonstration data.

NASA C-MAPSS FD001 contains 100 training engines and 100 separate test engines. The model used 4,163 observed training snapshots. The same official test engines were scored once at their final observed cycle with the published RUL labels. Batches are repeatable from the hashed input files. A second run reproduced all three benchmark JSON files byte for byte. No test labels enter model inference or the planning case batch.

## Original 30-cycle prediction

| Model | Mean absolute error in cycles | RMSE in cycles | Urgent average precision | Brier score |
| --- | ---: | ---: | ---: | ---: |
| Cycle age only | 31.10 | 38.39 | 0.591 | 0.147 |
| Causal trailing sensor features and age | 20.92 | 28.26 | 0.925 | 0.083 |

Urgent means 30 or fewer simulation cycles remaining. Twenty-five of the 100 held-out engines met the threshold. RUL targets were used uncapped. Gradient-boosted regression and classification use the same selected training rows for both feature sets. The three unsupervised profiles had 45, 26 and 29 cases. The silhouette score was 0.353 and median adjusted Rand agreement under train-engine bootstrap resampling was 0.724. The plots and scores describe one simulated operating condition and one fault mode.

## Does better prediction improve the queue?

All policies face the same cap on visits, total inspection hours and each part type. The optimization maximizes modeled urgency across selected cases. Actual urgent cases captured are measured with the withheld outcomes only after the queue is chosen.

| Simulated hour budget | Oldest first | Risk-ranked greedy | Constrained risk optimization |
| ---: | ---: | ---: | ---: |
| 40 | 6 / 25 | 10 / 25 | 11 / 25 |
| 56 | 8 / 25 | 13 / 25 | 14 / 25 |
| 72 | 11 / 25 | 17 / 25 | 17 / 25 |

At 56 hours the optimizer scheduled 15 inspections and captured 14 urgent cases. A retrospective perfect-information bound under those same constraints was 16. Risk ranking alone found 13 at that budget and tied the optimizer at 72 hours. The incremental gain from optimization is small in this simulation. These results depend on the synthetic resource mix. They establish no avoided failures, downtime savings or real maintenance outcomes.

## Which model should a planner use?

Each row uses the same 100 test engines. Two models per row predict remaining cycles and the probability of 30 or fewer cycles left. Only the second prediction enters the binary integer program. It selects a subset of orders that maximizes the sum of estimated urgency probabilities within the available hours, slots and part stocks.

| Model family | Remaining-life MAE in cycles ↓ | Urgency average precision ↑ | Brier score ↓ | Urgent cases selected in 56 hours ↑ |
| --- | ---: | ---: | ---: | ---: |
| Histogram gradient boosting | 20.92 | 0.9247 | 0.0832 | 14 / 25 |
| Random Forest | 18.94 | 0.9152 | 0.0624 | 14 / 25 |
| XGBoost | 20.33 | 0.9284 | 0.0770 | 13 / 25 |

Random Forest produced the smallest remaining-life error. XGBoost ranked urgent engines highest on average, yet its list included one fewer urgent case than the original model’s list. Two orders changed in each direction. Under XGBoost, WO-077 and WO-100 had a higher combined estimated risk than WO-040 and WO-056. Both pairs required nine hours. The withheld outcomes were 34 and 20 cycles for the incoming pair, versus 28 and 15 for the outgoing pair. That left only one urgent case in the incoming pair.

The models were compared on a single split. The results support a decision about this simulation only. See the [engine predictions](results/model-comparison/predictions.csv) and [model comparisons](results/model-comparison/comparison.json) for the full results.

## How long can each engine wait?

A separate distributional forecast extends the original 30-cycle estimate to seven deadlines. On the same 100 official test snapshots after refitting on 100 complete runs, the measured errors were as follows. Lower values are better.

| Model | Mean absolute error in cycles | 30-cycle Brier | Six-deadline Brier |
| --- | ---: | ---: | ---: |
| Distributional random forest | 18.66 | 0.05931 | 0.03134 |
| 1D CNN, width 5 | 19.00 | 0.06188 | 0.03472 |
| CNN, time shuffled | 18.79 | 0.06339 | 0.03669 |

The 20-engine validation set favored width 5 at 0.04559 over width 3 at 0.05116. Time order helped the CNN on average probability error. Its point error was slightly larger on these official snapshots. The mean Brier score averages 5, 10, 15, 20, 25 and 30 cycles. No official test engine failed within 2 or 5 cycles of its last reading. These test results cannot establish early-warning performance at those deadlines. The official outcomes had already been used in earlier experiments. [Full score tables](lab/results/scores.json)

## Can a new reading change the plan?

Official histories stop at their test snapshots. For this separate replay we used two groups of 50 complete historical simulations. Models predicted each group using only the other group for fitting. At age 150, 93 engines remained active and 22 would have failed within the next 30 cycles. Both fleets together had 56 hours available. The table uses the distributional forest for every policy.

| Policy | Jobs | Hours | Reached in time | Missed | Simulated cost |
| --- | ---: | ---: | ---: | ---: | ---: |
| No service | 0 | 0 | 0/22 | 22 | $1,240,000 |
| Fixed coverage | 13 | 43 | 9/22 | 13 | $974,600 |
| Rolling coverage | 15 | 54 | 12/22 | 10 | $880,800 |
| Fixed cost | 15 | 47 | 6/22 | 16 | $559,400 |
| Rolling cost | 15 | 53 | 7/22 | 15 | $500,600 |

At cycle 150 the rolling coverage plan scheduled B-023 for cycle 170. New data at 160 changed the risk by that same deadline from 62.6% to 74.7%. The plan moved the job up to 160. The simulated failure would have occurred at 168.

The rolling cost policy reached five fewer urgent engines than rolling coverage. Its modeled cost was lower under 19 of 20 additional loss assignments on these same machines. The median reduction was $232,600 and one case cost $37,600 more. Using the CNN for coverage instead, fixed and rolling plans both reached 10 of 22. Replanning allows free reassignment and uses new observations, so this experiment does not isolate their effects.

The model assumes an immediate effective intervention, a service fee of $2,000 plus $200 per technician-hour and a loss of $20,000, $60,000 or $180,000 per missed failure. [Reproduction instructions and assumptions](lab/README.md) · [All 70 scenarios](lab/results/costs.csv)

## Service validation

See [the integration check record](results/integration.json) for the two-invocation replay, the single output object, replayed PostgreSQL rows, traced Neo4j paths, and OpenSearch exact and filtered retrieval checks. The data engines ran locally. The AWS function used the Runtime Interface Emulator and Moto for S3. The project includes no managed AWS deployment or live SAP HANA or Elasticsearch test.

Method and replay instructions are in the [README](README.md). See the [NASA dataset description](https://catalog.data.gov/dataset/cmapss-jet-engine-simulated-data) for the original FD001 design and [raw metrics](results/metrics.json) for exact results.
