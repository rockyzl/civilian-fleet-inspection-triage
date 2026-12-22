# Civilian Fleet Inspection Triage

**Which engines should a maintenance planner inspect first?** A team has 56 technician-hours and limited parts. Start with one engine, explore its risk across seven deadlines, then see how a new reading changes the schedule.

[**Open the live demo**](https://rockyzl.github.io/civilian-fleet-inspection-triage/) · [Follow engine 056](https://rockyzl.github.io/civilian-fleet-inspection-triage/#how-it-works) · [Risk heatmap](https://rockyzl.github.io/civilian-fleet-inspection-triage/#risk) · [Rolling schedule](https://rockyzl.github.io/civilian-fleet-inspection-triage/#planning) · [Validation](https://rockyzl.github.io/civilian-fleet-inspection-triage/#matrices)

[![Engine 056 cumulative risk at seven deadlines. Its estimated risk within 10 cycles was 39.4% and within 30 cycles was 98.4%.](lab/engine-056.svg)](https://rockyzl.github.io/civilian-fleet-inspection-triage/#risk)

**Try it.** Open WO-056. The original gradient-boosting classifier gives a 99.97% chance of failure within 30 operating cycles. The distributional forest estimates 98.4% at the same deadline and 39.4% within 10 cycles. The simulated engine had 15 cycles remaining. Click any work order to see its full risk curve.

| Decision | Population | Measured result |
|---|---|---|
| Select inspections once | 100 final test snapshots, 25 urgent engines | Integer programming selected 14 urgent cases, versus 13 by risk ranking and 8 by age. |
| Estimate remaining life | Same 100 test snapshots | Mean absolute error was 18.66 cycles for the distributional forest, 19.00 for a 1D CNN and 31.10 for age alone. |
| Update assignments every 10 cycles | Separate replay of complete histories, 93 engines active, 22 due by cycle 180 | Updating for coverage reached 12 urgent cases before failure versus 9 for a fixed plan. Optimizing for cost reached 7 and lowered the modeled total by $380,200 versus rolling coverage. |

The two planning exercises have different populations and different definitions of success. The [NASA C-MAPSS FD001 data](https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data) are simulated. Work orders, parts, hours, prices and intervention effects are hypothetical. The results establish no real savings or operational safety claim.

## Review or reproduce the integrated demo

Download [index.html](https://rockyzl.github.io/civilian-fleet-inspection-triage/) and open it in a browser to use the interactive report offline. From this repository, Python 3.12 can regenerate it with `python render_demo.py` using only the standard library and the checked-in results.

[Measured results](REPORT.md) · [Reproduce the scores and all 70 schedules](lab/README.md) · [Raw schedule totals](lab/results/costs.csv) · [Local service checks](results/integration.json)

## Replay the benchmark and demo

Use Python 3.12, uv and curl on Linux.

```bash
uv venv --python 3.12
uv pip install --python .venv/bin/python -r requirements.txt
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 .venv/bin/python benchmark.py
.venv/bin/python render_demo.py
```

The benchmark downloads a pinned public mirror of NASA C-MAPSS and verifies the three exact FD001 files before use. NASA publishes the dataset description and citation. The direct archive endpoints did not return a usable ZIP here, so the demo used the mirror. No customer, company or operational asset records are included. Component IDs, supplier IDs, labor hours and stock caps are synthetic. All features use observations available at the snapshot.

## Replay the service integration

The demo itself works offline. The full integration needs portable Linux x64 runtimes in `.local/`. S3 uses Moto; Lambda runs via the AWS Runtime Interface Emulator and the Python Runtime Interface Client. PostgreSQL is started by pgserver; Neo4j and OpenSearch run actual local processes. The lab binds to loopback and uses synthetic credentials for S3.

| Runtime | Source | Local path |
| --- | --- | --- |
| AWS Lambda RIE v1.38 | [Release](https://github.com/aws/aws-lambda-runtime-interface-emulator/releases/tag/v1.38) | `.local/aws-lambda-rie` executable |
| Neo4j 5.26.21 Community | [Distribution](https://dist.neo4j.org/neo4j-community-5.26.21-unix.tar.gz) | `.local/neo4j-community-5.26.21/` |
| OpenSearch 2.19.4 minimal Linux x64 | [Artifact and signatures](https://opensearch.org/artifacts/by-version/) | `.local/opensearch-2.19.4/` |
| Java 21 JRE when OpenSearch has no bundled Java | [Temurin releases](https://adoptium.net/temurin/releases/?version=21) | `.local/jdk-21.0.13.1+2-jre/` or a compatible JRE via `FLEET_JAVA_HOME` |

```bash
./run_integrations.sh
.venv/bin/python render_demo.py
```

The integration starts services, runs the same S3 event twice, compares the output with the benchmark planner, ingests the cases into the three engines twice, verifies the rows, relationships and search queries, writes `results/integration.json`, and stops the services.

## Make it hands-on

Open the demo and compare Constrained risk, Risk rank and Oldest first. Choose a work order and follow the part and supplier trail. In `planning.py`, change one part cap and rerun the benchmark with `--out .local/practice`. Check how many urgent cases the three policies capture under the same revised limits. The original published result stays available in `results/`.

Read [the measured report](REPORT.md) for baseline performance, the allocation comparison and its limits.

## Replay the RF and XGBoost comparison

Install the optional CPU version of XGBoost, then run the comparison against the fixed FD001 split.

```bash
uv pip install --python .venv/bin/python xgboost-cpu==3.1.3
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2 .venv/bin/python compare_models.py
```

[Comparison data and queue choices](results/model-comparison/comparison.json) · [Engine-level predictions](results/model-comparison/predictions.csv)
