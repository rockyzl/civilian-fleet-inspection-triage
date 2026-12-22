# Civilian Fleet Inspection Triage

**Which engines should a maintenance planner inspect first?** In this simulation, there are 100 engines to review, 56 technician-hours, and a limited stock of spare parts. The tool uses engine sensor readings to estimate urgency and recommends a feasible list of work orders. The recommended plan selects 15 inspections and shows which part, supplier, and labor hours each inspection requires.

Follow engine FD001-056 from sensor readings to a work order. Expand the explanations to see where the training labels come from, how a classifier estimates risk, and why the highest-risk job can be left out. Then compare the lists under the same labor and parts limits.

[Open the interactive demo](https://rockyzl.github.io/civilian-fleet-inspection-triage/) · [Step-by-step walkthrough](https://rockyzl.github.io/civilian-fleet-inspection-triage/#walkthrough-lessons) · [Industry context and limits](https://rockyzl.github.io/civilian-fleet-inspection-triage/#practice-method)

On 100 NASA C-MAPSS FD001 test engines, trailing sensor features reduced remaining-life mean absolute error from 31.10 to 20.92 simulation cycles versus cycle age alone. With a 56-hour planning budget, three policies captured 8, 13 and 14 of 25 urgent cases. The repository includes the case-level data needed to replay those comparisons.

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

Read [the measured report](REPORT.md) for baseline performance, the allocation comparison and its limits. This independent portfolio prototype was implemented by Codex. The demonstration uses simulated equipment and resource records.

## Replay the RF and XGBoost comparison

Install the optional CPU version of XGBoost, then run the comparison against the fixed FD001 split.

```bash
uv pip install --python .venv/bin/python xgboost-cpu==3.1.3
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2 .venv/bin/python compare_models.py
```

[Comparison data and queue choices](results/model-comparison/comparison.json) · [Engine-level predictions](results/model-comparison/predictions.csv)
