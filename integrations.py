"""Verify the executed batch across S3/Lambda and three local data engines."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

from neo4j import GraphDatabase
from opensearchpy import OpenSearch, helpers
import pgserver
import psycopg
from psycopg.types.json import Jsonb
import requests

from benchmark import write_json
from lambda_handler import s3_client
from planning import plan

INDEX = "civilian-fleet-cases-v1"
BUCKET = "civilian-fleet-benchmark"
SUPPLIERS = {"P-A": "SUP-01", "P-B": "SUP-02", "P-C": "SUP-03"}


def invoke(raw, paths):
    storage = s3_client()
    storage.create_bucket(Bucket=BUCKET)
    input_key = "input/fd001.json"
    storage.put_object(Bucket=BUCKET, Key=input_key, Body=raw)
    event = {"Records": [{"s3": {"bucket": {"name": BUCKET}, "object": {"key": input_key}}}]}
    results = []
    for _ in range(2):
        response = requests.post(
            paths.lambda_url + "/2015-03-31/functions/function/invocations", json=event, timeout=25,
        )
        response.raise_for_status()
        results.append(response.json())
    first, second = results
    if first != second:
        raise AssertionError("Lambda retry did not return the same result")
    with storage.get_object(Bucket=BUCKET, Key=first["key"])["Body"] as saved:
        artifact = json.load(saved)
    expected = plan(json.loads(raw)["cases"])
    if artifact["plans"] != expected or first["plans"] != expected:
        raise AssertionError("Lambda runtime and benchmark produced different plans")
    if artifact["input_sha256"] != hashlib.sha256(raw).hexdigest():
        raise AssertionError("Lambda input hash mismatch")
    count = storage.list_objects_v2(Bucket=BUCKET, Prefix="output/")["KeyCount"]
    if count != 1:
        raise AssertionError("Retry created multiple output objects")
    return first, {"invocations": 2, "output_objects": count, "input_sha256": artifact["input_sha256"]}


def postgres(cases, selected, snapshot, paths):
    server = pgserver.get_server(paths.pgdata, cleanup_mode="stop")
    with psycopg.connect(server.get_uri()) as db:
        db.execute("""
          CREATE TABLE IF NOT EXISTS inspections (
            snapshot text NOT NULL,
            engine text NOT NULL,
            work_order text NOT NULL,
            risk double precision NOT NULL CHECK(risk BETWEEN 0 AND 1),
            hours integer NOT NULL CHECK(hours > 0),
            selected boolean NOT NULL,
            payload jsonb NOT NULL,
            PRIMARY KEY (snapshot, engine),
            UNIQUE (snapshot, work_order)
          )
        """)
        rows = [(snapshot, c["engine"], c["work_order"], c["risk"], c["hours"],
                 c["engine"] in selected, Jsonb(c)) for c in cases]
        with db.cursor() as cursor:
            for _ in range(2):
                cursor.executemany("""
                  INSERT INTO inspections VALUES (%s,%s,%s,%s,%s,%s,%s)
                  ON CONFLICT (snapshot,engine) DO UPDATE
                  SET risk=EXCLUDED.risk, hours=EXCLUDED.hours,
                      selected=EXCLUDED.selected, payload=EXCLUDED.payload
                """, rows)
        total, chosen, hours = db.execute("""
          SELECT count(*), count(*) FILTER (WHERE selected), sum(hours) FILTER (WHERE selected)
          FROM inspections WHERE snapshot = %s
        """, [snapshot]).fetchone()
        distinct = db.execute("SELECT count(DISTINCT work_order) FROM inspections WHERE snapshot = %s",
                              [snapshot]).fetchone()[0]
        assert total == distinct == len(cases) and chosen == len(selected)
        version = db.execute("SHOW server_version").fetchone()[0]
    return {"version": version, "unique_cases_after_replay": total, "planned_visits": chosen,
            "planned_hours": hours}


def graph(cases, snapshot, paths):
    rows = [{**c, "supplier": SUPPLIERS[c["part"]]} for c in cases]
    with GraphDatabase.driver(paths.neo4j_url, auth=None) as driver:
        driver.verify_connectivity()
        for kind in ("Inspection", "Part", "Supplier"):
            driver.execute_query(f"CREATE CONSTRAINT IF NOT EXISTS FOR (n:{kind}) REQUIRE n.id IS UNIQUE")
        for _ in range(2):
            driver.execute_query("""
                UNWIND $cases AS row
                MERGE (w:Inspection {id:$snapshot + ':' + row.work_order})
                SET w.work_order=row.work_order, w.snapshot=$snapshot, w.engine=row.engine
                MERGE (p:Part {id:row.part})
                MERGE (s:Supplier {id:row.supplier})
                MERGE (w)-[:REQUIRES]->(p)
                MERGE (p)-[:SOURCED_FROM]->(s)
            """, cases=rows, snapshot=snapshot)
        paths_found, _, _ = driver.execute_query("""
            MATCH (w:Inspection {snapshot:$snapshot})-[:REQUIRES]->(p:Part)-[:SOURCED_FROM]->(s:Supplier)
            RETURN w.work_order AS work_order, w.engine AS engine, p.id AS part, s.id AS supplier
            ORDER BY work_order
        """, snapshot=snapshot)
        assert len(paths_found) == len(cases)
        expected = {(c["work_order"], c["engine"], c["part"], c["supplier"]) for c in rows}
        assert {tuple(row.values()) for row in paths_found} == expected
        version = driver.get_server_info().agent
    return {"version": version, "verified_unique_paths_after_replay": len(paths_found),
            "example": paths_found[0].data()}


def search(cases, snapshot, paths):
    client = OpenSearch(paths.search_url, timeout=12)
    if not client.indices.exists(index=INDEX):
        client.indices.create(index=INDEX, body={
            "settings": {"number_of_shards": 1, "number_of_replicas": 0},
            "mappings": {"properties": {
                "snapshot": {"type": "keyword"}, "work_order": {"type": "keyword"},
                "engine": {"type": "keyword"}, "part": {"type": "keyword"},
                "note": {"type": "text"}, "risk": {"type": "double"},
            }},
        })
    for _ in range(2):
        success, errors = helpers.bulk(client, (
            {"_index": INDEX, "_id": f"{snapshot}:{c['work_order']}", "_source": {**c, "snapshot": snapshot}}
            for c in cases
        ), refresh="wait_for")
        assert success == len(cases) and not errors
    snapshot_filter = {"term": {"snapshot": snapshot}}
    count = client.count(index=INDEX, body={"query": snapshot_filter})["count"]
    assert count == len(cases)
    checks = []
    for case in (cases[0], cases[32], cases[77]):
        found = client.search(index=INDEX, body={
            "query": {"bool": {"filter": [snapshot_filter, {"term": {"work_order": case["work_order"]}}]}}
        })["hits"]["hits"]
        assert len(found) == 1 and found[0]["_source"]["engine"] == case["engine"]
        checks.append({"exact_lookup": case["work_order"], "matched": found[0]["_source"]["engine"]})
    for part in PART_CAPS_ORDER:
        found = client.search(index=INDEX, body={
            "size": len(cases),
            "query": {"bool": {"must": {"match": {"note": "inspection queue"}},
                               "filter": [snapshot_filter, {"term": {"part": part}}]}},
            "sort": [{"risk": "desc"}, {"work_order": "asc"}],
        })["hits"]["hits"]
        expected = sorted((c for c in cases if c["part"] == part),
                          key=lambda c: (-c["risk"], c["work_order"]))
        assert [r["_source"]["work_order"] for r in found] == [c["work_order"] for c in expected]
        checks.append({"text_and_part_filter": part, "hits": len(found), "highest_risk_work_order": expected[0]["work_order"]})
    return {"version": client.info()["version"]["number"], "unique_documents_after_replay": count,
            "checks": checks}


PART_CAPS_ORDER = tuple(SUPPLIERS)


def main(args):
    if not os.environ.get("FLEET_S3_ENDPOINT", "").startswith("http://127.0.0.1:"):
        raise ValueError("This verification expects the loopback S3 emulator")
    raw = args.cases.read_bytes()
    cases = json.loads(raw)["cases"]
    start = time.monotonic()
    batch, transport = invoke(raw, args)
    digest = batch["input_sha256"]
    selected = set(batch["plans"]["constrained_risk"]["engines"])
    out = {
        "lambda_rie_and_moto_s3": transport,
        "postgresql": postgres(cases, selected, digest, args),
        "neo4j": graph(cases, digest, args),
        "opensearch": search(cases, digest, args),
        "integration_wall_seconds": round(time.monotonic() - start, 2),
    }
    write_json(args.out, out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cases", type=Path, default=Path("results/cases.json"))
    p.add_argument("--out", type=Path, default=Path("results/integration.json"))
    p.add_argument("--pgdata", type=Path, default=Path(".local/pgdata").resolve())
    p.add_argument("--lambda-url", default="http://127.0.0.1:19090")
    p.add_argument("--neo4j-url", default="bolt://127.0.0.1:17687")
    p.add_argument("--search-url", default="http://127.0.0.1:19200")
    main(p.parse_args())
