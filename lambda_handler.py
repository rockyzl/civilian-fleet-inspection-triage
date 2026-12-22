"""S3-triggered, deterministic plan generation for the offline project."""
import hashlib
import json
import os
from urllib.parse import unquote_plus

import boto3
from botocore.config import Config

from planning import plan


def s3_client():
    endpoint = os.environ.get("FLEET_S3_ENDPOINT")
    return boto3.client(
        "s3", endpoint_url=endpoint,
        config=Config(connect_timeout=4, read_timeout=12, retries={"max_attempts": 2}),
    )


def handle(event, _context):
    records = event.get("Records", [])
    if len(records) != 1:
        raise ValueError("Expected a single independent S3 input event")
    record = records[0]["s3"]
    bucket = record["bucket"]["name"]
    input_key = unquote_plus(record["object"]["key"])
    if not input_key.startswith("input/") or not input_key.endswith(".json"):
        raise ValueError("Expected a JSON snapshot under input/")
    client = s3_client()
    obj = client.get_object(Bucket=bucket, Key=input_key)
    with obj["Body"] as stream:
        raw = stream.read()
    content_id = hashlib.sha256(raw).hexdigest()
    snapshot = json.loads(raw)
    if snapshot["schema"] != 1:
        raise ValueError("Unsupported snapshot schema")
    ids = [c["engine"] for c in snapshot["cases"]]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("Expected unique simulated engine IDs")
    result = {"input_sha256": content_id, "case_count": len(ids), "plans": plan(snapshot["cases"])}
    output_key = f"output/{content_id}.json"
    client.put_object(
        Bucket=bucket, Key=output_key,
        Body=json.dumps(result, sort_keys=True, allow_nan=False).encode(), ContentType="application/json",
    )
    return {"bucket": bucket, "key": output_key, **result}
