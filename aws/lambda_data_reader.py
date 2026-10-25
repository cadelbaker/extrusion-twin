"""TwinMaker data reader: serves the replay CSV from S3 as time series.

Environment variables: BUCKET (required), KEY (default replay/replay_val.csv)
Times in the file are treated as UTC.
"""
import csv
import io
import os
from datetime import datetime, timezone

import boto3

BUCKET = os.environ.get("BUCKET", "")
KEY = os.environ.get("KEY", "replay/replay_val.csv")
PAGE = 2000
NUMERIC = ["measured", "pred_median", "lower95", "upper95",
           "lower80", "upper80", "lower50", "upper50", "outside95"]

s3 = boto3.client("s3")
_cache = {}


def rows():
    if "rows" not in _cache:
        body = s3.get_object(Bucket=BUCKET, Key=KEY)["Body"].read()
        _cache["rows"] = list(csv.DictReader(io.StringIO(body.decode())))
    return _cache["rows"]


def to_key(iso=None, epoch=None):
    """Comparable 'YYYY-MM-DDTHH:MM:SS' string from ISO text or epoch s."""
    if iso:
        return str(iso)[:19]
    if epoch is not None:
        t = datetime.fromtimestamp(int(epoch), tz=timezone.utc)
        return t.strftime("%Y-%m-%dT%H:%M:%S")
    return None


def lambda_handler(event, context):
    props = [p for p in (event.get("selectedProperties") or NUMERIC)
             if p in NUMERIC]
    start = to_key(event.get("startTime"), event.get("startDateTime"))
    end = to_key(event.get("endTime"), event.get("endDateTime"))
    data = [r for r in rows()
            if (start is None or r["time"] >= start)
            and (end is None or r["time"] <= end)]
    if str(event.get("orderByTime", "")).upper().startswith("DESC"):
        data = data[::-1]
    first = int(event.get("nextToken") or 0)
    size = min(int(event.get("maxResults") or PAGE), PAGE)
    page = data[first:first + size]
    out = []
    for p in props:
        vals = [{"time": r["time"] + "Z",
                 "value": {"doubleValue": float(r[p])}}
                for r in page if r.get(p) not in (None, "")]
        out.append({"entityPropertyReference": {
            "entityId": event.get("entityId"),
            "componentName": event.get("componentName"),
            "propertyName": p}, "values": vals})
    resp = {"propertyValues": out}
    if first + size < len(data):
        resp["nextToken"] = str(first + size)
    return resp