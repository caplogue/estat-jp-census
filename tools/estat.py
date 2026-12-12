"""Small e-Stat API client used only to build the snapshot (never shipped with the environment).

The appId is read from the environment variable ESTAT_APP_ID and is never written anywhere.
Get one at https://www.e-stat.go.jp/api/ . Building the snapshot from the raw files in this
folder (build_snapshot.py) needs no appId."""
import json
import os
import time
import urllib.parse
import urllib.request

BASE = "https://api.e-stat.go.jp/rest/3.0/app/json/"
UA = "caplogue-evals/0.1 (snapshot builder)"


def _key() -> str:
    key = os.environ.get("ESTAT_APP_ID")
    if not key:
        raise RuntimeError("set ESTAT_APP_ID to your e-Stat API appId")
    return key


def call(path: str, **params) -> dict:
    params["appId"] = _key()
    url = BASE + path + "?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                data = json.load(r)
            time.sleep(1.0)  # one request at a time, with a gap
            return data
        except Exception:
            if attempt == 3:
                raise
            time.sleep(5 * (attempt + 1))
    raise RuntimeError("unreachable")


def meta(stats_id: str) -> dict:
    d = call("getMetaInfo", statsDataId=stats_id)
    inf = d["GET_META_INFO"]["METADATA_INF"]
    out = {"table": inf["TABLE_INF"], "classes": {}}
    for c in inf["CLASS_INF"]["CLASS_OBJ"]:
        items = c["CLASS"] if isinstance(c["CLASS"], list) else [c["CLASS"]]
        out["classes"][c["@id"]] = {"name": c["@name"], "items": items}
    return out


def data(stats_id: str, **filters) -> list[dict]:
    rows, start = [], 1
    while True:
        d = call("getStatsData", statsDataId=stats_id, startPosition=start, limit=100000,
                 metaGetFlg="N", cntGetFlg="N", **filters)
        sd = d["GET_STATS_DATA"]
        status = sd["RESULT"]["STATUS"]
        if status not in (0, 1):
            raise RuntimeError(sd["RESULT"])
        inf = sd.get("STATISTICAL_DATA", {}).get("DATA_INF")
        if not inf:
            break
        v = inf["VALUE"]
        rows.extend(v if isinstance(v, list) else [v])
        nxt = sd["STATISTICAL_DATA"]["RESULT_INF"].get("NEXT_KEY")
        if not nxt:
            break
        start = int(nxt)
    return rows
