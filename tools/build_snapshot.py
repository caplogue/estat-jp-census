"""Build the shipped snapshot from the raw e-Stat downloads kept next to this file.

Usage: python tools/build_snapshot.py [output path]
Default output: estat_jp_census/data/census2020.json.gz
Values '-' (no applicable figure) are stored as 0. Old (pre-merger) municipalities are dropped."""
import gzip
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PKG = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent / "estat_jp_census" / "data" / "census2020.json.gz"

m = json.load(open(HERE / "meta_0003445162.json", encoding="utf-8"))
m2 = json.load(open(HERE / "meta_0003445160.json", encoding="utf-8"))
areas = [i for i in m["classes"]["area"]["items"] if i.get("@level") != "7"]
by = {a["@code"]: a for a in areas}


def pref_of(code: str) -> str:
    return code[:2] + "000"


area_out = []
for a in areas:
    code, lvl, parent = a["@code"], a["@level"], a.get("@parentCode")
    if lvl == "1":
        kind = "national"
    elif lvl == "2":
        kind = "prefecture"
    elif code == "13100":
        kind = "special_ward_area"  # 特別区部 (aggregate of the 23 wards)
    elif lvl == "4" and parent == "13100":
        kind = "special_ward"
    elif lvl == "5":
        kind = "ward"  # 政令指定都市の区
    elif lvl == "4":
        kind = "city"
    else:
        kind = "town_village"
    area_out.append({"code": code, "name": a["@name"], "kind": kind, "parent": parent,
                     "pref": None if lvl == "1" else pref_of(code)})

sexes = [{"code": i["@code"], "name": i["@name"]} for i in m["classes"]["cat02"]["items"]]
ages = [{"code": i["@code"], "name": i["@name"]} for i in m["classes"]["cat03"]["items"]]
si = {s["code"]: n for n, s in enumerate(sexes)}
ai = {a["code"]: n for n, a in enumerate(ages)}

pop = {a["code"]: [[None] * len(ages) for _ in sexes] for a in area_out}
for r in json.load(gzip.open(HERE / "raw_0003445162.json.gz", "rt", encoding="utf-8")):
    v = r["$"]
    pop[r["@area"]][si[r["@cat02"]]][ai[r["@cat03"]]] = 0 if v == "-" else int(v)

tabs = {i["@code"]: i["@name"] for i in m2["classes"]["tab"]["items"]}
stat = {a["code"]: {} for a in area_out}
for r in json.load(gzip.open(HERE / "raw_0003445160.json.gz", "rt", encoding="utf-8")):
    key = {"平均年齢": "mean_age", "年齢中位数": "median_age"}[tabs[r["@tab"]]]
    v = r["$"]
    stat[r["@area"]].setdefault(key, [None] * len(sexes))[si[r["@cat02"]]] = None if v in ("-", "…", "X") else float(v)

missing = sum(x is None for p in pop.values() for row in p for x in row)
assert missing == 0, missing

t1, t2 = m["table"], m2["table"]
snapshot = {
    "source": {
        "publisher": "総務省統計局「令和2年国勢調査 人口等基本集計」",
        "via": "政府統計の総合窓口(e-Stat) API",
        "url": "https://www.e-stat.go.jp/",
        "tables": [
            {"statsDataId": "0003445162", "no": t1["TITLE"]["@no"], "title": t1["TITLE"]["$"],
             "survey_date": t1["SURVEY_DATE"], "open_date": t1["OPEN_DATE"], "updated_date": t1["UPDATED_DATE"]},
            {"statsDataId": "0003445160", "no": t2["TITLE"]["@no"], "title": t2["TITLE"]["$"],
             "survey_date": t2["SURVEY_DATE"], "open_date": t2["OPEN_DATE"], "updated_date": t2["UPDATED_DATE"]},
        ],
        "retrieved": "2026-12-12",
        "processing": "国籍総数のみ。2000年時点の旧市町村の行を除いた。'-'（該当数値なし）は0として収録。",
    },
    "sexes": sexes,
    "ages": ages,
    "areas": area_out,
    "population": pop,
    "age_stats": stat,
}
with gzip.open(PKG, "wt", encoding="utf-8") as f:
    json.dump(snapshot, f, ensure_ascii=False, separators=(",", ":"))
print("areas", len(area_out), "ok")
