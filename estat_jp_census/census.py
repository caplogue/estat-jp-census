"""The shipped snapshot of the 2020 Japanese census (e-Stat) and the arithmetic every part shares.

The snapshot is read once per process. Nothing here calls the e-Stat API: the environment only
reads the copy in `data/census2020.json.gz`, built by `tools/build_snapshot.py`."""

import ast
import gzip
import json
import math
import operator
import re
import unicodedata
from functools import lru_cache
from importlib import resources

KIND_JA = {
    "national": "全国",
    "prefecture": "都道府県",
    "city": "市",
    "town_village": "町村",
    "special_ward": "特別区",
    "special_ward_area": "特別区部（23区の合計）",
    "ward": "区（政令指定都市）",
}
MUNICIPALITY_KINDS = ("city", "town_village", "special_ward")
"""What the prompts call 市区町村: cities (designated cities as a whole), towns, villages and
Tokyo's 23 special wards. Designated-city wards and the 特別区部 total are not counted."""

SEX_JA = {"0": "男女計", "1": "男性", "2": "女性"}


class Census:
    def __init__(self, raw: dict):
        self.source = raw["source"]
        self.sexes = raw["sexes"]
        self.ages = raw["ages"]
        self.areas = {a["code"]: a for a in raw["areas"]}
        self.order = [a["code"] for a in raw["areas"]]
        self.pop = raw["population"]
        self.age_stats = raw["age_stats"]
        self.sex_index = {s["code"]: i for i, s in enumerate(self.sexes)}
        self.age_index = {a["code"]: i for i, a in enumerate(self.ages)}
        self.age_by_name = {a["name"]: a["code"] for a in self.ages}
        self.children: dict[str, list[str]] = {}
        for code in self.order:
            parent = self.areas[code]["parent"]
            if parent:
                self.children.setdefault(parent, []).append(code)
        # Five-year bands, in order: 0-4 ... 95-99, then 100+.
        self.bands = [a["code"] for a in self.ages if re.fullmatch(r"\d+～\d+歳|100歳以上", a["name"])]

    # --- names -----------------------------------------------------------------------------
    def pref_name(self, code: str) -> str:
        p = self.areas[code]["pref"]
        return self.areas[p]["name"] if p else ""

    def full_name(self, code: str) -> str:
        a = self.areas[code]
        if a["kind"] in ("national", "prefecture"):
            return a["name"]
        return f"{self.pref_name(code)} {a['name']}"

    def municipalities(self, pref: str) -> list[str]:
        return [c for c in self.order if self.areas[c]["pref"] == pref and self.areas[c]["kind"] in MUNICIPALITY_KINDS]

    def populated(self, pref: str) -> list[str]:
        """Municipalities with people in them. 福島県双葉町 had none on census day 2020 (the
        whole town was still under evacuation orders), so shares and ages are undefined there."""
        return [c for c in self.municipalities(pref) if self.known_age_total(c) > 0]

    def prefectures(self) -> list[str]:
        return [c for c in self.order if self.areas[c]["kind"] == "prefecture"]

    def units_under(self, parent: str) -> list[str]:
        """The rows a table call returns: municipalities of a prefecture, wards of a designated
        city, the 23 wards under 特別区部, or the prefectures under 全国."""
        kind = self.areas[parent]["kind"]
        if kind == "national":
            return self.prefectures()
        if kind == "prefecture":
            return self.municipalities(parent)
        return list(self.children.get(parent, []))

    # --- numbers ---------------------------------------------------------------------------
    def value(self, area: str, sex: str, age: str) -> int:
        return self.pop[area][self.sex_index[sex]][self.age_index[age]]

    def total(self, area: str, sex: str = "0") -> int:
        return self.value(area, sex, self.age_by_name["総数"])

    def known_age_total(self, area: str, sex: str = "0") -> int:
        """Total minus 年齢「不詳」: the denominator of every age share."""
        return self.total(area, sex) - self.value(area, sex, self.age_by_name["年齢「不詳」"])

    def band_sum(self, area: str, sex: str, lo: int, hi: int) -> int:
        """People aged lo..hi (both multiples of five; hi is the top of a band, e.g. 39)."""
        out = 0
        for code in self.bands:
            name = self.ages[self.age_index[code]]["name"]
            start = int(re.match(r"\d+", name).group())
            if lo <= start and start + 4 <= hi:
                out += self.value(area, sex, code)
        return out

    def share(self, area: str, group: str, sex: str = "0") -> float:
        return 100 * self.value(area, sex, self.age_by_name[group]) / self.known_age_total(area, sex)

    def sex_ratio(self, area: str) -> float:
        return 100 * self.total(area, "1") / self.total(area, "2")

    def mean_age(self, area: str, sex: str = "0") -> float:
        return self.age_stats[area]["mean_age"][self.sex_index[sex]]

    def median_age(self, area: str, sex: str = "0") -> float:
        return self.age_stats[area]["median_age"][self.sex_index[sex]]


@lru_cache(maxsize=1)
def load() -> Census:
    path = resources.files("estat_jp_census") / "data" / "census2020.json.gz"
    with path.open("rb") as raw, gzip.open(raw, "rt", encoding="utf-8") as f:
        return Census(json.load(f))


# --- answers -----------------------------------------------------------------------------------
_NUM = re.compile(r"-?\d+(?:\.\d+)?")


def normalize_text(s: str) -> str:
    s = unicodedata.normalize("NFKC", str(s))
    return re.sub(r"[\s　「」『』\"'。、]", "", s)


def parse_number(s: str) -> float | None:
    s = normalize_text(s).replace(",", "")
    m = _NUM.search(s)
    return float(m.group()) if m else None


def name_matches(answer: str, census: Census, code: str) -> bool:
    a = normalize_text(answer)
    area = census.areas[code]
    pref = census.pref_name(code)
    accepted = {normalize_text(x) for x in (area["name"], code, pref + area["name"], census.full_name(code))}
    return a in accepted


# --- calculator ------------------------------------------------------------------------------
_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}
_FUNCS = {"round": round, "abs": abs, "min": min, "max": max, "sum": lambda *x: sum(x), "sqrt": math.sqrt}


def calculate(expression: str) -> float:
    """Evaluate +, -, *, /, //, %, ** and round/abs/min/max/sum/sqrt over numbers only."""
    expr = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", unicodedata.normalize("NFKC", expression))

    def ev(node):
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            left, right = ev(node.left), ev(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 10:
                raise ValueError("exponent too large")
            return _OPS[type(node.op)](left, right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](ev(node.operand))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCS:
            return _FUNCS[node.func.id](*[ev(a) for a in node.args])
        raise ValueError("only numbers, + - * / // % ** ( ) and round/abs/min/max/sum/sqrt are allowed")

    if len(expr) > 2000:
        raise ValueError("expression too long")
    return ev(ast.parse(expr, mode="eval"))
