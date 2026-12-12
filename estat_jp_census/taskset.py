"""estat-jp-census: answer questions about Japan's 2020 census by looking the figures up with tools.

Each task is one question about a prefecture or municipality, written in Japanese. The agent sees
the data only through tools over a fixed snapshot of two e-Stat tables (population by sex and
five-year age band, and mean / median age, for every prefecture and municipality) and submits
one answer. Gold answers are computed from the same snapshot, so the reward does not depend on
what the model writes: integers must match exactly, shares and ratios within the rounding the
question asks for, and names must name the right municipality.

Questions are chosen so the answer is unambiguous: rankings keep a clear gap between first and
second place, and counts above a threshold keep every municipality away from the threshold.
Train and eval prefectures are disjoint, so the eval split measures looking things up in places
the training data never asked about."""

import random
from collections.abc import Callable, Iterator
from typing import Literal

import verifiers.v1 as vf

from estat_jp_census.census import SEX_JA, Census, load, name_matches, parse_number
from estat_jp_census.servers.census_tools import CensusState, CensusToolset, CensusToolsetConfig

EVAL_PREFS = ("03000", "07000", "12000", "17000", "21000", "26000", "31000", "36000", "41000", "47000")
"""岩手・福島・千葉・石川・岐阜・京都・鳥取・徳島・佐賀・沖縄. Every other prefecture is train."""

DEFAULT_PER_TYPE = {"train": 150, "eval": 30}

SHARE_GROUPS = ("（再掲）15歳未満", "（再掲）15～64歳", "（再掲）65歳以上", "（再掲）75歳以上")
RANK_GAP_PCT = 0.2
"""Shares: first place must beat second by at least this many percentage points."""
THRESHOLD_MARGIN_PCT = 0.15
"""Counts above a threshold: no municipality may sit within this many points of it."""

INSTRUCTIONS = """あなたは日本の公的統計を調べる担当者です。census の道具で令和2年（2020年）国勢調査の数字を調べ、質問に答えてください。

決まり（答えはこの決まりで採点します）:
- 数字はすべて令和2年国勢調査（2020年10月1日現在）の、国籍を問わない人口です。
- 年齢の割合（%）の分母は、その地域の人口から年齢「不詳」を除いた人数です。分子は該当する年齢区分の人数です。
- 人口性比は「男性の人口 ÷ 女性の人口 × 100」です。
- 「市区町村」は、市（政令指定都市は区に分けず市全体）・町・村と、東京都の23区のことです。政令指定都市の区は数えません。census_list_areas で都道府県を指定すると、この数え方の一覧が出ます。
- 割合や平均年齢で比べる・数える質問では、人口が0人の市区町村（2020年の福島県双葉町）は除きます。
- 小数で答える質問は、途中の計算では四捨五入せず、最後に指定された桁に四捨五入して答えてください。
- 「〇人以上」「〇%以上」はその値ちょうどを含み、「〇人未満」は含みません。
- 答えは必ず census_submit_answer の道具を呼んで1回だけ提出してください。文章で書いただけの答えは採点されません。
- 提出する answer には答えだけを入れます。数値の答えは数字だけ（単位・説明・地域名を付けない）、地域の答えは市区町村の名前だけです。"""

ANSWER_HINT = {"int": "答えは整数です。", "float": "答えは小数です。", "name": "答えは市区町村の名前です。"}


class CensusData(vf.TaskData):
    qtype: str
    pref: str
    """Prefecture code the question is about (decides the split)."""
    answer_kind: Literal["int", "float", "name"]
    gold: str
    """Exact gold answer: an integer, a float (unrounded) or an area code."""
    tolerance: float = 0.0
    """Accepted absolute error for float answers (half a unit of the asked precision)."""
    params: dict = {}
    """Inputs the solver needs to recompute the gold answer."""


class CensusTaskConfig(vf.TaskConfig):
    tools: CensusToolsetConfig = CensusToolsetConfig()


def is_correct(census: Census, data: CensusData, answer: str | None) -> bool:
    if answer is None:
        return False
    if data.answer_kind == "name":
        return name_matches(answer, census, data.gold)
    value = parse_number(answer)
    if value is None:
        return False
    if data.answer_kind == "int":
        return value == int(data.gold)
    return abs(value - float(data.gold)) <= data.tolerance + 1e-9


class CensusTask(vf.Task[CensusData, CensusState, CensusTaskConfig]):
    @classmethod
    def toolsets(cls, config: CensusTaskConfig) -> list[vf.Toolset]:
        return [CensusToolset(config.tools)]

    @vf.stop
    async def submitted(self, trace: vf.Trace) -> bool:
        return trace.state.submitted is not None

    @vf.reward(weight=1.0)
    async def correct(self, trace: vf.Trace) -> float:
        return float(is_correct(load(), self.data, trace.state.submitted))

    @vf.metric
    async def answered(self, trace: vf.Trace) -> float:
        return float(trace.state.submitted is not None)

    @vf.metric
    async def data_lookups(self, trace: vf.Trace) -> float:
        return float(trace.state.lookups)

    @vf.metric
    async def calculations(self, trace: vf.Trace) -> float:
        return float(trace.state.calculations)

    async def validate(self, runtime: vf.Runtime) -> bool:
        """Gold check: recompute the answer from the snapshot and make sure it scores 1."""
        c = load()
        recomputed = GENERATORS[self.data.qtype][1](c, self.data)
        if recomputed != self.data.gold:
            return False
        if self.data.answer_kind == "name":
            return is_correct(c, self.data, c.areas[self.data.gold]["name"])
        if self.data.answer_kind == "float":
            digits = 1 if self.data.tolerance >= 0.05 else 2
            return is_correct(c, self.data, f"{float(self.data.gold):.{digits}f}")
        return is_correct(c, self.data, self.data.gold)


# --- question generators ---------------------------------------------------------------------
# Each generator returns (question text, answer_kind, gold, tolerance, params) or None to skip;
# each solver recomputes gold from the params stored on the task, independently of the text.

def _pick_area(c: Census, rng: random.Random, pref: str, with_wards: bool = True) -> str:
    units = c.populated(pref)
    if with_wards:
        units = units + [w for u in units if c.areas[u]["kind"] == "city" for w in c.children.get(u, [])
                         if c.areas[w]["kind"] == "ward"]
    return rng.choice(units)


def gen_total(c, rng, pref):
    a = _pick_area(c, rng, pref)
    q = f"{c.full_name(a)}の総人口は何人ですか？"
    return q, "int", str(c.total(a)), 0.0, {"area": a}


def solve_total(c, d):
    return str(c.total(d.params["area"]))


def gen_band(c, rng, pref):
    a = _pick_area(c, rng, pref)
    sex = rng.choice(["0", "1", "2"])
    lo = 5 * rng.randrange(0, 18)
    width = rng.choice([2, 3, 4])
    hi = min(lo + 5 * width, 100) - 1
    who = {"0": "", "1": "男性の", "2": "女性の"}[sex]
    q = f"{c.full_name(a)}の{who}{lo}～{hi}歳の人口は何人ですか？"
    return q, "int", str(c.band_sum(a, sex, lo, hi)), 0.0, {"area": a, "sex": sex, "lo": lo, "hi": hi}


def solve_band(c, d):
    p = d.params
    return str(c.band_sum(p["area"], p["sex"], p["lo"], p["hi"]))


def gen_share(c, rng, pref):
    a = _pick_area(c, rng, pref)
    g = rng.choice(SHARE_GROUPS)
    label = g.replace("（再掲）", "")
    q = f"{c.full_name(a)}の人口に占める{label}の人口の割合は何%ですか？小数第1位まで答えてください。"
    return q, "float", repr(c.share(a, g)), 0.05, {"area": a, "group": g}


def solve_share(c, d):
    return repr(c.share(d.params["area"], d.params["group"]))


def gen_sex_ratio(c, rng, pref):
    a = _pick_area(c, rng, pref)
    q = f"{c.full_name(a)}の人口性比（女性100人に対する男性の人数）はいくつですか？小数第1位まで答えてください。"
    return q, "float", repr(c.sex_ratio(a)), 0.05, {"area": a}


def solve_sex_ratio(c, d):
    return repr(c.sex_ratio(d.params["area"]))


def _metric(c: Census, metric: str) -> Callable[[str], float]:
    if metric == "total":
        return lambda a: float(c.total(a))
    return lambda a: c.share(a, metric)


def _ranked(c, pref, metric):
    f = _metric(c, metric)
    return sorted(((f(u), u) for u in c.populated(pref)), reverse=True)


def gen_extreme(c, rng, pref):
    metric = rng.choice(SHARE_GROUPS)
    highest = rng.random() < 0.5
    ranked = _ranked(c, pref, metric)
    if not highest:
        ranked = ranked[::-1]
    if len(ranked) < 3 or abs(ranked[0][0] - ranked[1][0]) < RANK_GAP_PCT:
        return None
    label = metric.replace("（再掲）", "")
    word = "最も高い" if highest else "最も低い"
    q = f"{c.areas[pref]['name']}の市区町村のうち、人口に占める{label}の人口の割合が{word}のはどこですか？"
    return q, "name", ranked[0][1], 0.0, {"metric": metric, "highest": highest}


def solve_extreme(c, d):
    ranked = _ranked(c, d.pref, d.params["metric"])
    return (ranked if d.params["highest"] else ranked[::-1])[0][1]


def gen_rank(c, rng, pref):
    ranked = _ranked(c, pref, "total")
    k = rng.randrange(2, 6)
    if len(ranked) <= k or len({v for v, _ in ranked[: k + 1]}) < k + 1:
        return None
    q = f"{c.areas[pref]['name']}の市区町村のうち、総人口が{k}番目に多いのはどこですか？"
    return q, "name", ranked[k - 1][1], 0.0, {"k": k}


def solve_rank(c, d):
    return _ranked(c, d.pref, "total")[d.params["k"] - 1][1]


def gen_threshold_count(c, rng, pref):
    metric = rng.choice(SHARE_GROUPS[2:])
    shares = [c.share(u, metric) for u in c.populated(pref)]
    lo, hi = sorted(shares)[len(shares) // 5], sorted(shares)[(4 * len(shares)) // 5]
    candidates = [t for t in range(int(lo), int(hi) + 1)
                  if all(abs(s - t) >= THRESHOLD_MARGIN_PCT for s in shares)]
    if not candidates:
        return None
    t = rng.choice(candidates)
    label = metric.replace("（再掲）", "")
    q = f"{c.areas[pref]['name']}の市区町村のうち、人口に占める{label}の人口の割合が{t}%以上のところはいくつありますか？"
    return q, "int", str(sum(s >= t for s in shares)), 0.0, {"metric": metric, "threshold": t}


def solve_threshold_count(c, d):
    p = d.params
    return str(sum(c.share(u, p["metric"]) >= p["threshold"] for u in c.populated(d.pref)))


def gen_mean_age_diff(c, rng, pref):
    units = c.populated(pref)
    if len(units) < 2:
        return None
    a, b = rng.sample(units, 2)
    diff = abs(c.mean_age(a) - c.mean_age(b))
    q = (f"{c.full_name(a)}と{c.full_name(b)}の平均年齢の差は何歳ですか？"
         f"大きいほうから小さいほうを引き、小数第2位まで答えてください。")
    return q, "float", repr(diff), 0.005, {"a": a, "b": b}


def solve_mean_age_diff(c, d):
    return repr(abs(c.mean_age(d.params["a"]) - c.mean_age(d.params["b"])))


# --- multi-step questions --------------------------------------------------------------------
# These need a figure for every municipality of a prefecture (several tables combined per row),
# so they cannot be answered by reading one number off one table.

POP_THRESHOLDS = (3000, 5000, 10000, 20000, 30000, 50000, 100000, 200000)
POP_MARGIN = 0.02
"""Population thresholds: no municipality within this relative distance of the threshold."""


def _clear_threshold(values, t, margin):
    return all(abs(v - t) >= margin for v in values)


def _pop_thresholds(c, units):
    pops = [c.total(u) for u in units]
    return [p for p in POP_THRESHOLDS if _clear_threshold(pops, p, p * POP_MARGIN)
            and 2 <= sum(v < p for v in pops) <= len(pops) - 2]


def gen_cond_count(c, rng, pref):
    units = c.populated(pref)
    pops = _pop_thresholds(c, units)
    if not pops:
        return None
    p = rng.choice(pops)
    metric = rng.choice(SHARE_GROUPS[2:] + SHARE_GROUPS[:1])
    big = rng.random() < 0.5
    group = [u for u in units if (c.total(u) >= p) == big]
    shares = [c.share(u, metric) for u in group]
    if len(shares) < 2:
        return None
    lo, hi = min(shares), max(shares)
    ts = [t for t in range(int(lo) + 1, int(hi) + 1) if _clear_threshold(shares, t, THRESHOLD_MARGIN_PCT)]
    if not ts:
        return None
    t = rng.choice(ts)
    label = metric.replace("（再掲）", "")
    size = f"総人口が{p:,}人以上" if big else f"総人口が{p:,}人未満"
    q = (f"{c.areas[pref]['name']}の市区町村のうち、{size}で、かつ人口に占める{label}の人口の割合が"
         f"{t}%以上のところはいくつありますか？")
    return q, "int", str(sum(s >= t for s in shares)), 0.0, {"pop": p, "big": big, "metric": metric, "threshold": t}


def solve_cond_count(c, d):
    p = d.params
    return str(sum(c.share(u, p["metric"]) >= p["threshold"] for u in c.populated(d.pref)
                   if (c.total(u) >= p["pop"]) == p["big"]))


def _old_age_index(c, a):
    return 100 * c.value(a, "0", c.age_by_name["（再掲）65歳以上"]) / c.value(a, "0", c.age_by_name["（再掲）15～64歳"])


def _young_women_share(c, a):
    return 100 * c.band_sum(a, "2", 20, 39) / c.known_age_total(a, "2")


DERIVED = {
    "old_age_index": (_old_age_index, "老年人口指数（65歳以上の人口 ÷ 15～64歳の人口 × 100）", 0.5),
    "young_women": (_young_women_share, "女性の人口（年齢「不詳」を除く）に占める20～39歳の女性の割合", 0.2),
}


def _derived_ranked(c, pref, key):
    f = DERIVED[key][0]
    return sorted(((f(c, u), u) for u in c.populated(pref)), reverse=True)


def gen_derived_extreme(c, rng, pref):
    key = rng.choice(list(DERIVED))
    highest = rng.random() < 0.5
    ranked = _derived_ranked(c, pref, key)
    if not highest:
        ranked = ranked[::-1]
    _, label, gap = DERIVED[key]
    if len(ranked) < 3 or abs(ranked[0][0] - ranked[1][0]) < gap:
        return None
    word = "最も高い" if highest else "最も低い"
    q = f"{c.areas[pref]['name']}の市区町村のうち、{label}が{word}のはどこですか？"
    return q, "name", ranked[0][1], 0.0, {"key": key, "highest": highest}


def solve_derived_extreme(c, d):
    ranked = _derived_ranked(c, d.pref, d.params["key"])
    return (ranked if d.params["highest"] else ranked[::-1])[0][1]


def gen_share_kth(c, rng, pref):
    metric = rng.choice(SHARE_GROUPS)
    highest = rng.random() < 0.5
    ranked = _ranked(c, pref, metric)
    if not highest:
        ranked = ranked[::-1]
    k = rng.randrange(2, 6)
    if len(ranked) <= k + 1:
        return None
    v = [x for x, _ in ranked]
    if abs(v[k - 2] - v[k - 1]) < RANK_GAP_PCT or abs(v[k - 1] - v[k]) < RANK_GAP_PCT:
        return None
    label = metric.replace("（再掲）", "")
    word = "高い" if highest else "低い"
    q = f"{c.areas[pref]['name']}の市区町村のうち、人口に占める{label}の人口の割合が{k}番目に{word}のはどこですか？"
    return q, "name", ranked[k - 1][1], 0.0, {"metric": metric, "highest": highest, "k": k}


def solve_share_kth(c, d):
    p = d.params
    ranked = _ranked(c, d.pref, p["metric"])
    return (ranked if p["highest"] else ranked[::-1])[p["k"] - 1][1]


def gen_small_sum(c, rng, pref):
    units = c.municipalities(pref)
    pops = [p for p in _pop_thresholds(c, units) if sum(c.total(u) < p for u in units) >= 3]
    if not pops:
        return None
    p = rng.choice(pops)
    q = f"{c.areas[pref]['name']}の市区町村のうち、総人口が{p:,}人未満のところの総人口を合計すると何人ですか？"
    return q, "int", str(sum(c.total(u) for u in units if c.total(u) < p)), 0.0, {"pop": p}


def solve_small_sum(c, d):
    p = d.params["pop"]
    return str(sum(c.total(u) for u in c.municipalities(d.pref) if c.total(u) < p))


def gen_cross_pref_diff(c, rng, pref, prefs=None):
    others = [p for p in (prefs or []) if p != pref]
    if not others:
        return None
    other = rng.choice(others)
    metric = rng.choice(SHARE_GROUPS)
    tops = []
    for p in (pref, other):
        r = _ranked(c, p, metric)
        if len(r) < 3 or r[0][0] - r[1][0] < RANK_GAP_PCT:
            return None
        tops.append(r[0][0])
    label = metric.replace("（再掲）", "")
    q = (f"{c.areas[pref]['name']}と{c.areas[other]['name']}で、それぞれ人口に占める{label}の人口の割合が"
         f"最も高い市区町村を探し、その2つの割合の差（%ポイント）を求めてください。大きいほうから小さいほうを引き、"
         f"小数第1位まで答えてください。")
    return q, "float", repr(abs(tops[0] - tops[1])), 0.05, {"other": other, "metric": metric}


def solve_cross_pref_diff(c, d):
    m = d.params["metric"]
    return repr(abs(_ranked(c, d.pref, m)[0][0] - _ranked(c, d.params["other"], m)[0][0]))


GENERATORS = {
    "total": (gen_total, solve_total),
    "age_band": (gen_band, solve_band),
    "age_share": (gen_share, solve_share),
    "sex_ratio": (gen_sex_ratio, solve_sex_ratio),
    "extreme": (gen_extreme, solve_extreme),
    "rank": (gen_rank, solve_rank),
    "threshold_count": (gen_threshold_count, solve_threshold_count),
    "mean_age_diff": (gen_mean_age_diff, solve_mean_age_diff),
    "cond_count": (gen_cond_count, solve_cond_count),
    "derived_extreme": (gen_derived_extreme, solve_derived_extreme),
    "share_kth": (gen_share_kth, solve_share_kth),
    "small_sum": (gen_small_sum, solve_small_sum),
    "cross_pref_diff": (gen_cross_pref_diff, solve_cross_pref_diff),
}
NEEDS_PREFS = {"cross_pref_diff"}
"""Generators that pick a second prefecture from the same split."""


def generate(c: Census, split: str, per_type: int, seed: int) -> Iterator[CensusData]:
    prefs = [p for p in c.prefectures() if (p in EVAL_PREFS) == (split == "eval")]
    for qtype, (gen, _) in GENERATORS.items():
        rng = random.Random(f"{seed}:{split}:{qtype}")
        seen: set[str] = set()
        made = 0
        for _ in range(per_type * 50):
            if made >= per_type:
                break
            pref = rng.choice(prefs)
            out = gen(c, rng, pref, prefs) if qtype in NEEDS_PREFS else gen(c, rng, pref)
            if out is None:
                continue
            q, kind, gold, tol, params = out
            if q in seen:
                continue
            seen.add(q)
            yield CensusData(
                id=f"{split}-{qtype}-{made:04d}",
                name=f"{qtype}: {q}",
                prompt=f"{INSTRUCTIONS}\n\n質問: {q}（{ANSWER_HINT[kind]}）",
                qtype=qtype,
                pref=pref,
                answer_kind=kind,
                gold=gold,
                tolerance=tol,
                params=params,
            )
            made += 1


class CensusConfig(vf.TasksetConfig):
    split: Literal["train", "eval"] = "eval"
    """Eval prefectures (held out): 岩手・福島・千葉・石川・岐阜・京都・鳥取・徳島・佐賀・沖縄.
    Train: the other 37."""
    per_type: int | None = None
    """Questions per question type (13 types). Default: 150 train, 30 eval."""
    seed: int = 0
    task: CensusTaskConfig = CensusTaskConfig()


class CensusTaskset(vf.Taskset[CensusTask, CensusConfig]):
    def load(self) -> list[CensusTask]:
        c = self.config
        per_type = c.per_type or DEFAULT_PER_TYPE[c.split]
        return [CensusTask(row, c.task) for row in generate(load(), c.split, per_type, c.seed)]

