"""Controls for the verifier: the snapshot is internally consistent, gold answers score 1,
wrong / missing answers score 0, and gold answers recomputed another way agree."""

import asyncio
from collections import Counter
from types import SimpleNamespace

import pytest

from estat_jp_census.census import MUNICIPALITY_KINDS, calculate, load
from estat_jp_census.servers.census_tools import CensusState, CensusToolset, CensusToolsetConfig
from estat_jp_census.taskset import EVAL_PREFS, GENERATORS, CensusConfig, CensusTaskset


@pytest.fixture(scope="module")
def c():
    return load()


@pytest.fixture(scope="module")
def eval_tasks():
    return CensusTaskset(CensusConfig(split="eval")).load()


@pytest.fixture(scope="module")
def train_tasks():
    return CensusTaskset(CensusConfig(split="train", per_type=20)).load()


def score(task, answer):
    trace = SimpleNamespace(state=CensusState(submitted=answer))
    return asyncio.run(task.correct(trace))


def gold_answer(c, task):
    d = task.data
    if d.answer_kind == "name":
        return c.areas[d.gold]["name"]
    if d.answer_kind == "float":
        return f"{float(d.gold):.{1 if d.tolerance >= 0.05 else 2}f}"
    return d.gold


# --- the snapshot ---------------------------------------------------------------------------

def test_snapshot_shape(c):
    assert len(c.areas) == 1965
    assert len(c.prefectures()) == 47
    assert sum(len(c.municipalities(p)) for p in c.prefectures()) == 1741
    assert len(c.bands) == 21


def test_men_plus_women_is_total(c):
    for code in c.order:
        for age in c.age_index:
            assert c.value(code, "1", age) + c.value(code, "2", age) == c.value(code, "0", age), (code, age)


def test_bands_plus_unknown_is_total(c):
    unknown = c.age_by_name["年齢「不詳」"]
    for code in c.order:
        for sex in "012":
            bands = sum(c.value(code, sex, b) for b in c.bands)
            assert bands + c.value(code, sex, unknown) == c.total(code, sex), (code, sex)


def test_municipalities_add_up_to_prefecture(c):
    for p in c.prefectures():
        assert sum(c.total(u) for u in c.municipalities(p)) == c.total(p), p
    assert sum(c.total(p) for p in c.prefectures()) == c.total("00000")


def test_snapshot_records_its_source(c):
    s = c.source
    assert s["url"] == "https://www.e-stat.go.jp/" and s["processing"]
    assert [t["statsDataId"] for t in s["tables"]] == ["0003445162", "0003445160"]


# --- the tasks ------------------------------------------------------------------------------

def test_eval_split_size_and_types(eval_tasks):
    counts = Counter(t.data.qtype for t in eval_tasks)
    assert set(counts) == set(GENERATORS)
    assert all(n == 30 for n in counts.values()), counts
    assert len({t.data.id for t in eval_tasks}) == len(eval_tasks)
    assert len({t.data.prompt for t in eval_tasks}) == len(eval_tasks)


def test_splits_do_not_share_prefectures(eval_tasks, train_tasks):
    assert all(t.data.pref in EVAL_PREFS for t in eval_tasks)
    assert not any(t.data.pref in EVAL_PREFS for t in train_tasks)


def test_generation_is_deterministic():
    a = CensusTaskset(CensusConfig(split="eval", per_type=5)).load()
    b = CensusTaskset(CensusConfig(split="eval", per_type=5)).load()
    assert [t.data.model_dump() for t in a] == [t.data.model_dump() for t in b]


def test_gold_scores_one(c, eval_tasks, train_tasks):
    for task in eval_tasks + train_tasks:
        assert asyncio.run(task.validate(None)), task.data.id
        assert score(task, gold_answer(c, task)) == 1.0, task.data.id


def test_missing_and_wrong_answers_score_zero(c, eval_tasks):
    for task in eval_tasks:
        d = task.data
        assert score(task, None) == 0.0
        assert score(task, "") == 0.0
        if d.answer_kind == "int":
            assert score(task, str(int(d.gold) + 1)) == 0.0
        elif d.answer_kind == "float":
            assert score(task, f"{float(d.gold) + 3 * d.tolerance + 0.01:.2f}") == 0.0
        else:
            others = [u for u in c.populated(d.pref) if u != d.gold]
            assert score(task, c.areas[others[0]]["name"]) == 0.0


def test_answer_formats_are_accepted(c, eval_tasks):
    for task in eval_tasks:
        d = task.data
        if d.answer_kind == "int":
            assert score(task, f"{int(d.gold):,}人") == 1.0
            assert score(task, str(int(d.gold)).translate(str.maketrans("0123456789", "０１２３４５６７８９"))) == 1.0
        elif d.answer_kind == "name":
            assert score(task, c.full_name(d.gold)) == 1.0
            assert score(task, c.full_name(d.gold).replace(" ", "")) == 1.0


def test_rankings_have_a_clear_winner(c, eval_tasks):
    for task in eval_tasks:
        d = task.data
        if d.qtype == "extreme":
            vals = sorted(c.share(u, d.params["metric"]) for u in c.populated(d.pref))
            if d.params["highest"]:
                vals = vals[::-1]
            assert abs(vals[0] - vals[1]) >= 0.2
            assert c.share(d.gold, d.params["metric"]) == vals[0]
        if d.qtype == "rank":
            totals = sorted((c.total(u) for u in c.municipalities(d.pref)), reverse=True)
            assert c.total(d.gold) == totals[d.params["k"] - 1]
            assert totals.count(c.total(d.gold)) == 1


def test_threshold_counts_stay_off_the_threshold(c, eval_tasks):
    for task in eval_tasks:
        d = task.data
        if d.qtype == "threshold_count":
            shares = [c.share(u, d.params["metric"]) for u in c.populated(d.pref)]
            assert all(abs(s - d.params["threshold"]) >= 0.15 for s in shares)


def _share(c, a, name):
    age = {x["name"]: x["code"] for x in c.ages}
    known = c.value(a, "0", age["総数"]) - c.value(a, "0", age["年齢「不詳」"])
    return 100 * c.value(a, "0", age[name]) / known


def test_conditional_counts_stay_off_both_thresholds(c, eval_tasks):
    seen = 0
    for task in eval_tasks:
        d = task.data
        if d.qtype != "cond_count":
            continue
        seen += 1
        p = d.params
        units = c.populated(d.pref)
        assert all(abs(c.total(u) - p["pop"]) >= 0.02 * p["pop"] for u in units)
        group = [u for u in units if (c.total(u) >= p["pop"]) == p["big"]]
        assert all(abs(_share(c, u, p["metric"]) - p["threshold"]) >= 0.15 for u in group)
        assert int(d.gold) == sum(_share(c, u, p["metric"]) >= p["threshold"] for u in group)
    assert seen == 30


def test_derived_rankings_are_recomputed_by_hand(c, eval_tasks):
    age = {x["name"]: x["code"] for x in c.ages}
    for task in eval_tasks:
        d = task.data
        if d.qtype != "derived_extreme":
            continue
        def f(u):
            if d.params["key"] == "old_age_index":
                return 100 * c.value(u, "0", age["（再掲）65歳以上"]) / c.value(u, "0", age["（再掲）15～64歳"])
            young = sum(c.value(u, "2", age[n]) for n in ("20～24歳", "25～29歳", "30～34歳", "35～39歳"))
            return 100 * young / (c.value(u, "2", age["総数"]) - c.value(u, "2", age["年齢「不詳」"]))
        vals = sorted(((f(u), u) for u in c.populated(d.pref)), reverse=d.params["highest"])
        assert vals[0][1] == d.gold
        assert abs(vals[0][0] - vals[1][0]) >= 0.2


def test_kth_share_has_gaps_on_both_sides(c, eval_tasks):
    for task in eval_tasks:
        d = task.data
        if d.qtype != "share_kth":
            continue
        k = d.params["k"]
        vals = sorted((_share(c, u, d.params["metric"]) for u in c.populated(d.pref)), reverse=d.params["highest"])
        assert _share(c, d.gold, d.params["metric"]) == vals[k - 1]
        assert abs(vals[k - 2] - vals[k - 1]) >= 0.2 and abs(vals[k - 1] - vals[k]) >= 0.2


def test_small_sums_and_cross_prefecture_diffs(c, eval_tasks):
    for task in eval_tasks:
        d = task.data
        if d.qtype == "small_sum":
            p = d.params["pop"]
            small = [c.total(u) for u in c.municipalities(d.pref) if c.total(u) < p]
            assert len(small) >= 3 and int(d.gold) == sum(small)
        if d.qtype == "cross_pref_diff":
            assert d.params["other"] in EVAL_PREFS and d.params["other"] != d.pref
            tops = [max(_share(c, u, d.params["metric"]) for u in c.populated(p)) for p in (d.pref, d.params["other"])]
            assert abs(float(d.gold) - abs(tops[0] - tops[1])) < 1e-9


def test_band_sums_match_independent_count(c, eval_tasks):
    """Recount the 5-year bands from their names, not through Census.band_sum."""
    for task in eval_tasks:
        d = task.data
        if d.qtype != "age_band":
            continue
        p = d.params
        want = 0
        for a in c.ages:
            name = a["name"]
            if name == "100歳以上":
                start, end = 100, 200
            elif name.endswith("歳") and "～" in name and not name.startswith("（"):
                start, end = (int(x) for x in name[:-1].split("～"))
            else:
                continue
            if p["lo"] <= start and end <= p["hi"]:
                want += c.value(p["area"], p["sex"], a["code"])
        assert want == int(d.gold), d.id


# --- the tools ------------------------------------------------------------------------------

def tools():
    t = CensusToolset(CensusToolsetConfig())
    asyncio.run(t.setup_task(None))
    return t


def test_tools_reach_the_gold(c):
    t = tools()
    hits = t.search_areas("京都市")
    assert "26100" in hits
    rows = t.list_areas("26000")
    assert rows.count("\n") == len(c.municipalities("26000"))
    assert f"{c.total('26100')}人" in t.population("26100", "0", "00")
    assert t.state.lookups == 3
    assert t.submit_answer("1") == "答えを受け付けました。"
    assert t.submit_answer("2") == "答えはもう提出されています。"
    assert t.state.submitted == "1"


def test_tools_reject_bad_codes():
    t = tools()
    assert "ありません" in t.population("99999", "0", "00")
    assert "sex" in t.population("26100", "3", "00")
    assert "ありません" in t.age_stats("abc", "0")


def test_calculator_is_safe():
    assert calculate("１２３,４５６ / 2") == 61728.0
    assert calculate("round(100*3/7, 1)") == 42.9
    for bad in ("__import__('os')", "open('x')", "2**1000", "[1,2]", "a+1"):
        with pytest.raises(Exception):
            calculate(bad)


def test_designated_city_wards_are_not_municipalities(c):
    for p in c.prefectures():
        assert all(c.areas[u]["kind"] in MUNICIPALITY_KINDS for u in c.municipalities(p))
    assert len(c.municipalities("13000")) == 62  # 23 wards + 26 cities + 5 towns + 8 villages


def test_only_futaba_is_empty(c):
    empty = [u for p in c.prefectures() for u in c.municipalities(p) if u not in c.populated(p)]
    assert empty == ["07546"] and c.areas["07546"]["name"] == "双葉町"
