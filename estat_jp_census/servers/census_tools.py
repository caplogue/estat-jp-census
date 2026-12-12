"""The census tool server: look up areas and figures in the 2020 census snapshot, calculate, and
submit one answer.

Scoring never parses tool output or the model's prose: the submitted answer is stored on the
rollout state and compared with the gold answer by the task."""

import verifiers.v1 as vf

from estat_jp_census.census import KIND_JA, SEX_JA, Census, calculate, load, normalize_text

MAX_HITS = 15


class CensusToolsetConfig(vf.ToolsetConfig):
    pass


class CensusState(vf.State):
    """Per-rollout state shared with the task's scoring."""

    submitted: str | None = None
    """The submitted answer (None until submitted)."""
    lookups: int = 0
    """Data tool calls (search, list, population, table, age stats)."""
    calculations: int = 0


class CensusToolset(vf.Toolset[CensusToolsetConfig, CensusState]):
    TOOL_PREFIX = "census"

    async def setup_task(self, task) -> None:
        self.c: Census = load()

    def _area(self, code: str) -> str | None:
        if str(code) in self.c.areas:
            return None
        return f"地域コード {code!r} はありません。census_search_areas で地域コードを調べてください。"

    def _sex(self, sex: str) -> str | None:
        if str(sex) in SEX_JA:
            return None
        return "sex は 0（男女計）・1（男性）・2（女性）のどれかです。"

    def _age(self, age: str) -> str | None:
        if str(age) in self.c.age_index:
            return None
        return f"年齢コード {age!r} はありません。census_categories で年齢コードを調べてください。"

    @vf.tool
    def search_areas(self, query: str) -> str:
        """地域の名前の一部で、全国・都道府県・市区町村・政令指定都市の区を探します。最大15件の
        地域コード・名前・種別を返します。"""
        self.state.lookups += 1
        q = normalize_text(query)
        if not q:
            return "検索語が空です。"
        hits = [code for code in self.c.order if q in normalize_text(self.c.full_name(code))]
        if not hits:
            return f"{query!r} に当たる地域はありません。"
        rows = [f"{code} | {self.c.full_name(code)} | {KIND_JA[self.c.areas[code]['kind']]}" for code in hits[:MAX_HITS]]
        if len(hits) > MAX_HITS:
            rows.append(f"（ほか {len(hits) - MAX_HITS} 件。検索語を長くしてください）")
        return "\n".join(rows)

    @vf.tool
    def list_areas(self, parent_code: str) -> str:
        """ある地域の中の地域を一覧します。都道府県なら市区町村（政令指定都市は市全体で1行、
        東京都は23区を1区ずつ）、政令指定都市ならその区、全国（00000）なら47都道府県です。"""
        self.state.lookups += 1
        if err := self._area(parent_code):
            return err
        units = self.c.units_under(parent_code)
        if not units:
            return f"{self.c.full_name(parent_code)} の中に分かれた地域はありません。"
        lines = [f"{self.c.full_name(parent_code)} の中の地域（{len(units)}件）"]
        lines += [f"{u} | {self.c.areas[u]['name']} | {KIND_JA[self.c.areas[u]['kind']]}" for u in units]
        return "\n".join(lines)

    @vf.tool
    def categories(self) -> str:
        """男女と年齢の区分のコードを一覧します。年齢は5歳ごとの区分のほか、総数・年齢「不詳」・
        （再掲）15歳未満・15～64歳・65歳以上・75歳以上・85歳以上・20～69歳があります。"""
        sexes = " / ".join(f"{k}={v}" for k, v in SEX_JA.items())
        ages = "\n".join(f"{a['code']} | {a['name']}" for a in self.c.ages)
        return f"男女（sex）: {sexes}\n年齢（age）:\n{ages}"

    @vf.tool
    def population(self, area_code: str, sex: str, age: str) -> str:
        """1つの地域の、男女・年齢区分を指定した2020年の人口（人）を返します。"""
        self.state.lookups += 1
        for err in (self._area(area_code), self._sex(sex), self._age(age)):
            if err:
                return err
        v = self.c.value(area_code, sex, age)
        age_name = self.c.ages[self.c.age_index[age]]["name"]
        return f"{self.c.full_name(area_code)} | {SEX_JA[sex]} | {age_name} | {v}人"

    @vf.tool
    def table(self, parent_code: str, sex: str, age: str) -> str:
        """list_areas と同じ地域の一覧について、男女・年齢区分を指定した2020年の人口（人）を
        まとめて返します。"""
        self.state.lookups += 1
        for err in (self._area(parent_code), self._sex(sex), self._age(age)):
            if err:
                return err
        units = self.c.units_under(parent_code)
        if not units:
            return f"{self.c.full_name(parent_code)} の中に分かれた地域はありません。"
        age_name = self.c.ages[self.c.age_index[age]]["name"]
        lines = [f"{self.c.full_name(parent_code)} の中の地域 | {SEX_JA[sex]} | {age_name}（人）"]
        lines += [f"{u} | {self.c.areas[u]['name']} | {self.c.value(u, sex, age)}" for u in units]
        return "\n".join(lines)

    @vf.tool
    def age_stats(self, area_code: str, sex: str) -> str:
        """1つの地域の、2020年の平均年齢と年齢中位数（歳）を返します。"""
        self.state.lookups += 1
        for err in (self._area(area_code), self._sex(sex)):
            if err:
                return err
        mean, median = self.c.mean_age(area_code, sex), self.c.median_age(area_code, sex)
        return f"{self.c.full_name(area_code)} | {SEX_JA[sex]} | 平均年齢 {mean}歳 | 年齢中位数 {median}歳"

    @vf.tool
    def calculate(self, expression: str) -> str:
        """数式を計算します。使えるのは数字・+ - * / // % ** ( ) と round abs min max sum sqrt です。"""
        self.state.calculations += 1
        try:
            return repr(calculate(expression))
        except Exception as e:  # noqa: BLE001 - the message goes back to the model
            return f"計算できません: {e}"

    @vf.tool
    def submit_answer(self, answer: str) -> str:
        """最終的な答えを1回だけ提出します。数値は数字だけ、地域は名前だけを入れてください。
        提出すると会話は終わります。"""
        if self.state.submitted is not None:
            return "答えはもう提出されています。"
        self.state.submitted = str(answer)
        return "答えを受け付けました。"


if __name__ == "__main__":
    CensusToolset.run()
