# estat-jp-census

Answer questions about Japan's 2020 census, written in Japanese, by looking the figures up with tools.
Every answer is checked exactly against a fixed snapshot of official statistics, so the reward never depends on a judge model.

令和2年国勢調査の数字を道具で調べて、日本語の質問に答える環境です。正解は同梱した統計表の写しから計算しているので、採点に AI の判定を使いません。

## What it measures

- Finding the right municipality among 1,965 areas (the nation, 47 prefectures, every city, town and village, Tokyo's 23 wards and the wards of designated cities)
- Reading Japanese category labels (sex, five-year age bands, 再掲 groups such as 65歳以上)
- Multi-step work: list a prefecture, compute shares or derived ratios, rank, filter on two conditions, compare two prefectures
- Submitting one clean answer through a tool call

This is version 1. It is meant first as a practice ground for small and mid-sized open models doing tool use in Japanese: mid-sized models already score high, small ones do not (see Results). A harder setting for frontier models is planned for a later version.

## Tools

| Tool | What it returns |
|---|---|
| `census_search_areas(query)` | Areas whose Japanese name matches |
| `census_list_areas(parent_code)` | The municipalities of a prefecture, counted the way the questions count them |
| `census_categories()` | Valid sex and age labels |
| `census_population(area_code, sex, age)` | One population figure |
| `census_table(parent_code, sex, age)` | One figure for every municipality of a prefecture |
| `census_age_stats(area_code, sex)` | Mean and median age |
| `census_calculate(expression)` | Arithmetic |
| `census_submit_answer(answer)` | Submit the final answer (once) |

The tools read only the shipped snapshot. Nothing calls the e-Stat API at run time.

## Question types (13)

| Type | Example |
|---|---|
| `total` | Population of a municipality |
| `age_band` | Population of one sex in one five-year age band |
| `age_share` | Share of an age group (%) |
| `sex_ratio` | Men per 100 women |
| `extreme` | Municipality with the highest / lowest share |
| `rank` | Rank of a municipality within its prefecture |
| `threshold_count` | How many municipalities have a share at or above X% |
| `mean_age_diff` | Difference in mean age between two areas |
| `cond_count` | Count with two conditions (population and share) |
| `derived_extreme` | Highest / lowest on a derived ratio (old-age index, share of women aged 20-39) |
| `share_kth` | The k-th highest / lowest municipality |
| `small_sum` | Total population of municipalities below a size |
| `cross_pref_diff` | Difference between the top shares of two prefectures |

Questions are generated so the answer is unambiguous: rankings keep a clear gap to the next place, and counts keep every municipality away from the threshold. Unit tests check that every gold answer scores 1, and recompute the ranking, counting and derived-ratio answers independently.

## Splits and scoring

- `split="eval"` (default): 10 held-out prefectures (岩手・福島・千葉・石川・岐阜・京都・鳥取・徳島・佐賀・沖縄), 30 questions per type, 390 questions
- `split="train"`: the other 37 prefectures, 150 per type, 1,932 questions
- Reward 1 if the submitted answer is right, else 0. Integers must match exactly; decimals must be within half a unit of the precision the question asks for; names must name the right municipality. An answer written in prose without calling `census_submit_answer` scores 0.

## Results (v1)

Run with no harness tools (`--env.agent.harness.id null`), so the model can use only the census tools. Questions sampled at random from the eval split.

| Model | Correct | Notes |
|---|---|---|
| Qwen3.8-27B | 73 / 76 (96%) | The 3 misses never submitted |
| gpt-oss-120b | 47 / 80 (59%) | Most misses wrote the answer in prose instead of calling the submit tool |
| Granite 4.0 micro | 1 / 40 | |

All open models were served through Cloudflare Workers AI. Gemma 4 26B-A4B, Apertus 1.5 8B and Mistral Small 3.1 24B are not listed: most of their runs failed because the response from the provider could not be parsed, which is not a measure of the model.

Frontier models have not been measured yet.

## Run it

```bash
prime env install caplogue/estat-jp-census
vf-run estat-jp-census -m <model> -n 40 -s true -r 1 \
  --env.agent.harness.id null --env.agent.runtime.type subprocess --env.agent.max-turns 30
```

## Data and attribution

出典：政府統計の総合窓口(e-Stat)（https://www.e-stat.go.jp/）

Source: Statistics Bureau of Japan, 2020 Population Census, Basic Complete Tabulation on Population (令和2年国勢調査 人口等基本集計), retrieved through the e-Stat API on 2026-12-12.

- Table 2-7-1 (statsDataId 0003445162): population by sex and five-year age band
- Table 2-5-2 (statsDataId 0003445160): mean and median age

This environment edits and reshapes those tables (加工して作成). It keeps only "all nationalities", drops the rows for municipalities as they were in 2000, and stores "-" (no figure) as 0. The questions, answers and code are ours; they are not produced or endorsed by the Government of Japan or the Statistics Bureau.

The e-Stat content is used under the e-Stat Terms of Use, which are compatible with CC BY 4.0. The code in this repository is MIT licensed.

## Author

caplogue — https://caplogue.com
