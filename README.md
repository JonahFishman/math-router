# Learned LLM Router for Math Problems

## Summary

I built a router that sends each AIME problem to the cheapest of three models it expects to solve it. Against always using the top rung, deepseek@low, the text router cuts cost by 17.7% at 1.3 points lower accuracy. But it is no better than random routing at the same cost, so the savings come from mixing in cheaper models, not from routing intelligently. The top rung costs only 2.5× the cheapest, which already solves 80.8% of problems, so choosing the models mattered more than routing between them.

Route each competition math problem to the cheapest model setting likely to solve it, and measure how much of the cost gap between "always use the top rung" and a perfect oracle the router closes, at equal accuracy.

## Problem

Cheap models now solve most competition math, but not all of it. If a router could tell in advance which problems the cheap model will get right, it could send only the rest to a more expensive model and pay less for the same accuracy.

This repo tests that on AIME. The ladder has three rungs: haiku@none → gpt-6-luna → deepseek-flash@low. The question is how much a learned router saves against always calling the top rung, and how much of the gap to the oracle (the cheapest rung that actually got each problem right) it closes.

The project started on MATH. A model screen found it saturated: on 50 level 4–5 problems, Luna, gpt-oss-20b, Haiku and DeepSeek all scored 98–100%. So the main experiment moved to AIME, where the cheap rungs still miss a real share.

## Setup

### Dataset
**Main: AIME 1983–2026.** Integer answers 0–999, graded exactly. Built from four pinned Hugging Face sources ([`gneubig/aime-1983-2024`](https://huggingface.co/datasets/gneubig/aime-1983-2024) CC0, [`Maxwell-Jia/AIME_2024`](https://huggingface.co/datasets/Maxwell-Jia/AIME_2024) MIT, [`MathArena/aime_2025`](https://huggingface.co/datasets/MathArena/aime_2025) and [`MathArena/aime_2026`](https://huggingface.co/datasets/MathArena/aime_2026) CC BY-NC-SA 4.0). Underlying problems © MAA.
- 991 problems after cleaning (1 dropped with two accepted answers; 17 dropped that refer to a figure not included in the text).
- 40 problems (stratified by era × problem number) were used only to choose the models, and are **excluded** from evaluation. **951 evaluation problems.**

**Saturation check: MATH** (Hendrycks et al., 2021), 50 level 4–5 problems from the test split, via [`EleutherAI/hendrycks_math`](https://huggingface.co/datasets/EleutherAI/hendrycks_math) (MIT).

### Models
Routing ladder (fixed before evaluation, from a 40-problem screen):

| Rung | Model | Reasoning effort | Price in / out ($/1M tokens) |
|---|---|---|---|
| 1 (cheapest) | anthropic/claude-haiku-5.5 | none | 0.10 / 0.50 |
| 2 | openai/gpt-6-luna | default (medium) | 0.10 / 0.50 |
| 3 (top) | deepseek/deepseek-v4.1-flash | low | 0.05 / 0.48 |

Reference (not a routing option): openai/gpt-6.2-sol, default effort, $2.00 / $10.00.

All calls go through OpenRouter, with one pinned provider per model. Prices are OpenRouter list prices on 2026-12-16.

### Prompt
One template for every model (prompt version `v2`):

```
Solve the following math problem. Show your work step by step, then give your final answer in \boxed{}.

Problem:
{problem}
```

- `max_tokens` 32,000. A response cut off at the limit counts as wrong.
- Temperature 0 for deepseek-flash. Haiku, Luna and Sol ran at their defaults: none of their OpenRouter providers list `temperature` as a supported parameter, so the code never sends it to them (REVIEW S2-2).
- One call per (model, problem). Every response is cached, so reruns cost nothing.
- Grading: the last `\boxed{}` (falling back to a "Final Answer:" line) is checked against the reference with [`math-verify`](https://github.com/huggingface/Math-Verify).

## Method

Three routers are compared on one cost vs. accuracy chart. In every one, each problem's prediction comes from a classifier that never saw that problem: 5-fold out-of-fold predictions, with the regularization strength chosen by nested CV inside each training fold. There's no class weighting, since the routing threshold needs calibrated probabilities.

- **Text router.** Before any model is called, a logistic regression per rung predicts P(correct) from the problem text: a [bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5) embedding plus log length, number of `$...$` expressions and has-figure. Asymptote figure code is replaced by the word `[figure]` before embedding. The problem goes to the cheapest rung with P ≥ t; if none qualifies, it goes to deepseek@low.
- **Metadata router, a cheating baseline.** Same rule, but the classifiers see only the AIME problem number and era. A real router wouldn't have either. This checks whether the text router learns more than "late problems are hard".
- **Cascade.** Always call haiku@none. A classifier on Haiku's *response* predicts P(correct) from four things: whether an answer was extracted, whether it's an integer 0–999, whether the response hit the cut-off, and log output tokens. Below t, call Luna and do the same, adding log reasoning tokens; below t again, call deepseek@low. The cost counts every call made, so Haiku is always paid for.

**The cascade was added after seeing the first results**, which showed the text router barely beating the metadata baseline. Its features were fixed before any cascade result was computed, and no other router variants were tried. Even so, it's a design choice made with the 951 evaluation problems in view.

Sweeping t from 0 to 1 traces each router's curve. Random routing is the straight line between neighbouring rungs: its expected accuracy at each cost. All confidence intervals come from 2,000 bootstrap resamples of the problems.

Details and alternatives for every choice: [REVIEW.md](REVIEW.md).

## Results

### Cost vs. accuracy
![Cost vs accuracy](figures/cost_accuracy.png)

No router curve sits clearly above random routing, except the cascade at the cheapest end. There is little room to win. Always deepseek@low costs $1.338 per 1,000 problems, only 2.5× always Haiku, and Haiku alone already solves 80.8%. Picking the right models for the ladder mattered more than routing between them.

**Accuracy minus random routing at the same cost, in points [95% CI].** For each budget, the table reads each curve at the highest threshold whose cost stays within the budget, and compares it with random routing at that cost. It's a descriptive reading of the curves above, with no tuning. Exact costs and thresholds: [`results/versus_random_at_budgets.md`](results/versus_random_at_budgets.md).

<!-- BEGIN results/versus_random_at_budgets_wide.md -->
| budget per 1k problems   | text              | metadata          | cascade           |
|:-------------------------|:------------------|:------------------|:------------------|
| $0.60                    | +0.2 [-0.9, +1.2] | -0.2 [-1.0, +0.6] | +1.1 [+0.2, +2.0] |
| $0.70                    | -0.5 [-2.0, +1.0] | -0.8 [-2.3, +0.7] | +1.0 [-0.8, +2.5] |
| $0.80                    | -0.2 [-1.8, +1.4] | -0.1 [-1.8, +1.5] | +0.2 [-2.1, +2.1] |
| $0.90                    | +0.6 [-0.6, +2.0] | -0.2 [-1.4, +1.1] | -1.8 [-4.2, +0.4] |
| $1.00                    | +0.2 [-0.6, +1.1] | -1.0 [-2.1, +0.0] | -2.6 [-4.1, -1.0] |
| $1.10                    | +0.0 [-0.9, +1.0] | -0.7 [-1.8, +0.5] | -1.8 [-3.1, -0.5] |
| $1.20                    | +0.3 [-0.5, +1.2] | -0.1 [-1.1, +0.8] | -1.9 [-3.4, -0.5] |
| $1.30                    | -0.2 [-0.6, +0.2] | -0.5 [-1.2, +0.2] | -2.1 [-3.7, -0.7] |
<!-- END results/versus_random_at_budgets_wide.md -->

The text and metadata routers are no better than random routing at any budget: every interval includes zero. The cascade, added after I saw the Stage 3 results, beats random only at $0.60, by 1.1 points [+0.2, +2.0], and is worse than random from $1.00 up. It catches Haiku's wrong answers well (AUC 0.86), but those are the hard problems, where Luna and DeepSeek use 2.8 and 3.4 times as many reasoning tokens. Paying for Haiku and then for an expensive escalation costs 38.7% more than always deepseek@low at the 1-point target.

### One operating point: within 1 point of always deepseek@low
This is one operating point on the curves above. For each router: the cheapest threshold whose accuracy is within 1 point of always deepseek@low, with the threshold for each fold chosen on the other four folds. On held-out problems the 1-point target can be missed. Always deepseek@low costs $1.338 per 1,000 problems at 97.2%; the oracle costs $0.773.

<!-- BEGIN results/headline_readme.md -->
| router   | accuracy   | vs deepseek@low (pts)   |   $ per 1k problems | savings vs deepseek@low (%)   | gap to oracle closed (%)   | vs random routing (pts)   |
|:---------|:-----------|:------------------------|--------------------:|:------------------------------|:---------------------------|:--------------------------|
| text     | 95.9%      | -1.3 [-2.3, -0.2]       |               1.101 | +17.7 [+13.6, +21.8]          | +41.9 [+32.6, +51.6]       | +0.1 [-0.8, +1.2]         |
| metadata | 96.0%      | -1.2 [-2.2, -0.2]       |               1.231 | +8.0 [+5.7, +10.7]            | +19.0 [+13.6, +25.1]       | -0.5 [-1.4, +0.4]         |
| cascade  | 96.2%      | -0.9 [-2.3, +0.4]       |               1.856 | -38.7 [-46.8, -30.5]          | -91.7 [-118.7, -68.7]      | -0.9 [-2.3, +0.4]         |
<!-- END results/headline_readme.md -->

Full table: [`results/headline.md`](results/headline.md). The same numbers with t chosen on all problems (optimistic): [`results/headline_in_sample_optimistic.md`](results/headline_in_sample_optimistic.md). Thresholds per fold: [`results/thresholds_per_fold.md`](results/thresholds_per_fold.md).

At this operating point the text router costs 17.7% less than always deepseek@low and closes 41.9% of the gap to the oracle. It lands 1.3 points below deepseek@low [-2.3, -0.2], so on held-out folds it misses the 1-point target. It is no better than random routing at the same cost (+0.1 points [-0.8, +1.2]), so the savings come from the cheaper models in the mix. The metadata router saves 8.0% and is also no better than random.

### Contamination check: results by era
![Accuracy by era](figures/accuracy_by_era.png)

- Accuracy per era with 95% Wilson CIs: [`results/accuracy_by_era.md`](results/accuracy_by_era.md). Router savings per era: [`results/savings_by_era.md`](results/savings_by_era.md).
- **2026 alone:** [`results/accuracy_2026.md`](results/accuracy_2026.md). 28 evaluation problems: one 2026 problem was in the model-selection screen and one was dropped for a missing figure. It's the year most likely to be after the models' training cutoffs, but too small to count as an era result.
- **"Known answer" citations:** how often each model's response says "the known/standard answer", by era, with accuracy when it does vs. doesn't: [`results/known_answer_by_era.md`](results/known_answer_by_era.md). Descriptive only; never a router feature.

Haiku's accuracy falls from 90.6% on pre-2000 problems to 76.1% on 2020+ problems, and the two intervals don't overlap. Only Haiku says it is using a "known" or "standard" answer, in 316 of 951 responses, and it is less accurate when it does (66.1% vs 88.0%). On 2020+ problems the text router still saves 17.0% against always deepseek@low and is still no better than random routing. 2026 has only 28 problems, too few to conclude anything.

### Separate finding: the cheap ladder vs. a frontier model (Sol)
**These are not the router's savings; the router is measured against always deepseek@low above.** Accuracy and cost of each rung, each router and the oracle vs. always gpt-6.2-sol: [`results/separate_finding_vs_sol.md`](results/separate_finding_vs_sol.md).

This is a separate finding, not router savings. Always deepseek@low costs $1.338 per 1,000 problems, about 3.9 times less than always Sol at $5.180. It is 1.4 points less accurate (97.2% vs 98.5%). On AIME, the frontier model buys little extra accuracy for its price.

### Calibration and failure analysis
![Calibration](figures/calibration.png)

Reliability bins: [`results/calibration_bins.md`](results/calibration_bins.md). Problems a router answered with a cheaper rung that got them wrong, by problem-number band and era: [`results/failure_analysis.md`](results/failure_analysis.md). Per-rung classifier quality (out-of-fold AUC with 95% CIs) is in REVIEW.md, S3-9 and S3-10.

At the 1-point target the text router almost never trusts Haiku: it sends 0.7% of problems there, 57.7% to Luna and 41.5% to DeepSeek. That split rests on Luna's classifier, which is near chance (AUC 0.58 [0.51, 0.66]), and what signal it has comes from the embedding, not from problem length (REVIEW S3-9). The metadata router predicts Haiku better (AUC 0.75 vs 0.67) but is no better than random, because easy problems are cheap for every model. On problems 1–5, sending a problem to Haiku instead of Luna saves $0.09 per 1,000 and drops accuracy from 96.6% to 94.1%; on problems 11–15 the same move saves $0.88 (REVIEW S5-2).

### Saturation: current models on MATH
50 level 4–5 MATH problems (Sol and Opus ran on the first 20 only): [`results/math_saturation.md`](results/math_saturation.md).

MATH is saturated: on 50 level 4–5 problems Luna and DeepSeek scored 100%, and Haiku and gpt-oss-20b scored 98%. Luna cost $0.231 per 1,000 problems. Sol and Opus also scored 100% on their 20 problems, at $2.424 and $12.594. Cheap models now match frontier models here, so there is nothing left to route.

## Limitations

- AIME and MATH are public, and older AIME problems are very likely in the models' training data. Without reasoning, some models appear to recall answers: in the screen, every correct luna@none answer was pre-2020, and haiku@none says "the known answer" in 316 of 951 responses. See the contamination check.
- There's no held-out test set. The thresholds are cross-fitted, but the cascade was designed after the text router's results on the same 951 problems were known (see Method).
- The bootstrap CIs hold thresholds and classifiers fixed. They show which problems happened to be sampled, not the variation from retraining or re-choosing t, so the true uncertainty is somewhat larger.
- Each model answered each problem once. Haiku, Luna and Sol ran at their default temperature because OpenRouter doesn't offer a temperature setting for them on any provider (checked against its endpoint listings; temperature 0 was never sent and tested). So a rerun could give different answers on some problems. Run-to-run variation wasn't measured.
- The ladder was chosen on a 40-problem screen. Haiku misses 19% of evaluation problems, below the 30–60% the design aimed for, and the top rung costs only about 2.5× the bottom one. Both limit how much any router can save.
- **Grader strictness (format, not math).** Answers must be in `\boxed{}` or on a "Final Answer:" line. haiku@none sometimes ends with a bold number like `**660**` instead. 9 of those bold numbers match the reference but are graded wrong; counting them would raise haiku@none from 80.8% to 81.7%. The grader was left unchanged to avoid tuning it after seeing evaluation results (REVIEW S2-14). As a result, routers send slightly more problems past Haiku than they need to.
- 17 problems that depend on a figure missing from the text were dropped. 40 evaluation problems include Asymptote figure code, which the models saw but the text router's embedder didn't.
- Costs are what OpenRouter billed on 2026-12-16, with one pinned provider per model. Different prices or providers would move every cost number.
- Latency isn't measured, and the cascade makes up to three calls one after another.

## Reproduce

### From the published cache (no API key, no spending)
Every model response is in a cache attached to the [v1.0 release](https://github.com/JonahFishman/math-router/releases/tag/v1.0): `math-router-cache-v1.0.tar.gz`, 8.4 MB compressed and 28 MB unpacked. It holds `data/router.db` (problems, responses, grades, embeddings, router_table) and the screen CSVs. No API keys or request headers are stored in it. Licenses for the problem text are in `data/DATA_LICENSE.txt` inside the archive.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

# download the cache and its checksum
curl -LO https://github.com/JonahFishman/math-router/releases/download/v1.0/math-router-cache-v1.0.tar.gz
curl -LO https://github.com/JonahFishman/math-router/releases/download/v1.0/math-router-cache-v1.0.tar.gz.sha256

# verify: should print "math-router-cache-v1.0.tar.gz: OK"
# (expected SHA256: 7fac1e515a196b30e1738cbb41ccba6a73ae55b85771808c316d9d4bb619f975)
sha256sum -c math-router-cache-v1.0.tar.gz.sha256   # macOS: shasum -a 256 -c ...

tar -xzf math-router-cache-v1.0.tar.gz              # unpacks into data/
.venv/bin/python -m src.evaluate                    # all figures, results/ tables and README tables (~5 min)
```

No `.env` or API key is needed. `src.evaluate` opens the cache read-only and makes no network calls. To keep the cache somewhere other than `data/`, unpack it there and run `.venv/bin/python -m src.evaluate --data-dir path/to/data`. `src.embed` and `src.train` also rerun from the cache without a key, if you want to rebuild the embeddings and classifiers too (`src.embed` downloads the embedding model from Hugging Face once).

### From scratch (makes paid API calls)
```bash
cp .env.example .env              # then add your OpenRouter key

.venv/bin/python -m src.data          # MATH sample      -> data/router.db
.venv/bin/python -m src.data_aime     # AIME problems    -> data/router.db
.venv/bin/python -m src.screen math   --report-only   # MATH saturation table (from cache)
.venv/bin/python -m src.screen aime   --report-only   # AIME model screen (from cache)
.venv/bin/python -m src.collect       # full run (reads the cache; only pays for missing calls)
.venv/bin/python -m src.grade         # grade the full run, per-model and per-era report

.venv/bin/python -m src.embed         # local embeddings (free) -> embeddings table
.venv/bin/python -m src.train         # nested-CV classifiers -> router_table, classifier_report
.venv/bin/python -m src.evaluate      # all figures + results/ tables, no API calls (~5 min)
```

Total API spend: **$9.05** (MATH screen, AIME model screen, effort screen and the full AIME run), against a $100 hard cap.

## License

The code in this repository is under the [MIT License](LICENSE). That covers the code only. The response cache attached to the release (`math-router-cache-v1.0.tar.gz`) contains problem text from other sources and follows `data/DATA_LICENSE.txt` inside the archive. Part of it is CC BY-NC-SA 4.0, so the archive is for non-commercial use only.
