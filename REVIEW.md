# Review items

Every judgment call that can change the results. Each item is tagged in the code with `# REVIEW: <id>`.

Format: **Choice** / **Alternatives** / **If this is wrong**.

---

## Stage 1: Data + setup

S1-1 to S1-4 describe the MATH sample, which was used only for the 50-problem saturation check. S1-5 (storage) applies to the whole project.

### S1-1 Dataset source: `EleutherAI/hendrycks_math`, pinned to commit `21a5633`
- **Choice:** EleutherAI's Hugging Face mirror of MATH (Hendrycks et al., 2021). MIT license (same as the original repo). It has `problem`, `level` (1–5), `type` (subject), and `solution`. The revision is pinned in `config.yaml`.
- **Alternatives:** `nlile/hendrycks-MATH-benchmark` (no license tag), `qwedsacf/competition_math` (train only, single file). The original `hendrycks/competition_math` is disabled on HF (confirmed via the API; possibly a takedown notice, but the reason is unverified), which is why mirrors exist.
- **If wrong:** If the mirror differs from the original (edited problems, missing rows), our numbers aren't comparable to published MATH results. Low risk: the row counts match the original test set (5,000) and the level × subject counts look right.
- **Licensing note:** MATH draws on AMC/AIME-style competition problems. The dataset is released under MIT; the underlying problems' copyright is MAA's. This is fine for research use, but worth one sentence in the README.

### S1-2 Test split only
- **Choice:** Sample only from the 5,000-problem test split.
- **Alternatives:** Pool train (7,500) + test (5,000).
- **If wrong:** Neither split is truly "unseen" by today's models (see Limitations). The test split is at least the one model developers *say* they hold out. Using train would raise contamination further. One more catch: MATH-500, a 500-problem subset of this test split, is a very common eval target, so some of our problems may be ones models were specifically tuned on. We could tag which sampled problems are in MATH-500 and check whether accuracy differs.

### S1-3 Reference answer = the single `\boxed{}` in the solution; drop problems with 0 or 2+ boxes
- **Choice:** MATH has no separate answer column. We extract the contents of the `\boxed{...}` (or `\fbox{...}`) from the worked solution with a brace-matching scanner. 90 of 5,000 test problems (1.8%) have more than one box; we drop them. Every test problem has at least one box.
- **Alternatives:** Take the *last* box (common convention); use a mirror that ships a pre-extracted `answer` column (e.g. MATH-500, but that has only 500 problems).
- **If wrong:** Dropping multi-box problems removes a small, slightly unusual slice (multi-part answers), which biases the sample slightly toward single-answer problems. Taking the last box instead could grade against a wrong reference in some cases, which is worse: a wrong reference silently corrupts the labels the router learns from.

### S1-4 Sample size and level mix: 1,000 problems, levels 1–5 as 100 / 150 / 250 / 250 / 250
- **Choice:** Include levels 1–2, but at a lower share (25%) than levels 3–5 (75%). Within each level, subjects are allocated in proportion to their frequency at that level (largest-remainder rounding), then drawn with seed 42. The final order is shuffled, so the first 50 rows (the pilot) are a random mix.
- **Alternatives:** (a) Levels 3–5 only. (b) Natural test-set proportions (L1 is only 9% of the test set). (c) A bigger sample (e.g. 2,000). The projected spend (~$11) leaves room.
- **If wrong:** Without easy problems, the cheap model may almost never be right, so the router has little to learn and the result looks trivially "always frontier". With too many easy problems, the router's savings look inflated because they come from problems anyone could route. **Report savings broken down by level** so this choice is visible. On size: 1,000 problems gives ~500–700 positives per classifier, which is enough for logistic regression on 384-dim embeddings, but the bootstrap CIs will be wide-ish.

### S1-5 Storage: SQLite (`data/router.db`) for everything
- **Choice:** One SQLite file holds the problems table, and in Stage 2 the API response cache and results.
- **Alternatives:** Parquet files.
- **If wrong:** This doesn't change any numbers. SQLite was chosen because the cache is written one API call at a time and a crash mid-run must not lose or corrupt earlier calls. SQLite commits each row atomically; Parquet files have to be rewritten whole. pandas reads it with one line (`pd.read_sql`).

### S1-6 Model choice (SUPERSEDED 2026-12-16: the lineup is now chosen from the AIME screen, S2-8)
| Name | OpenRouter id | Price in / out ($/1M) | Role | Published MATH score* |
|---|---|---|---|---|
| llama-8b | meta-llama/llama-3.1-8b-instruct | 0.02 / 0.04 | cheap | ~52% |
| mistral-small | mistralai/mistral-small-3.2-24b-instruct | 0.075 / 0.20 | mid | ~69% |
| qwen-72b | qwen/qwen-2.5-72b-instruct | 0.36 / 0.40 | mid | ~83% |
| sonnet | anthropic/claude-sonnet-4.6 | 3.00 / 15.00 | frontier | not published for MATH; expect 90%+ |

\*Vendor-reported numbers on the full MATH test set (mostly 0-shot CoT), from memory, not verified. The pilot will measure the real numbers on our sample.
- **Why these:** The cheap model needs to be wrong on ~30–60% of problems or there's nothing to route, which rules out every current small *reasoning* model (they score 90%+ on MATH). Llama 3.1 8B is a well-known weak-but-real math model. The two mid models fill in the ladder so the router has more than a binary choice. Each step up costs more per call and should be more accurate (no model is "dominated": cheaper *and* better than a pricier one). Sonnet 4.6 is a widely used frontier model that still supports `temperature`. Many newer frontier models on OpenRouter don't.
- **Alternatives (superseded by the AIME screen, S2-8):** gpt-4o-mini as a mid model (dropped: costs more than qwen-72b per call but scores lower, so a router would never pick it). A newer frontier model (GPT-5.x, Claude Opus/Fable, Gemini 3.x Pro) would be more "current" but doesn't support temperature 0 and costs 1.3–3× more. A 3-model ladder (drop mistral-small) is simpler to explain.
- **If wrong:** If the cheap/mid models are too close to the frontier, routing is trivially easy and the savings look huge but mean little. If the frontier model isn't clearly the best, "match frontier accuracy" stops being a meaningful target. The pilot checks both.

### S1-7 Pin one provider per model, no fallbacks
- **Choice:** OpenRouter can send an open-weight model to any of several hosts, and they differ in price *and* quantization (e.g. llama-8b: DeepInfra fp8 at $0.02/$0.04, CoreWeave bf16 at $0.22/$0.22). We pin each model to one provider (`provider.order` + `allow_fallbacks: false`) and record the provider name on every response.
- **Alternatives:** Let OpenRouter pick (cheapest/fastest).
- **If wrong:** Unpinned, the same model's answers would come from a mix of fp8 and bf16 weights, adding hidden noise to the labels, and the "cost" of a model would vary call to call. The downside of pinning is that if DeepInfra has an outage the run stalls. That's fine, because the cache means we just resume.

### S1-8 Cost used in the analysis = list price × tokens, from config
- **Choice:** Each call's analysis cost is `input_tokens × price_in + output_tokens × price_out`, using the prices in `config.yaml`. Separately, the spend cap tracks the *actual billed* cost OpenRouter reports.
- **Alternatives:** Use the billed cost for everything.
- **If wrong:** Billed cost can drift (price changes mid-run, provider discounts), which would put noise in the cost axis that isn't about the router. Fixed list prices make the curve reproducible and easy to recompute if prices change. DeepInfra lists two prices for mistral-small ($0.06/$0.16 and $0.075/$0.20); config uses the one shown on the model's main listing.

### S1-9 Frontier model runs without extended thinking (SUPERSEDED: Sonnet 4.6 is no longer a candidate; every model now runs at its default reasoning setting, see S2-5)
- **Choice:** Sonnet 4.6 answers directly with step-by-step work in the visible output, no hidden reasoning budget.
- **Alternatives:** Turn on extended thinking (higher accuracy, roughly 5× the cost, and temperature isn't allowed with thinking on).
- **If wrong:** "Frontier" here means "strong model used the ordinary way," not "best possible answer." With thinking on, the frontier would be both more accurate and much pricier, so the gap a router can close would be bigger. That's a defensible alternative framing. State whichever we pick in the README.

### S1-10 Main dataset changes from MATH to a harder competition set (I decided, 2026-12-16)
- **Why:** The MATH screen (S2-4) showed 5 current models at 94–100% on levels 4–5, so the frontier→oracle gap a router could close was close to zero. MATH stays as a short saturation section (S2-7).
- **Candidates checked (Hugging Face, 2026-12-16):**

| | AIME | Omni-MATH | OlympiadBench (OE_TO_maths_en_COMP) |
|---|---|---|---|
| Source | `gneubig/aime-1983-2024` (CC0) + `Maxwell-Jia/AIME_2024` (MIT) + `opencompass/AIME2025` (MIT) + `MathArena/aime_2026` (CC BY-NC-SA 4.0) | `KbsdJames/Omni-MATH` (Apache 2.0) | `Hothan/OlympiadBench` (Apache 2.0) |
| Size usable | ~1,008 (1983–2026) | 4,428 total; 1,963 with integer answers | 674 total; 501 single numeric answer, no unit |
| Answer format | integer 0–999 (exact match) | free-form LaTeX; 879 contain words ("Yes", descriptions); official eval uses an LLM judge | typed: Numerical / Expression / Tuple / Interval; official eval is rule-based (sympy) |
| Metadata | year, contest (I/II), problem number 1–15 (rough difficulty) | difficulty 1–10, domain tree, source contest | subfield (4), difficulty is just "Competition" for all |
| Concerns | gneubig mirror is missing AIME 2024-I (filled from Maxwell-Jia); 1 ambiguous answer ("080 or 081") to drop; ~45 problems reference a figure (some with [asy] code) | answers need filtering; mostly HMMT; integer-answer subset skews easier (difficulty 4–5) | small; no graded difficulty |

- **Choice (I approved, 2026-12-16):** AIME 1983–2026 alone. Exact integer grading (no grader risk), ~1,000 problems, year metadata enables a contamination check, problem number is a usable difficulty label for the cheating baseline. Omni-MATH (integer-answer subset) is the backup if current cheap models still ace AIME.
- **Change from the proposal:** AIME 2025 comes from `MathArena/aime_2025` instead of `opencompass/AIME2025`. They contain the same 30 problems with the same answers, but opencompass has transcription errors ("Let $k$ be real numbers", an answer stored as `336^\circ`). MathArena states its problems were verified. Cost: 2025 is now CC BY-NC-SA instead of MIT.
- **License note:** The underlying AIME problems are © MAA. CC BY-NC-SA on AIME 2026 means non-commercial use, with attribution and share-alike on derived data. Fine for a portfolio project, but don't redistribute the cached responses under a looser license.


### S1-11 Difficulty/source metadata is never a router feature
- **Choice:** MATH `level`, `subject`; AIME `year`, `era`, `contest`, `problem_number`, `number_band`, `source_repo` are listed in `never_router_features` (config.yaml). `src/features.py` raises an error if any appears in the router's feature list; `train.py` must call it. They're used only by the difficulty-only baseline and the by-era contamination check.
- **Alternatives:** Allow problem number as a feature, since a deployed AIME router would arguably know it.
- **If wrong:** Problem number is a strong difficulty signal (AIME problems get harder from 1 to 15). Letting the router see it would make the embeddings look useful when the router is really reading the problem number. The baseline that sees *only* this metadata tells us how much of the router's performance is "just difficulty."

### S1-12 AIME cleaning: 1,009 loaded -> 988 kept
- **Sources:** 1983–2023 from `gneubig/aime-1983-2024` (its 2024 has only AIME II, so it's cut at 2023); 2024 from `Maxwell-Jia/AIME_2024` (all 30); 2025 and 2026 from MathArena. MathArena numbers problems 1–30: 1–15 = AIME I, 16–30 = AIME II. Verified for 2025 by matching all 30 against opencompass's separate I/II files; **assumed** for 2026.
- **Dropped 2022-II-8:** the official answer is "080 or 081 (both were accepted)".
- **Dropped 20 problems that refer to a figure that isn't in the text:** mentions "figure/diagram/pictured/shown" and has no `[asy]` drawing code. Problems whose figure is included as `[asy]` code are kept (~43). The rule is mechanical: at least 3 of the 20 are false positives (1992-4's "shown below" is a LaTeX array in the text; 1990-14 and 1999-2 use "figure" to mean a shape), and several others show only an *example* and are solvable without it.
- **Alternatives:** Hand-review each flagged problem; keep them all.
- **If wrong:** Keeping figure-dependent problems would count "can't see the picture" as "can't do the math," which is noise in the labels. Dropping 20 (2%) costs little. Note that the 2020+ era loses 6 problems to this rule, more than its share.
- **Restored (I decided, 2026-12-16):** 1990-14, 1992-4, 1999-2, the three false positives, via `figure_rule_keep_ids`. 17 figure drops remain; **991 problems** total (951 eval + 40 screen). The other 17 stay dropped.
- **The 20 problems originally dropped** (the 17 still dropped are in the `aime_figure_drops` table). The "assessment" column is only a starting point for checking by eye. To restore a problem, add its id to `figure_rule_keep_ids` in config.yaml and rerun `python -m src.data_aime`.

| id | year | trigger | assessment |
|---|---|---|---|
| 1985-4 | 1985 | "...division points closest to the opposite vertices, as shown in the figure" | figure needed |
| 1985-6 | 1985 | "As shown in the figure, △ABC is divided into six..." | figure needed |
| 1985-15 | 1985 | "...cut into two pieces A and B, as shown in the first figure below" | figure needed |
| 1987-6 | 1987 | "...divided into four parts of equal area by five segments as shown in the figure" | figure needed |
| 1987-15 | 1987 | "Squares S1 and S2 are inscribed in right triangle ABC, as shown in the figures below" | figure needed (which inscription is ambiguous) |
| 1990-14 | 1990 | "...and the figure is then creased along..." | **false positive**: "figure" means the shape |
| 1992-4 | 1992 | "The first few rows of the triangle are shown below. \[\begin{array}..." | **false positive**: the rows are in the text |
| 1992-12 | 1992 | "...the bite determined by the shaded square in the diagram..." | example only; rule stated in text |
| 1993-9 | 1993 | "(See figure.)" | probably solvable from text |
| 1994-14 | 1994 | "...reflects with an equal angle of reflection as shown" | figure needed (setup geometry) |
| 1999-2 | 1999 | "A line through the origin cuts this figure into two congruent polygons" | **false positive**: figure = the parallelogram given by coordinates |
| 1999-4 | 1999 | "The two squares shown share the same center O..." | figure needed (rotation not stated) |
| 2002-II-4 | 2002 | "The diagram indicates the path of blocks..." | figure needed |
| 2023-II-10 | 2023 | "One way to do this is shown below." | example only |
| 2024-I-6 | 2024 | "...as in the examples shown below." | example only |
| 2024-II-15 | 2024 | "The diagram below shows three of those rectangles." | example only |
| 2025-II-3 | 2025 | "One example is shown below (red is solid, blue is dashed)." | example only |
| 2025-II-5 | 2025 | "...into six minor arcs, as shown." | figure needed (arc order) |
| 2025-II-6 | 2025 | "...D is closer to FG than to EH, as shown." | probably solvable from text |
| 2026-I-15 | 2026 | "For example, the following diagram shows a way to partition..." | example only |

- **Answers:** All are integers 0–999. Leading zeros are removed ("080" -> "80"). Grading still goes through math-verify, so "80" and "080" match either way.

---

## Stage 2: Collection + grading

### S2-1 Prompt (v1)
- **Choice:** One user message: "Solve the following math problem. Show your work step by step, then give your final answer in \boxed{}." followed by the problem. No system prompt, no few-shot examples.
- **Alternatives:** The 4-shot "Minerva" prompt used in many papers; a system prompt with formatting rules.
- **If wrong:** Weak models sometimes forget `\boxed{}`, which counts as wrong (S2-3). That measures format-following as well as math. Check the `no_boxed` counts per model; if one model is high, the prompt is unfair to it.

### S2-2 Temperature 0 where supported; max_tokens 16,000; truncated = wrong
- **Choice:** Send `temperature: 0` only to models whose OpenRouter endpoints list `temperature` as a supported parameter (the `temperature_supported` flag in `config.yaml`). The OpenAI and Anthropic models in the screens don't, so they run at their default. `max_tokens` = 16,000 *including* reasoning tokens, and a response cut off at the limit is graded wrong.
- **Alternatives:** A smaller limit (cheaper, but more truncations on reasoning models); counting truncated answers as missing rather than wrong.
- **Why Haiku, Luna and Sol ran at default temperature (checked 2026-12-16):** The API didn't reject temperature 0, because it was never sent. Each model's flag was set from OpenRouter's per-endpoint `supported_parameters` list when the models were chosen. Rechecked against `GET /api/v1/models/<id>/endpoints`: no provider for claude-haiku-5.5 (5 providers), gpt-6-luna (6) or gpt-6.2-sol (6) lists `temperature`, and every DeepSeek v4.1 Flash provider does. Sending it anyway would most likely have been dropped by OpenRouter or refused by the provider, but that wasn't tested. Luna and Sol list `seed`, which was not sent. OpenAI treats a seed as best-effort, so it would have made reruns more repeatable but not deterministic. Haiku lists no seed.
- **If wrong:** Models without temperature 0 aren't deterministic, so their correct/wrong labels have some noise from sampling. A rerun could flip a few. If the limit is too low, a model that would have solved the problem looks wrong, and its accuracy is understated. Watch the `truncated` column.

### S2-3 Answer extraction: last `\boxed{}` in the response; none = wrong
- **Choice:** Same brace-matching scanner as for references; if the model boxes several things, take the last one.
- **Alternatives:** Let math-verify search the whole response; fall back to "The answer is X" patterns.
- **If wrong:** A model that answers correctly without a box is graded wrong. Logged as `no_boxed`.

### S2-4 Model screen before choosing the lineup
- **Choice:** Run 9 candidate models (8 current + Llama 8B as an anchor) on the first 50 level 4–5 problems of the shuffled sample. The two frontier models get only the first 20 of those, to stay under the approved $3.
- **Alternatives:** Pick from published benchmarks (not available for most of these models on MATH); screen on all levels.
- **If wrong:** 50 problems gives about ±13 points of uncertainty on an accuracy near 50% (±7 near 90%), so the screen can separate "too good to route" from "plenty of errors," but not rank close models. Using the same sample for choosing models and later for evaluation is a mild form of selection on the test data. We pick models whose accuracy *gap* looks useful, which could make the routing result slightly optimistic.

### S2-6 Answer-extraction fallback: "Final Answer: X" when there's no `\boxed{}` (I decided, 2026-12-16)
- **Choice:** If a response has no `\boxed{}`, take the text after the last "Final Answer:" on that line (case-insensitive, `$` and a trailing period stripped). This applies identically to every model, and every grade records which method found the answer (`extraction` = boxed / final_answer / none). Per-model fallback counts are reported.
- **Evidence:** In the MATH screen, Gemini 3.1 Flash Lite wrote 4 answers without a box. 3 used "Final Answer:" and were correct; the fallback recovers them (Gemini 88% → 94%). No other model needed it. The 4th ends "The solutions are $3, -1/3$.", which is correct, but there's no marker of any kind. It stays wrong: adding a pattern for that one sentence would be tuning the extractor to a single response. (An earlier estimate of "~96%" assumed all 4 would be recovered; that was wrong.)
- **Alternatives:** Box-only (strict format-following); let math-verify search the whole response (it may pick up intermediate numbers).
- **If wrong:** The fallback could grab a non-final value if a model writes "Final Answer:" mid-reasoning and then changes its mind. Taking the *last* occurrence limits this. A model that ignores *both* formats is still penalized, which partly measures instruction-following rather than math. That's acceptable, because a real router would face the same parsing problem.

### S2-7 MATH saturation section = the cached 50-problem screen, completed
- **Choice:** The MATH section uses only the 50-problem screen (no new problems or models, as I decided). The 15 calls that failed on rate limits (gpt-oss-20b 6, Luna 8, Qwen 1) were re-run so every cheap/mid model is compared on the same 50 problems. The two frontier models have the first 20 by design. The report includes accuracy on those shared 20 for every model.
- **If wrong:** 50 problems is a small sample: ±3–7 points at accuracies of 94–100%. That's enough to show "saturated," but not to rank the top models against each other.

### S2-5 Reasoning effort: defaults, plus "low" and "none" variants as separate rungs (updated 2026-12-16)
- **Choice:** Each model entry either sends no reasoning setting (its provider's default) or sends `reasoning: {effort: X}`. Effort variants are separate entries in the model registry (e.g. `gpt-6-luna@low`) with the same price. `reasoning_effort` is part of the cache key. Variants screened: Luna, DeepSeek Flash and Haiku 5.5 at `low` and `none`, the lowest two levels all three support per OpenRouter's model metadata. (`minimal` isn't supported by Luna or DeepSeek.) Provider defaults: Luna = medium, DeepSeek = high, Haiku = medium.
- **Check that the setting takes effect** (40 AIME problems, mean reasoning tokens per call):

| model | default | low | none |
|---|---|---|---|
| gpt-6-luna | 1,543 | 780 | 0 |
| deepseek-flash | 5,691 | 2,636 | 0 |
| haiku-5.5 | 1,809 | 649 (only 11/40 calls reasoned at all) | 0 |

  Reasoning tokens fall at every step for all three models, and `none` returns no reasoning tokens and no reasoning text on any call. Visible output also shrinks, so `none` isn't just moving the thinking into the answer. Haiku's `low` behaves like a native effort level, not the "20% of max_tokens = 6,400-token budget" formula in OpenRouter's docs. So the parameter is honored for all three.
- **Alternatives:** Defaults only (the original S2-5 choice, which left no cheap rung that fails often); explicit thinking-token budgets (only Anthropic supports these precisely).
- **If wrong:** A provider could change what "low" means without notice, shifting a rung's accuracy and cost. Mean reasoning tokens per rung should be re-checked on the full run. Without reasoning, models are more likely to answer from memory (see S2-12), so `none` rungs need the by-era check.

### S2-8 AIME screen: 40 problems stratified by era x problem-number band
- **Choice (my change, 2026-12-16):** 9 cells (pre-2000 / 2000–2019 / 2020+ × problems 1–5 / 6–10 / 11–15), 4–5 problems each, seed 42. The list is interleaved across cells, so the first 10 and 20 (which Opus and Terra/Sol get) are balanced too. The report breaks accuracy down by era and by band.
- **Models:** llama-8b, gpt-oss-20b, deepseek-flash, haiku-5.5, gpt-6-luna, gemini-lite on all 40; gpt-6.1-terra and gpt-6.2-sol on the first 20; opus-5.5 on the first 10. qwen3.5-9b is dropped (45% cut-off rate on MATH; dominated by gpt-oss-20b).
- **Excluded from the final evaluation (I decided, 2026-12-16):** The 40 screen problems are marked `split = 'screen'` in `aime_problems` and left out of the evaluation, which uses the rest (`split = 'eval'`: 948, then **951** after restoring 3 figure problems). The 40 ids are **frozen** in config (`screen_ids`), so restoring problems can't change the screen set (re-drawing would have, because the restored problems fall in screen cells). That removes the selection bias of choosing the ladder on the same problems it's evaluated on. The draw lives in `data_aime.py`; after moving it there, the same 40 ids come out in the same order.
- **If wrong:** 4–5 problems per cell is far too few to estimate per-cell accuracy. The by-era table is only a smoke test for "old problems look much easier." The real contamination check happens on the full run. Equal-per-era sampling over-weights 2020+ relative to the full dataset (13 of 40 vs 201 of 988), which is deliberate here.

### S2-9 max_tokens 32,000 for AIME (prompt v2)
- **Choice:** Same prompt wording as v1, but max_tokens doubled to 32,000, because AIME needs longer reasoning. As a new prompt version, the MATH (v1, 16k) cache is untouched.
- **Alternatives:** Keep 16k (cheaper, more truncation); 64k (fewer cut-offs, much higher worst-case cost per call).
- **If wrong:** Too low a limit turns "would have solved it with more room" into "wrong." Cut-off rates are reported per model. If a ladder model is cut off often, reconsider before the full run.

### S2-10 Per-model output cap where the host allows less than the prompt's max_tokens
- **Choice:** llama-3.1-8b gets `max_tokens_cap: 16000` (DeepInfra's limit is 16,384). With 32k, OpenRouter rejected all 40 AIME requests (no charge). Every other model gets the full 32k under prompt v2.
- **Alternatives:** A different Llama host with a higher limit (breaks provider pinning, S1-7); drop Llama from the AIME screen.
- **Cache key (fixed 2026-12-16, I decided):** `max_tokens` is now part of the cache key: (openrouter_id, reasoning_effort, max_tokens, problem_id, prompt_version). Every response records the limit actually sent. Existing responses were migrated with their exact values (v1 = 16,000; v2 = 32,000, except Llama = 16,000). A backup of the pre-migration database is at `data/router.backup-2026-12-16.db`; all 680 rows and $1.2621 of recorded spend carried over.
- **If wrong:** For Llama it shouldn't matter: it doesn't reason, and on MATH its longest useful answers were far below 16k. (The 4 it hit the cap on were runaway repetition.) Llama is screen-only anyway (see S2-11).

### S2-11 Llama 3.1 8B is screen-only, not a routing option (I decided, 2026-12-16)
- **Choice:** Llama stays in the screen tables for the write-up but is excluded from the routing lineup.
- **Why:** On AIME it got 6/40 (15%), all on pre-2020 problems, with short outputs (400–900 tokens), and 0/13 on 2020+. That pattern looks like recalling memorized answers, not solving. A router that learned "send old famous problems to Llama" would be learning contamination.
- **If wrong:** Without Llama, the cheapest rung is a reasoning model. If the effort screen shows that a low-effort setting is both cheap and fails 30–60%, it fills the role Llama was meant to play.

### S2-12 Without reasoning, some models appear to recall AIME answers rather than solve them
- **Evidence (AIME effort screen, 40 problems):**
  - `gpt-6-luna@none` got 12/40, **all pre-2020** (0/13 on 2020+). Its correct answers average 281 output tokens vs 457 for wrong ones. That's the same pattern that got Llama dropped (S2-11).
  - `haiku-5.5@low` twice wrote, in effect, "my derivation gives X, but the known answer is 167 / 52, I'll trust the known answer". It's explicitly recalling the AIME answer key. (Both were graded wrong because it bolded the answer instead of boxing it, so they don't inflate its score.)
- **If wrong:** A rung whose correct answers are mostly recall would teach the router "old famous problem -> cheap model", which is contamination, not routing skill. Any `none` rung kept in the lineup must be reported by era. The 951-problem eval set has 188 problems from 2020+, enough for a separate check.

### S2-13 Final lineup, fixed before the full run (I decided, 2026-12-16)
- **Ladder:** haiku-5.5@none → gpt-6-luna (default) → deepseek-flash@low. **Reference:** gpt-6.2-sol (not a rung).
- **Why these:** They're on the cost–accuracy frontier of the AIME effort screen (85% / 95% / 100% at $0.54 / $0.97 / $1.30 per 1k problems). luna@none (cheaper, but its correct answers look recalled; S2-12) and Llama (S2-11) are excluded. haiku@low was technically on the frontier, but only 1 problem in 40 better than haiku@none.
- **Rule:** No re-picking rungs after seeing eval results. Eval problems are disjoint from the screen problems (S2-8).
- **Framing:** The router's savings are measured against always deepseek@low (top rung). Savings against Sol are a separate "cheap models vs frontier" finding and never presented as router savings.
- **If wrong:** The cheapest rung misses only ~15% on the screen, below the 30–60% target, and the price spread between the bottom and top rungs is only ~2.4×. That caps how much the router can save against the top rung. That's a real limitation to state, not something to fix by re-picking after the fact.

### S2-14 Haiku@none often ends with a bold number instead of `\boxed{}` (DECIDED 2026-12-16: I kept the grader)
- **What happened:** On the full run, 21 of 951 haiku@none answers have no `\boxed{}` and no "Final Answer:" line, plus 1 with an empty `\boxed{}`. Most end with `**660**`. Under the current grader they count as wrong. A "final bold integer" rule would flip **9** to correct (80.8% → 81.7%). The other 13 are wrong anyway or have no bold number. Luna has 1 no-answer; deepseek@low and Sol have 0.
- **Current choice:** Leave the grader alone. The prompt asks for `\boxed{}`, and the rule is applied identically to every model. Changing the extractor after seeing eval results is the same kind of after-the-fact tuning that S2-6 avoided.
- **Alternative:** Add a "last bold integer" fallback after "Final Answer:", apply it to every model, and regrade from the cache (free).
- **Decision:** Keep the grader as it is. The effect is stated in README Limitations with the numbers.
- **If wrong:** Keeping the rule makes Haiku look slightly worse, so the router sends about 1% more traffic up a rung than it needs to. Adding the rule is only defensible if decided on its own merits, not because it helps Haiku.

### S2-15 Full run is complete; one crash in the progress print was fixed
- The collector's progress line read the shared SQLite connection without the lock, and it crashed late in the Sol pass. Worker writes were unaffected: all 951 × 4 rows are present and graded. Fixed in `collect.py` by taking the lock for that read.
- Haiku@none says "the known answer" in 316 of 951 responses, in every era (63 pre-2000, 195 2000–2019, 58 2020+). It is right on 66% of those and 88% of the rest. So citing a known answer looks more like a guess when stuck than reliable recall. It is still evidence that old and new AIME problems are in its training data (adds to S2-12). Goes in the README contamination section. 2026 (30 problems) is reported there separately with a CI, not as an era result (I decided, 2026-12-16).


## Stage 3: Features + training

### S3-1 Embedding model: BAAI/bge-small-en-v1.5 (pinned revision)
- **Chosen:** bge-small-en-v1.5 (384 dims, 512-token window, MIT), run locally on CPU, unit-length vectors, no query prefix. Revision `5c38ec7…` is pinned in config.
- **Alternatives:** all-MiniLM-L6-v2 (more popular, but only a 256-token window); a bigger model (bge-base/large, 768–1024 dims, slower, and more features for ~760 training rows to fit); a math-specific embedder.
- **Truncation:** 2 of 991 problems exceed 512 tokens even with the figure code removed, so their last few sentences aren't embedded.
- **If wrong:** A general-English embedder may not capture what makes a math problem hard. The Haiku ablation in S3-9 suggests that's happening: the embedding adds nothing over problem length.

### S3-2 `[asy]` figure code is replaced with the word "[figure]" before embedding
- **Facts:** 40 of 951 eval problems (4%) contain an `[asy]...[/asy]` Asymptote block (26 from 2000–2019, 10 from 2020+, 4 pre-2000). Blocks are up to ~2,000 characters of drawing code; the median problem is ~300 characters. No other figure markup appears.
- **Chosen:** Swap each block for `[figure]` in the text the embedder sees, and add a `has_figure` 0/1 feature. The models themselves were sent the full text, code included.
- **Alternatives:** (a) embed the raw text: the drawing code would dominate the vector and push some problems past 512 tokens. (b) Drop the figure silently: loses the useful "this is a geometry-with-figure problem" signal. (c) Embed the code separately: little to learn from 40 problems.
- **If wrong:** Information in the figure (lengths, labels) that changes difficulty is invisible to the router. With 4% of problems affected, the impact is small either way.

### S3-3 Cheap features: log length, number of `$...$` math spans, has_figure
- **Chosen:** Three features computed from the problem text only. All of them pass `check_router_features`.
- **Alternatives:** Counting numbers, keywords ("probability", "triangle") or LaTeX commands; or none.
- **If wrong:** Too few hand features would leave signal unused. In practice they carry most of what the router learns for Haiku (S3-9).

### S3-4 No class weighting; C is chosen by inner-CV log loss
- **Chosen:** Plain logistic regression (no `class_weight`). The inner CV picks C by log loss, which rewards good probabilities, not just good ranking.
- **Why:** The routing rule compares P(correct) to a threshold t, so the probabilities must mean what they say. Class weighting would shift every prediction toward 50%, systematically underestimating P(correct) and sending too much traffic up the ladder. Out-of-fold mean P(correct) matches actual accuracy for all three rungs (0.809/0.808, 0.949/0.948, 0.972/0.972).
- **Alternatives:** `class_weight="balanced"` (better at finding the rare failures, worse calibration); choosing C by AUC (could pick a C whose probabilities are badly scaled).
- **If wrong:** With so few failures, an unweighted model can shrink to "predict the base rate for everyone". That's what happens for Luna and DeepSeek (S3-9). It's an honest "no signal" outcome, not one created by the missing weights: their AUCs are near 0.5, and class weighting can't create ranking signal.

### S3-5 Nested CV: 5 outer folds, 5 inner folds, scaler inside the pipeline
- **Chosen:** Outer 5-fold split by problem gives out-of-fold P(correct) for every problem. In each outer training fold, `GridSearchCV` runs an inner 5-fold CV over 11 values of C (0.0001–10), then refits on the whole outer training fold. `StandardScaler` is in the Pipeline, so it's re-fit on every inner and outer training split. Nothing is chosen using the full data.
- **Leakage check:** Retraining Haiku's classifier on shuffled labels (3 times) gives AUC 0.49, 0.44, 0.48, so no leakage. Below 0.5 is a known effect when out-of-fold predictions carry only the base rate.
- **If wrong:** Leakage would inflate AUC and make the router look smarter than it is.

### S3-6 The difficulty-metadata baseline is trained in train.py, on the same folds
- **Chosen:** A second classifier per rung sees only `problem_number` (numeric) and era (one-hot). Same nested CV and same folds; output goes to `p_meta_<rung>`. It skips `check_router_features` on purpose and is marked as a baseline.
- **Alternatives:** Train it in evaluate.py; or use a lookup table (accuracy per number × era cell, no model).
- **If wrong:** Different folds for the two would make the comparison noisier. Treating problem_number as a straight line assumes difficulty rises smoothly from 1 to 15, which is roughly true for AIME but not exactly.

### S3-7 One fold assignment for all rungs, stratified by the number of rungs wrong
- **Chosen:** `StratifiedKFold` (seed 42) on the number of ladder rungs that got the problem wrong, capped at 2+ (only 1 problem has all 3 wrong). Each fold gets ~5 DeepSeek failures and ~10 Luna failures.
- **Alternatives:** Plain random folds (a fold could get 1–2 DeepSeek failures); a separate stratification per rung (then a problem's 3 predictions could come from classifiers trained on different problems).
- **If wrong:** Stratification uses the labels, but only to balance folds; it doesn't leak them into any prediction.

### S3-8 AUC confidence intervals: 2,000 bootstrap resamples of out-of-fold predictions
- **Chosen:** Resample the 951 problems with replacement and take the 2.5–97.5 percentile CI. Router and metadata AUCs use the same resample, so their difference gets its own paired CI.
- **Limitation:** This covers which problems happened to be tested, not the variation from retraining (a different fold split or seed). The true uncertainty is somewhat larger.
- **Alternatives:** DeLong's analytic CI; repeated cross-validation over many fold seeds (more honest, ~5× slower).

### S3-9 Results: which routing decisions are learnable (facts to interpret)
| rung | failures | router AUC [95% CI] | metadata AUC [95% CI] | router − metadata [95% CI] | Brier skill (router) |
|---|---|---|---|---|---|
| haiku@none | 183 | 0.673 [0.631, 0.716] | 0.752 [0.710, 0.788] | [−0.131, −0.026] | 0.055 |
| luna | 49 | 0.584 [0.509, 0.657] | 0.550 [0.465, 0.627] | [−0.074, 0.143] | 0.002 |
| deepseek@low | 27 | 0.537 [0.439, 0.645] | 0.565 [0.446, 0.678] | [−0.167, 0.123] | 0.002 |

- Haiku: learnable, but the difficulty metadata (problem number + era) is significantly better than the text router.
- Luna and DeepSeek: AUC CIs include or nearly reach 0.5, and Brier skill is ~0. Their predictions are close to the base rate for every problem.
- Inner CV mostly chose tiny C (0.0001–0.003) for the text router, i.e. heavy shrinkage.
- Quick ablation for Haiku (scratch check, not part of the pipeline): the 3 cheap features alone give AUC 0.69; the embedding alone gives 0.66; both together give 0.67.
- Same ablation for Luna (scratch check, 2026-12-17, same nested CV and folds; the "both" rows reproduce the recorded AUCs exactly): cheap features alone 0.46 [0.38, 0.53], embedding alone 0.59 [0.51, 0.66], both 0.58 [0.51, 0.66]. For Luna, the opposite of Haiku: the embedding carries the little signal there is and problem length carries none. The README says so.
- **Caution:** Any further feature iteration (a different embedder, PCA, etc.) would be chosen by looking at these same 951 problems. There's no separate test set, so each round makes the reported AUC a little optimistic.

### S3-10 Cascade router: added AFTER seeing the Stage 3 results (I decided, 2026-12-16)
- **Timing, stated plainly:** This second router was designed after S3-9 showed the text router barely beats the problem-number baseline. I fixed its features before any cascade result was computed, and none were chosen by looking at the data. Still, adding a second router after seeing the first one's results is a choice made with the results in view, and the README says so.
- **Design:** Always call haiku@none. A classifier for Haiku sees features of Haiku's *response* and predicts P(Haiku is correct). If that's ≥ t, accept Haiku's answer; otherwise call Luna. Luna gets the same treatment with its own classifier; if Luna is rejected too, call deepseek@low and accept its answer.
- **Response features (fixed in advance):** answer extracted (y/n); extracted answer is an integer 0–999 (y/n; after trimming whitespace and `$`, 1–3 digits, so `58^\circ` or `m+n=5` count as no); hit the cut-off (y/n); log(1 + output tokens); log(1 + reasoning tokens) for Luna only (haiku@none never reasons).
- **Training:** Same folds, same nested CV, no class weighting, C chosen by log loss. Each rung's classifier is trained on every eval problem, but at run time it's only applied to problems that reached that rung. For Luna, that means mostly problems Haiku looked unsure on, which may be a somewhat different mix than it was trained on.
- **Cost:** Every call actually made counts: Haiku always; plus Luna if escalated; plus deepseek@low if escalated twice. A problem that goes all the way up costs more than always deepseek@low.
- **Threshold:** The same t is used at both rungs (same rule shape as the text router). Sweeping separate thresholds per rung would give more points, but choosing the best pair on the same data would be optimistic.
- **Results (out-of-fold AUC, 95% CI):** Haiku cascade 0.856 [0.828, 0.884] vs metadata 0.752; Luna cascade 0.727 [0.649, 0.803] vs metadata 0.550. For both, the paired difference vs metadata is above 0.
- **C at the edge of the grid:** Haiku's cascade picked C = 10, the largest value tried, in 4 of 5 folds. With only 4 features, regularization barely matters, so the grid wasn't widened (that would be tuning after seeing results).
- **If wrong:** The cascade looks good partly because a response that never produces a clean integer is an obvious failure. That's a real, usable signal, not a leak: the router has the response before deciding. The leak to avoid would be grading information (correctness itself), which is never a feature.

### S3-11 Exploratory only: "known answer" as an extra cascade feature
- Reported in its own labeled row (`EXPLORATORY cascade+known_answer`); it never enters `router_table` or any curve.
- Haiku: AUC 0.856 → 0.870 (CIs overlap). Luna: no change, because Luna's responses never contain the phrase.

## Stage 4: Evaluation

### S4-1 Headline operating point: cheapest threshold within 1 point of always deepseek@low
- **Chosen:** For each router, take the cheapest threshold whose accuracy is ≥ (deepseek@low accuracy − 1 point) on the problems used to choose it (`evaluation.accuracy_tolerance` in config). Ties go to the more accurate threshold. If no threshold gets that close, take the most accurate one.
- **On the held-out folds the 1-point target isn't guaranteed:** the text router lands at −1.26 points [−2.31, −0.21], metadata at −1.16, cascade at −0.95. The README reports the actual difference.
- **Alternatives:** Match accuracy exactly (0 points): too few thresholds qualify, so the result is noisy. Report savings across a range of accuracy targets instead of one point.
- **If wrong:** Savings depend heavily on the tolerance. At 0 points, the text and metadata routers would save very little.

### S4-2 Thresholds are chosen on the other 4 folds ("cross-fitted")
- **Chosen:** For each fold, the threshold is picked on the other 4 folds and applied to that fold. So a problem's routing decision never depends on its own grade. Chosen thresholds are in `results/thresholds_per_fold.md`.
- **Also reported, labeled optimistic:** the threshold chosen on all 951 problems (`headline_in_sample_optimistic.md`).
- **If wrong:** Choosing t on all problems tunes it to this sample's noise and overstates savings. With the cross-fitted version, the accuracy constraint can be missed on new data (S4-1); that is the honest outcome.

### S4-3 Random routing = the expected value between neighbouring rungs
- **Chosen:** At a given cost, random routing's accuracy is read off the straight line between the two rungs whose costs bracket it (the average of routing at random, with no sampling noise). `accuracy_minus_random` = router accuracy − that value, with a bootstrap CI.
- **Edge:** Above the top rung's cost there's no random mix, so the comparison uses the top rung's accuracy. That's why the cascade's `accuracy_minus_random` equals its `accuracy_minus_top`.
- **Alternatives:** Simulate random assignment many times (same mean, plus noise); or mix only haiku and deepseek, skipping Luna. That would be a weaker baseline, because Luna sits above the haiku–deepseek line.

### S4-4 Bootstrap CIs: problems resampled 2,000 times, paired, thresholds fixed
- Every resample uses the same problems for the router, the top rung, the oracle and the rungs (the seed restarts for each router). Thresholds and classifiers are not re-fit inside the bootstrap, so the CIs leave out the noise from choosing t and from training. The true uncertainty is somewhat larger.

### S4-5 Calibration plot: 10 equal-count bins
- Predictions bunch near each rung's base rate (e.g. Luna's text router is almost always 0.92–0.97), so equal-width bins would leave most bins empty. Equal-count bins (`pd.qcut`) keep ~95 problems per bin; tied predictions merge bins.

### S4-6 Failure analysis definition
- "Routed cheap" = the final answer came from a rung below deepseek@low. "Cheap and wrong" counts those answers that were wrong. `top_also_wrong` counts the ones deepseek@low would have missed too, so routing didn't cost anything there. For the cascade, "routed cheap" includes problems where Luna answered after Haiku was paid for and rejected.

### S4-7 Accuracy CIs use the Wilson interval; 2026 has 28 eval problems, not 30
- Wilson rather than ±2 SE, because many accuracies are near 100% and groups are small. 2026: one problem (2026-II-7) is in the screen set and one (2026-I-15) was dropped by the figure rule, so 28 remain. All seven 2026 rows (four models, three routers) are in `results/accuracy_2026.md`.

### S4-8 Result tables go in `results/` (tracked in git), not `data/`
- `data/` is git-ignored (it holds the cache). Every table is written twice: as CSV (exact) and as Markdown (rounded, for the README). The full threshold sweep is CSV only.

### S4-9 Facts from the run (to interpret)
- **Headline vs always deepseek@low ($1.338 per 1k, 97.16%; oracle $0.773 per 1k):**

| router | accuracy − top [95% CI] | savings vs top [95% CI] | gap closed [95% CI] | accuracy − random at same cost [95% CI] | share haiku / luna / deepseek |
|---|---|---|---|---|---|
| text | −1.26 [−2.31, −0.21] pts | 17.7% [13.6, 21.8] | 41.9% [32.7, 51.6] | +0.13 [−0.81, +1.22] pts | 0.7% / 57.7% / 41.5% |
| metadata | −1.16 [−2.21, −0.21] pts | 8.0% [5.7, 10.8] | 19.0% [13.6, 25.1] | −0.53 [−1.45, +0.36] pts | 10.3% / 32.7% / 57.0% |
| cascade | −0.95 [−2.31, +0.42] pts | −38.7% [−46.8, −30.5] | −91.7% [−118.7, −68.8] | −0.95 [−2.31, +0.42] pts | 41.3% / 40.6% / 18.1% |

- Optimistic version (t chosen on all problems): text 14.3% savings, metadata 10.7%, cascade −30.1%.
- The text router sends almost nothing to Haiku. Its operating point splits problems between Luna and DeepSeek using Luna's text classifier (AUC 0.58).
- Between $0.54 and $0.80 per 1k, the cascade's curve is above random routing, by up to 1.8 points. The text router is above random by at most 0.8 points, and metadata by at most 0.5. At the headline accuracy, it costs more than always deepseek@low, because the problems Haiku misses are also the expensive ones for Luna and DeepSeek. Mean $ per 1k when Haiku is wrong vs right: Luna 1.83 vs 0.74, DeepSeek 2.90 vs 0.97. Mean reasoning tokens on the same split (checked 2026-12-17): Luna 3,129 vs 1,123 (2.8×), DeepSeek 6,369 vs 1,860 (3.4×). The extra cost is longer reasoning, not higher prices.


## Stage 5: Write-up

### S5-1 "Accuracy vs random at fixed budgets" table: how each curve is read
- **Chosen:** Budgets $0.60–$1.30 per 1k problems in steps of $0.10 (evenly spaced between always-haiku at $0.54 and always-deepseek@low at $1.34; listed in config). At each budget, take the highest threshold whose cost stays within the budget, and compare its accuracy with random routing at that point's actual cost. The CI is the same paired bootstrap as the headline.
- **Why it isn't tuning:** The point is picked by cost alone, never by accuracy. Higher t means more escalation and more cost, so this is simply "as far up the ladder as the budget allows".
- **Alternatives:** The most accurate point under each budget (that picks by accuracy on the same data, which is optimistic); interpolating between sweep points; cross-fitting the budget point too (cost per problem is nearly the same across folds, so it would change little).
- **Limitation:** The thresholds come from the full sweep, not cross-fitted. Only the 1-point operating point is cross-fitted.

### S5-2 Metadata router recomputed problem by problem
- A separate loop that shares no code with `evaluate.py` gives the same accuracy, cost and traffic split at 5 thresholds (0.80, 0.90, 0.95, 0.9503, 0.97).
- **Fact for interpretation:** Cost per problem rises with problem number for every rung. On problems 1–5, Luna costs $0.50 per 1k against Haiku's $0.41, a $0.09 difference. Averaged over all problems the difference is $0.41. On problems 11–15 it's $1.54 against $0.66. Accuracy on problems 1–5: Haiku 94.1%, Luna 96.6%, DeepSeek 98.8%.

### S5-3 README structure
- Results opens with the cost–accuracy chart, then the budget table, then the 1-point operating point (labeled as one point on the curves), then the contamination check, the separate Sol finding, calibration/failures, and MATH saturation.
- The README says the cascade was added after seeing the text router's results (Method, and again in Limitations).
- The Summary and the 7 interpretation paragraphs follow two rules: every number matches `results/` (or the REVIEW entry it cites), and an interval that includes zero is reported as "no better than" / "no worse than". See S5-5.
- The two README tables (`results/versus_random_at_budgets_wide.md` and `results/headline_readme.md`) sit between `<!-- BEGIN results/<name>.md -->` / `<!-- END ... -->` markers. `src.evaluate` rewrites them on every run (`update_readme_tables`) and stops with an error if a marker is missing, so they can't go stale. Text outside the markers, including numbers quoted in prose, is not updated.

### S5-4 Published cache (v1.0 release attachment)
- **Chosen:** Attach `math-router-cache-v1.0.tar.gz` (8.4 MB; 28 MB unpacked) to the v1.0 GitHub release, with a `.sha256` file. It holds a fresh copy of `data/router.db` (made with SQLite's backup API, then `VACUUM`, so deleted rows left in free pages aren't shipped; integrity check ok, row counts match), the three screen CSVs and `DATA_LICENSE.txt`. The old `router.backup-2026-12-16.db` is not included.
- **Secrets check (2026-12-17):** Every file in `data/` and the release copy were scanned byte by byte for the `.env` key value, `sk-…` key shapes, `Authorization`/`Bearer`, `api_key`/`x-api-key` and OpenRouter's optional headers: 0 hits. The `responses` table stores only fields parsed from the response body (`parse_response` in `collect.py`). The request headers, including the key, are never written.
- **Reproduction check:** In a fresh copy of the repo with no `.env`, no key in the environment and networking switched off (`unshare -n`), the README steps (verify checksum → unpack → `python -m src.evaluate`) give byte-identical `results/`, figures and README. `--data-dir` gives the same. `src.embed` and `src.train` also run offline and reproduce `router_table` exactly.
- **`evaluate` opens the cache read-only** (`mode=ro`), so a run can't modify a downloaded cache.
- **License:** The archive contains problem text from CC BY-NC-SA 4.0 sources (MathArena AIME 2025/2026), so `DATA_LICENSE.txt` restricts the archive to non-commercial use.
- **If wrong:** If the checksum in the README and the uploaded file ever disagree (for example, after rebuilding the archive), the verify step fails for everyone. Rebuild means: new tarball, new SHA256 in README, new release asset.

### S5-5 Sources for the numbers in the results discussion, and corrections made while checking them
- **Sources:** Most numbers come from `results/*.csv`. A few aren't in any results table, and the README points to where each one is recorded: classifier AUCs (`classifier_report` table, S3-9/S3-10), the Luna ablation (S3-9), reasoning tokens when Haiku is wrong (S4), and cost and accuracy on problems 1–5 vs 11–15 (S5-2). A script recomputed every cited number from these sources before commit.
- **Corrections made while checking:** draft figures that the recomputation changed.
  - The cost spread is 2.5×, not 2.4×: always deepseek@low $1.338 vs always Haiku $0.538 per 1k, a ratio of 2.49.
  - deepseek@low trails Sol by 1.4 points (97.16% vs 98.53%), not 1.3.
  - Haiku's accuracy is given as 80.8%, not rounded to 81%.
  - "Problem length carries the signal and the embedding adds nothing" holds for Haiku, but not for the Luna classifier that decides the text router's split. For Luna the cheap features alone score 0.46 and the embedding alone 0.59 (S3-9). The README follows the data.
- **Point estimates without a CI:** the Sol vs deepseek@low gap (1.4 points) and the problems 1–5 accuracy gap (96.6% vs 94.1%) are differences of means. No CI was computed for them, so the text states them as differences and never calls them significant.
