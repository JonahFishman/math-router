"""Stage 4: evaluate the routers against the baselines. No API calls: everything comes
from router_table (made by src.train) and the cached responses.

Run:  python -m src.evaluate                      # uses data/ (the default)
      python -m src.evaluate --data-dir PATH      # uses a downloaded cache somewhere else
The cache is opened read-only, so this script can never change it.

Read this file top to bottom; each numbered section is one idea.

  1. Load the per-problem table.
  2. The three routers. Each turns a threshold t into one routing decision per problem.
       text      : cheapest rung whose text-based P(correct) >= t, else the top rung
       metadata  : same rule, but P(correct) comes from problem number + era ("cheating" baseline)
       cascade   : always call Haiku; accept its answer if P(correct | Haiku's response) >= t,
                   else call Luna and do the same, else call deepseek@low. Pays for every call.
  3. Baselines: each rung alone, the oracle, random routing, and Sol (a reference, not a rung).
  4. Sweep t to draw each router's cost vs accuracy curve.
  5. Headline operating point: pick t on the OTHER folds, apply it to each held-out fold.
  6. Headline metrics with bootstrap 95% CIs: savings vs always deepseek@low and
     % of the deepseek@low -> oracle cost gap closed.
  7. Contamination check: everything by era, 2026 on its own, "known answer" citations.
  8. Separate finding: the ladder and routers vs always Sol (NOT the router's savings).
  9. Calibration (reliability) and failure analysis.
 10. MATH saturation table (from the cached MATH screen).
 11. Figures.

Money units: every "cost" column is dollars per problem; tables show $ per 1,000 problems.
Outputs: figures/*.png and results/*.csv + results/*.md. Also rewrites the two README
tables that sit between BEGIN/END marker comments (see update_readme_tables).
"""
import argparse
import math
import sqlite3
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # draw to files, no window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.collect import effort_of, max_tokens_for
from src.config import PROJECT_ROOT, load_config
from src.train import KNOWN_ANSWER_RE

ERA_ORDER = ["pre-2000", "2000-2019", "2020+"]
ROUTERS = ["text", "metadata", "cascade"]


# ---------------------------------------------------------------------------
# 1. Load
# ---------------------------------------------------------------------------

def load_router_table(conn: sqlite3.Connection) -> pd.DataFrame:
    """One row per eval problem: correct_/cost_ per model, p_/p_meta_/pc_ predictions, metadata, fold."""
    return pd.read_sql("SELECT * FROM router_table", conn).set_index("problem_id")


def ladder_names(cfg: dict) -> list[str]:
    """Short rung names, cheapest first, e.g. ['haiku', 'luna', 'deepseek']."""
    return [cfg["lineup"]["short_names"][m] for m in cfg["lineup"]["ladder"]]


# ---------------------------------------------------------------------------
# 2. The routers: threshold t -> per-problem (final rung, cost, correct)
# ---------------------------------------------------------------------------

def outcome_from_choice(table: pd.DataFrame, choice: pd.Series) -> pd.DataFrame:
    """Given which rung answers each problem, look up that rung's cost and correctness.

    Used by the text and metadata routers, which call exactly one model per problem.
    """
    cost = pd.Series(0.0, index=table.index)
    correct = pd.Series(0, index=table.index)
    for rung in choice.unique():
        rows = choice == rung  # True for the problems sent to this rung
        cost[rows] = table.loc[rows, f"cost_{rung}"]
        correct[rows] = table.loc[rows, f"correct_{rung}"]
    return pd.DataFrame({"final": choice, "cost": cost, "correct": correct})


def route_before_calling(table: pd.DataFrame, ladder: list[str], t: float, prefix: str) -> pd.DataFrame:
    """Text / metadata router: pick the cheapest rung whose predicted P(correct) >= t.

    prefix is "p_" (text router) or "p_meta_" (metadata baseline).
    If no rung clears t, the problem goes to the top rung. The top rung's own prediction
    never matters: it gets the problem either way.
    """
    choice = pd.Series(ladder[-1], index=table.index)
    # Walk from the second-most-expensive rung down to the cheapest, so a cheaper rung
    # that also clears t overwrites a more expensive one.
    for rung in reversed(ladder[:-1]):
        choice[table[f"{prefix}{rung}"] >= t] = rung
    return outcome_from_choice(table, choice)


def route_cascade(table: pd.DataFrame, ladder: list[str], t: float) -> pd.DataFrame:
    """Cascade: call rungs in order, stop at the first one whose response looks right.  DECISION: S3-10

    pc_<rung> = P(this rung's answer is correct | features of its response).
    Cost = every call made: Haiku always, Luna if Haiku was rejected, DeepSeek if both were.
    """
    final = pd.Series(ladder[-1], index=table.index)
    cost = pd.Series(0.0, index=table.index)
    still_going = pd.Series(True, index=table.index)  # problems not yet answered
    for rung in ladder[:-1]:
        cost[still_going] += table.loc[still_going, f"cost_{rung}"]  # we paid for this call
        accept = still_going & (table[f"pc_{rung}"] >= t)
        final[accept] = rung
        still_going &= ~accept  # accepted problems stop here
    cost[still_going] += table.loc[still_going, f"cost_{ladder[-1]}"]  # the top rung's call

    correct = pd.Series(0, index=table.index)
    for rung in ladder:
        rows = final == rung
        correct[rows] = table.loc[rows, f"correct_{rung}"]
    return pd.DataFrame({"final": final, "cost": cost, "correct": correct})


def route(router: str, table: pd.DataFrame, ladder: list[str], t: float) -> pd.DataFrame:
    """Dispatch to one of the three routers."""
    if router == "text":
        return route_before_calling(table, ladder, t, "p_")
    if router == "metadata":
        return route_before_calling(table, ladder, t, "p_meta_")
    if router == "cascade":
        return route_cascade(table, ladder, t)
    raise ValueError(router)


def thresholds_for(router: str, table: pd.DataFrame, ladder: list[str]) -> list[float]:
    """Every threshold where the router's decisions can change, plus the two extremes.

    Decisions only change when t crosses one of the predicted probabilities, so testing
    exactly those values (and 0 and just above 1) traces the whole curve.
    """
    prefix = {"text": "p_", "metadata": "p_meta_", "cascade": "pc_"}[router]
    values = set()
    for rung in ladder[:-1]:
        values.update(table[f"{prefix}{rung}"].tolist())
    return sorted(values | {0.0, 1.0 + 1e-9})


# ---------------------------------------------------------------------------
# 3. Baselines
# ---------------------------------------------------------------------------

def oracle_outcome(table: pd.DataFrame, ladder: list[str]) -> pd.DataFrame:
    """Oracle: the cheapest rung that actually got it right (the cheapest rung if none did).

    Not achievable (it knows the answers); it's the floor on cost for the ladder.
    """
    choice = pd.Series(ladder[0], index=table.index)
    for rung in reversed(ladder):  # most expensive first, so cheaper correct rungs overwrite
        choice[table[f"correct_{rung}"] == 1] = rung
    return outcome_from_choice(table, choice)


def single_model_points(table: pd.DataFrame, names: list[str]) -> pd.DataFrame:
    """Accuracy and $ per 1k problems if one model answered everything."""
    rows = [{"model": n, "accuracy": table[f"correct_{n}"].mean(),
             "usd_per_1k": 1000 * table[f"cost_{n}"].mean()} for n in names]
    return pd.DataFrame(rows).set_index("model")


# ---------------------------------------------------------------------------
# 4. Sweep thresholds -> curve
# ---------------------------------------------------------------------------

def sweep(router: str, table: pd.DataFrame, ladder: list[str]) -> pd.DataFrame:
    """Accuracy, cost and traffic share per rung at every threshold."""
    rows = []
    for t in thresholds_for(router, table, ladder):
        out = route(router, table, ladder, t)
        row = {"router": router, "threshold": t, "accuracy": out["correct"].mean(),
               "usd_per_1k": 1000 * out["cost"].mean()}
        for rung in ladder:
            row[f"share_{rung}"] = (out["final"] == rung).mean()  # fraction answered by this rung
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 5. Headline operating point, chosen without looking at the held-out fold
# ---------------------------------------------------------------------------

def best_threshold(router: str, table: pd.DataFrame, ladder: list[str], tolerance: float) -> float:
    """Cheapest threshold whose accuracy is within `tolerance` of always-top-rung on `table`.

    If no threshold gets that close, take the most accurate one.
    """
    top_accuracy = table[f"correct_{ladder[-1]}"].mean()
    curve = sweep(router, table, ladder)
    good_enough = curve[curve["accuracy"] >= top_accuracy - tolerance]
    if good_enough.empty:
        return float(curve.sort_values(["accuracy", "usd_per_1k"], ascending=[False, True]).iloc[0]["threshold"])
    # Cheapest first; among equal cost, the more accurate one.
    best = good_enough.sort_values(["usd_per_1k", "accuracy"], ascending=[True, False]).iloc[0]
    return float(best["threshold"])


def cross_fitted_outcome(router: str, table: pd.DataFrame, ladder: list[str], tolerance: float):
    """Per-problem outcome where each fold's threshold was chosen on the other 4 folds.  DECISION: S4-2

    Choosing the best t on all 951 problems and then reporting results on those same
    problems would be optimistic: t gets tuned to this exact sample's noise. Here a
    problem's routing decision never depends on its own result.
    """
    pieces, chosen = [], {}
    for fold in sorted(table["fold"].unique()):
        held_out = table["fold"] == fold
        t = best_threshold(router, table[~held_out], ladder, tolerance)
        chosen[int(fold)] = t
        pieces.append(route(router, table[held_out], ladder, t))
    # Put the 5 held-out pieces back together, in the table's original problem order.
    return pd.concat(pieces).loc[table.index], chosen


# ---------------------------------------------------------------------------
# 6. Headline metrics with bootstrap CIs
# ---------------------------------------------------------------------------

def headline_numbers(router_cost, router_correct, top_cost, top_correct, oracle_cost,
                     rung_costs, rung_correct) -> dict:
    """The headline metrics from per-problem numpy arrays (any subset or resample of problems).

    rung_costs / rung_correct have one column per ladder rung (cheapest first), used for the
    random-routing comparison.
    """
    gap = top_cost.mean() - oracle_cost.mean()
    # Random routing at the router's cost: the line between the rungs' (cost, accuracy) points.  DECISION: S4-3
    # .mean(axis=0) averages each column, giving one cost and one accuracy per rung.
    rung_cost_means, rung_acc_means = rung_costs.mean(axis=0), rung_correct.mean(axis=0)
    order = np.argsort(rung_cost_means)  # np.interp needs the x values in increasing order
    random_accuracy = np.interp(router_cost.mean(), rung_cost_means[order], rung_acc_means[order])
    return {
        "router_accuracy": router_correct.mean(),
        "top_accuracy": top_correct.mean(),
        "accuracy_minus_top": router_correct.mean() - top_correct.mean(),
        "router_usd_per_1k": 1000 * router_cost.mean(),
        "top_usd_per_1k": 1000 * top_cost.mean(),
        "oracle_usd_per_1k": 1000 * oracle_cost.mean(),
        # Savings: how much cheaper than always calling the top rung.
        "savings_vs_top": 1 - router_cost.mean() / top_cost.mean(),
        # Gap closed: 0% = costs as much as the top rung, 100% = as cheap as the oracle.
        "gap_closed": (top_cost.mean() - router_cost.mean()) / gap if gap > 0 else float("nan"),
        # Did the router learn anything? Positive = more accurate than random routing at the same cost.
        "accuracy_minus_random": router_correct.mean() - random_accuracy,
    }


def headline_arrays(outcome: pd.DataFrame, table: pd.DataFrame, oracle: pd.DataFrame, ladder: list[str]) -> dict:
    """The per-problem numpy arrays headline_numbers needs."""
    top = ladder[-1]
    return {
        "router_cost": outcome["cost"].to_numpy(), "router_correct": outcome["correct"].to_numpy(),
        "top_cost": table[f"cost_{top}"].to_numpy(), "top_correct": table[f"correct_{top}"].to_numpy(),
        "oracle_cost": oracle["cost"].to_numpy(),
        # One column per rung: shape (n_problems, n_rungs).
        "rung_costs": table[[f"cost_{r}" for r in ladder]].to_numpy(),
        "rung_correct": table[[f"correct_{r}" for r in ladder]].to_numpy(),
    }


def headline_with_ci(outcome: pd.DataFrame, table: pd.DataFrame, oracle: pd.DataFrame,
                     ladder: list[str], cfg: dict) -> dict:
    """Headline metrics plus 95% bootstrap CIs (resampling problems).  DECISION: S4-4

    Every resample uses the same problems for the router, the top rung, the oracle and the
    rungs (paired). Thresholds are held fixed, so this leaves out the noise from choosing t.
    """
    arrays = headline_arrays(outcome, table, oracle, ladder)
    point = headline_numbers(**arrays)

    rng = np.random.default_rng(cfg["seed"])  # same seed for every router -> same resamples
    n = len(table)
    samples = []
    for _ in range(cfg["evaluation"]["n_bootstrap"]):
        pick = rng.integers(0, n, size=n)  # n random row positions, repeats allowed
        # a[pick] picks those rows from each array (whole rows for the 2-D ones).
        samples.append(headline_numbers(**{k: a[pick] for k, a in arrays.items()}))
    samples = pd.DataFrame(samples)

    result = {}
    for key, value in point.items():
        result[key] = value
        # quantile(0.025) / (0.975): the values that 2.5% / 97.5% of resamples fall below.
        result[f"{key}_lo"] = samples[key].quantile(0.025)
        result[f"{key}_hi"] = samples[key].quantile(0.975)
    return result


def versus_random_at_budgets(table, oracle, ladder, curves, cfg) -> pd.DataFrame:
    """Each router's accuracy minus random routing's, read off the curve at fixed budgets.  DECISION: S5-1

    Descriptive, not tuned: at each budget we take the highest threshold whose cost stays
    within the budget. That uses cost only, never accuracy, to pick the point.
    (Higher t = more escalation = more cost, so this is "as far up as the money allows".)
    The CI is the same paired bootstrap as the headline.
    """
    rows = []
    for router in ROUTERS:
        curve = curves[curves["router"] == router]
        for budget in cfg["evaluation"]["budgets_usd_per_1k"]:
            affordable = curve[curve["usd_per_1k"] <= budget]
            if affordable.empty:
                rows.append({"router": router, "budget_usd_per_1k": budget})  # can't get this cheap
                continue
            t = affordable["threshold"].max()
            numbers = headline_with_ci(route(router, table, ladder, t), table, oracle, ladder, cfg)
            rows.append({"router": router, "budget_usd_per_1k": budget, "threshold": t,
                         "actual_usd_per_1k": numbers["router_usd_per_1k"],
                         "accuracy": numbers["router_accuracy"],
                         "accuracy_minus_random": numbers["accuracy_minus_random"],
                         "lo": numbers["accuracy_minus_random_lo"],
                         "hi": numbers["accuracy_minus_random_hi"]})
    return pd.DataFrame(rows)


def budget_table_for_readme(at_budgets: pd.DataFrame) -> pd.DataFrame:
    """Wide version: one row per budget, one column per router, cells like '+0.4 [-0.5, +1.3]' (points)."""
    def cell(r):
        if pd.isna(r.get("accuracy_minus_random")):
            return "n/a"
        return f"{100 * r['accuracy_minus_random']:+.1f} [{100 * r['lo']:+.1f}, {100 * r['hi']:+.1f}]"
    long = at_budgets.assign(cell=at_budgets.apply(cell, axis=1))
    # pivot: rows = budgets, columns = routers, values = the formatted cells.
    wide = long.pivot(index="budget_usd_per_1k", columns="router", values="cell")[ROUTERS]
    wide.index = [f"${b:.2f}" for b in wide.index]
    return wide.rename_axis("budget per 1k problems").reset_index()


def headline_table_for_readme(headline: pd.DataFrame) -> pd.DataFrame:
    """Compact version of the headline table: point estimate [95% CI] per metric, in % / points."""
    def fmt(r, key, scale=100, unit=""):
        return f"{scale * r[key]:+.1f}{unit} [{scale * r[key + '_lo']:+.1f}, {scale * r[key + '_hi']:+.1f}]"
    rows = []
    for _, r in headline.iterrows():
        rows.append({
            "router": r["router"],
            "accuracy": f"{100 * r['router_accuracy']:.1f}%",
            "vs deepseek@low (pts)": fmt(r, "accuracy_minus_top"),
            "$ per 1k problems": f"{r['router_usd_per_1k']:.3f}",
            "savings vs deepseek@low (%)": fmt(r, "savings_vs_top"),
            "gap to oracle closed (%)": fmt(r, "gap_closed"),
            "vs random routing (pts)": fmt(r, "accuracy_minus_random"),
        })
    return pd.DataFrame(rows)


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% CI for a proportion (better than mean +/- 2 SE when n is small or p is near 0 or 1)."""
    if n == 0:
        return float("nan"), float("nan")
    p = successes / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


# ---------------------------------------------------------------------------
# 7. Contamination check
# ---------------------------------------------------------------------------

def accuracy_table(table: pd.DataFrame, outcomes: dict, names: list[str], group_rows) -> pd.DataFrame:
    """Accuracy (with Wilson CI) for every model and router inside each group of problems."""
    rows = []
    for group_name, rows_mask in group_rows:
        sub = table[rows_mask]
        series = {n: sub[f"correct_{n}"] for n in names}
        series.update({f"router:{r}": out.loc[sub.index, "correct"] for r, out in outcomes.items()})
        for label, correct in series.items():
            lo, hi = wilson_interval(int(correct.sum()), len(correct))
            rows.append({"group": group_name, "model": label, "n": len(correct),
                         "accuracy": correct.mean(), "ci_lo": lo, "ci_hi": hi})
    return pd.DataFrame(rows)


def savings_by_era(table, outcomes, oracle, ladder, cfg) -> pd.DataFrame:
    """Router savings vs always-top and % gap closed, inside each era (with bootstrap CIs)."""
    rows = []
    for era in ERA_ORDER:
        in_era = table["era"] == era
        for router, out in outcomes.items():
            numbers = headline_with_ci(out[in_era], table[in_era], oracle[in_era], ladder, cfg)
            rows.append({"era": era, "router": router, "n": int(in_era.sum()), **numbers})
    return pd.DataFrame(rows)


def known_answer_citations(conn, table: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """How often each model's response says "the known/standard answer", by era, and its
    accuracy when it does vs when it doesn't. Descriptive only; never a router feature."""
    rows = []
    prompt = cfg["prompts"][cfg["full_run"]["prompt_version"]]
    for model_name in cfg["lineup"]["ladder"] + [cfg["lineup"]["reference"]]:
        model_cfg = next(m for m in cfg["models"] if m["name"] == model_name)
        short = cfg["lineup"]["short_names"][model_name]
        text = pd.read_sql(
            "SELECT problem_id, response_text FROM responses WHERE openrouter_id = ? AND "
            "reasoning_effort = ? AND max_tokens = ? AND prompt_version = ?", conn,
            params=(model_cfg["openrouter_id"], effort_of(model_cfg), max_tokens_for(model_cfg, prompt),
                    cfg["full_run"]["prompt_version"])).set_index("problem_id")["response_text"]
        cites = text.loc[table.index].str.contains(KNOWN_ANSWER_RE, case=False, regex=True)
        correct = table[f"correct_{short}"]
        for era in ERA_ORDER + ["all"]:
            in_group = (table["era"] == era) if era != "all" else pd.Series(True, index=table.index)
            c = cites[in_group]
            rows.append({"model": short, "era": era, "n": int(in_group.sum()),
                         "cites_known_answer": int(c.sum()),
                         "accuracy_when_citing": correct[in_group][c].mean() if c.any() else float("nan"),
                         "accuracy_otherwise": correct[in_group][~c].mean()})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 8. Separate finding: everything vs always Sol (NOT the router's savings)
# ---------------------------------------------------------------------------

def versus_sol(table, singles, outcomes, oracle, cfg) -> pd.DataFrame:
    """How the cheap ladder compares to a frontier model. Its own table, its own README section."""
    sol = cfg["lineup"]["short_names"][cfg["lineup"]["reference"]]
    sol_acc, sol_cost = singles.loc[sol, "accuracy"], singles.loc[sol, "usd_per_1k"]
    rows = [{"what": f"always {n}", "accuracy": singles.loc[n, "accuracy"],
             "usd_per_1k": singles.loc[n, "usd_per_1k"]} for n in singles.index]
    rows += [{"what": f"router: {r}", "accuracy": out["correct"].mean(),
              "usd_per_1k": 1000 * out["cost"].mean()} for r, out in outcomes.items()]
    rows.append({"what": "oracle (not achievable)", "accuracy": oracle["correct"].mean(),
                 "usd_per_1k": 1000 * oracle["cost"].mean()})
    df = pd.DataFrame(rows)
    df["accuracy_minus_sol"] = df["accuracy"] - sol_acc
    df["cost_as_share_of_sol"] = df["usd_per_1k"] / sol_cost
    return df


# ---------------------------------------------------------------------------
# 9. Calibration and failure analysis
# ---------------------------------------------------------------------------

def calibration_bins(table: pd.DataFrame, ladder: list[str], n_bins: int) -> pd.DataFrame:
    """Mean predicted P(correct) vs actual accuracy, in equal-count bins.  DECISION: S4-5"""
    rows = []
    for rung in ladder:
        for kind, prefix in [("text", "p_"), ("metadata", "p_meta_"), ("cascade", "pc_")]:
            column = f"{prefix}{rung}"
            if column not in table:
                continue  # no cascade classifier for the top rung
            # qcut splits problems into n_bins groups of (about) equal size by predicted value;
            # duplicates="drop" merges bins when many problems share the same prediction.
            bins = pd.qcut(table[column], q=n_bins, duplicates="drop")
            grouped = table.groupby(bins, observed=True)
            for _, g in grouped:
                rows.append({"rung": rung, "classifier": kind, "n": len(g),
                             "mean_predicted": g[column].mean(),
                             "actual_accuracy": g[f"correct_{rung}"].mean()})
    return pd.DataFrame(rows)


def failure_analysis(table: pd.DataFrame, outcomes: dict, ladder: list[str]) -> pd.DataFrame:
    """Problems answered by a cheaper rung that got them wrong, by number band and era.

    "Routed cheap" = the final answer came from a rung below the top. Includes problems
    where the top rung would also have been wrong (column top_also_wrong).
    """
    rows = []
    for router, out in outcomes.items():
        cheap = out["final"] != ladder[-1]
        miss = cheap & (out["correct"] == 0)
        top_wrong = table[f"correct_{ladder[-1]}"] == 0
        group_orders = {"number_band": ["1-5", "6-10", "11-15"], "era": ERA_ORDER}
        for column, order in group_orders.items():
            for value in order:
                idx = table.index[table[column] == value]
                rows.append({
                    "router": router, "by": column, "group": value,
                    "n_problems": len(idx),
                    "routed_cheap": int(cheap[idx].sum()),
                    "cheap_and_wrong": int(miss[idx].sum()),
                    "miss_rate_when_cheap": miss[idx].sum() / cheap[idx].sum() if cheap[idx].any() else float("nan"),
                    "top_also_wrong": int((miss & top_wrong)[idx].sum()),
                })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 10. MATH saturation (from the cached MATH screen; no new calls)
# ---------------------------------------------------------------------------

def math_saturation(data_dir: Path) -> pd.DataFrame:
    """Per model: accuracy, cut-off rate and cost on the 50 MATH level 4-5 screen problems."""
    g = pd.read_csv(data_dir / "screen_math_grades.csv")
    rows = []
    for model, m in g.groupby("model"):
        rows.append({"model": model, "n": len(m), "accuracy": m["correct"].mean(),
                     "cutoff_rate": (m["finish_reason"] == "length").mean(),
                     "usd_per_1k": 1000 * m["billed_cost"].mean()})
    # Sol and Opus ran on the first 20 problems only (n column says so).
    return pd.DataFrame(rows).sort_values("usd_per_1k")


# ---------------------------------------------------------------------------
# 11. Figures
# ---------------------------------------------------------------------------

# Reference categorical palette (validated light-mode slots 1-3) for the three routers;
# everything else is neutral ink so the routers stand out.
ROUTER_COLORS = {"text": "#257de0", "cascade": "#f47230", "metadata": "#00b894"}
ROUTER_LABELS = {"text": "Text router (problem text)",
                 "cascade": "Cascade (Haiku's / Luna's response)",
                 "metadata": "Metadata router (problem no. + era; cheating baseline)"}
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def style_axes(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_cost_accuracy(curves, operating, singles, oracle_point, ladder, sol, path):
    """The headline chart: each router's curve, its operating point, and the baselines."""
    fig, ax = plt.subplots(figsize=(9, 6))
    style_axes(ax)

    # Random routing: straight lines between the rungs (expected value).
    pts = singles.loc[ladder].sort_values("usd_per_1k")
    ax.plot(pts["usd_per_1k"], 100 * pts["accuracy"], ls="--", lw=1.5, color=MUTED,
            label="Random routing between rungs (expected)", zorder=1)

    for router in ["metadata", "text", "cascade"]:
        c = curves[curves["router"] == router].sort_values("threshold")
        ax.plot(c["usd_per_1k"], 100 * c["accuracy"], lw=2, color=ROUTER_COLORS[router],
                label=ROUTER_LABELS[router], zorder=2)
        op = operating[router]
        ax.scatter([op["usd_per_1k"]], [100 * op["accuracy"]], s=90, color=ROUTER_COLORS[router],
                   edgecolor="white", linewidth=2, zorder=4)

    names = {ladder[0]: "always haiku@none", ladder[1]: "always luna",
             ladder[2]: "always deepseek@low (top rung)"}
    # Label offsets (points) chosen so the text sits clear of the curves.
    label_offsets = {ladder[0]: (8, -12, "left"), ladder[1]: (-8, 6, "right"), ladder[2]: (6, 8, "left")}
    for rung, label in names.items():
        x, y = singles.loc[rung, "usd_per_1k"], 100 * singles.loc[rung, "accuracy"]
        ax.scatter([x], [y], s=70, color=INK, zorder=5)
        dx, dy, align = label_offsets[rung]
        ax.annotate(label, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=9,
                    color=INK, ha=align)
    ax.scatter([oracle_point["usd_per_1k"]], [100 * oracle_point["accuracy"]], marker="*", s=220,
               color=INK, zorder=5)
    ax.annotate("oracle (not achievable)", (oracle_point["usd_per_1k"], 100 * oracle_point["accuracy"]),
                xytext=(8, 4), textcoords="offset points", fontsize=9, color=INK)
    x, y = singles.loc[sol, "usd_per_1k"], 100 * singles.loc[sol, "accuracy"]
    ax.scatter([x], [y], marker="D", s=60, facecolor="white", edgecolor=INK, linewidth=1.5, zorder=5)
    ax.annotate("always Sol\n(reference, not a rung)", (x, y), xytext=(-10, -30),
                textcoords="offset points", fontsize=9, color=INK, ha="right")

    ax.set_xscale("log")
    ticks = [0.5, 0.75, 1, 1.5, 2, 3, 5]
    ax.set_xticks(ticks, [f"${t:g}" for t in ticks])
    ax.minorticks_off()
    ax.set_xlabel("Cost per 1,000 problems (log scale)", color=INK)
    ax.set_ylabel("Accuracy (%)", color=INK)
    ax.set_title("AIME eval set (951 problems): cost vs accuracy\n"
                 "large dots = operating point with t chosen on the other folds", color=INK, fontsize=11)
    ax.legend(loc="lower right", fontsize=9, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_calibration(bins: pd.DataFrame, ladder: list[str], path):
    """Reliability plots: one panel per rung, one line per classifier."""
    fig, axes = plt.subplots(1, len(ladder), figsize=(13, 4.5))
    for ax, rung in zip(axes, ladder):
        style_axes(ax)
        sub = bins[bins["rung"] == rung]
        lo = min(sub["mean_predicted"].min(), sub["actual_accuracy"].min()) - 0.03
        ax.plot([lo, 1], [lo, 1], color=MUTED, ls="--", lw=1, label="perfectly calibrated")
        for kind in ["metadata", "text", "cascade"]:
            k = sub[sub["classifier"] == kind]
            if k.empty:
                continue
            ax.plot(k["mean_predicted"], k["actual_accuracy"], marker="o", ms=5, lw=2,
                    color=ROUTER_COLORS[kind], label=kind)
        ax.set_xlim(lo, 1.01)
        ax.set_ylim(lo, 1.01)
        ax.set_title(f"{rung}: P(correct) predicted vs actual", color=INK, fontsize=10)
        ax.set_xlabel("Mean predicted P(correct) in bin", color=INK)
    axes[0].set_ylabel("Actual accuracy in bin", color=INK)
    axes[0].legend(fontsize=8, frameon=False, loc="upper left")
    fig.suptitle("Calibration (out-of-fold, 10 equal-count bins; fewer when predictions tie)",
                 color=INK, fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_accuracy_by_era(era_acc: pd.DataFrame, names: list[str], path):
    """Accuracy per era for each model, with 95% Wilson intervals."""
    # Models get their own palette slots (5-8 reordered), so no color means both a model here
    # and a router in the headline chart. Validated; two light slots are below 3:1 contrast,
    # so every line is also labelled at its end, and the numbers are in results/accuracy_by_era.md.
    colors = dict(zip(names, ["#6a4ce2", "#ee7fac", "#008a17", "#f2a600"]))
    fig, ax = plt.subplots(figsize=(7, 4.5))
    style_axes(ax)
    x = np.arange(len(ERA_ORDER))  # 0, 1, 2: one position per era
    offsets = np.linspace(-0.15, 0.15, len(names))  # nudge models apart so error bars don't overlap
    for name, dx in zip(names, offsets):
        d = era_acc[era_acc["model"] == name].set_index("group").loc[ERA_ORDER]
        y = 100 * d["accuracy"]
        err = [100 * (d["accuracy"] - d["ci_lo"]), 100 * (d["ci_hi"] - d["accuracy"])]
        ax.errorbar(x + dx, y, yerr=err, marker="o", ms=6, lw=2, capsize=3, color=colors[name], label=name)
        ax.annotate(name, (x[-1] + dx, y.iloc[-1]), xytext=(10, 0), textcoords="offset points",
                    va="center", fontsize=9, color=INK)  # direct label at the line's end
    ax.set_xlim(-0.4, len(ERA_ORDER) - 0.4)  # room for the end labels
    ax.set_xticks(x, [f"{e}\n(n={int(era_acc[(era_acc.group == e)].n.iloc[0])})" for e in ERA_ORDER])
    ax.set_ylabel("Accuracy (%)", color=INK)
    ax.set_title("Accuracy by AIME era (95% CI)", color=INK, fontsize=11)
    ax.legend(fontsize=9, frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def save(df: pd.DataFrame, name: str, results_dir: Path, digits: int = 4) -> None:
    """Write a table as CSV (exact) and Markdown (rounded, for the README)."""
    df.to_csv(results_dir / f"{name}.csv", index=False)
    if len(df) > 100:
        return  # long tables (the full threshold sweep) are CSV only
    (results_dir / f"{name}.md").write_text(df.round(digits).to_markdown(index=False) + "\n")


# Tables the README shows in full. Each sits between a pair of marker comments,
#   <!-- BEGIN results/<name>.md -->  ...  <!-- END results/<name>.md -->
# and is rewritten from results/<name>.md on every run, so the README can't go stale.
README_TABLES = ["versus_random_at_budgets_wide", "headline_readme"]  # DECISION: S5-3


def update_readme_tables(readme_path: Path, results_dir: Path) -> None:
    """Replace the text between each pair of README markers with the matching results table."""
    text = readme_path.read_text()
    for name in README_TABLES:
        begin = f"<!-- BEGIN results/{name}.md -->"
        end = f"<!-- END results/{name}.md -->"
        # Fail loudly rather than silently skip: a missing marker means the README is out of date.
        if text.count(begin) != 1 or text.count(end) != 1:
            raise ValueError(f"README.md needs exactly one '{begin}' and one '{end}'")
        before, rest = text.split(begin)
        _, after = rest.split(end)
        table = (results_dir / f"{name}.md").read_text().strip()
        text = f"{before}{begin}\n{table}\n{end}{after}"
    readme_path.write_text(text)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Rebuild every figure and results table from the cache.")
    parser.add_argument("--data-dir", type=Path, default=None,
                        help="folder holding router.db and screen_math_grades.csv (default: data/)")
    return parser.parse_args()


def open_cache_read_only(db_path: Path) -> sqlite3.Connection:  # DECISION: S5-4
    """Open the SQLite cache read-only; a missing file is an error, not a new empty database."""
    if not db_path.exists():
        raise FileNotFoundError(f"{db_path} not found. Download the cache (see README, Reproduce).")
    # "mode=ro" in a file: URI tells SQLite to refuse every write.
    return sqlite3.connect(f"file:{db_path.resolve()}?mode=ro", uri=True)


def main() -> None:
    args = parse_args()
    cfg = load_config()
    db_path = PROJECT_ROOT / cfg["paths"]["db"]
    if args.data_dir is not None:
        db_path = args.data_dir / db_path.name  # same file name (router.db), different folder
    data_dir = db_path.parent
    conn = open_cache_read_only(db_path)
    figures_dir = PROJECT_ROOT / cfg["paths"]["figures"]
    results_dir = PROJECT_ROOT / cfg["paths"]["results"]
    figures_dir.mkdir(exist_ok=True)
    results_dir.mkdir(exist_ok=True)

    table = load_router_table(conn)
    ladder = ladder_names(cfg)
    sol = cfg["lineup"]["short_names"][cfg["lineup"]["reference"]]
    tolerance = cfg["evaluation"]["accuracy_tolerance"]
    names = ladder + [sol]

    # Baselines.
    singles = single_model_points(table, names)
    oracle = oracle_outcome(table, ladder)
    oracle_point = {"accuracy": oracle["correct"].mean(), "usd_per_1k": 1000 * oracle["cost"].mean()}

    # Curves and the cross-fitted operating points.
    curves = pd.concat([sweep(r, table, ladder) for r in ROUTERS])
    outcomes, chosen_t, headline_rows, in_sample_rows = {}, {}, [], []
    for router in ROUTERS:
        outcomes[router], chosen_t[router] = cross_fitted_outcome(router, table, ladder, tolerance)
        numbers = headline_with_ci(outcomes[router], table, oracle, ladder, cfg)
        for rung in ladder:
            numbers[f"share_{rung}"] = (outcomes[router]["final"] == rung).mean()
        headline_rows.append({"router": router, **numbers})

        # Optimistic version (t chosen on all problems), reported only for comparison.
        t_all = best_threshold(router, table, ladder, tolerance)
        optimistic = route(router, table, ladder, t_all)
        in_sample_rows.append({"router": router, "threshold": t_all,
                               **headline_numbers(**headline_arrays(optimistic, table, oracle, ladder))})

    headline = pd.DataFrame(headline_rows)
    in_sample = pd.DataFrame(in_sample_rows)
    thresholds = pd.DataFrame([{"router": r, **{f"fold_{k}": v for k, v in chosen_t[r].items()}} for r in ROUTERS])

    # Accuracy vs random routing at fixed budgets (descriptive reading of the curves).
    at_budgets = versus_random_at_budgets(table, oracle, ladder, curves, cfg)
    budget_wide = budget_table_for_readme(at_budgets)

    # Contamination.
    era_groups = [(e, table["era"] == e) for e in ERA_ORDER] + [("all", pd.Series(True, index=table.index))]
    era_accuracy = accuracy_table(table, outcomes, names, era_groups)
    year_2026 = accuracy_table(table, outcomes, names, [("2026", table["year"] == 2026)])
    era_savings = savings_by_era(table, outcomes, oracle, ladder, cfg)
    known = known_answer_citations(conn, table, cfg)

    # Separate finding, calibration, failures, MATH.
    sol_table = versus_sol(table, singles, outcomes, oracle, cfg)
    calib = calibration_bins(table, ladder, cfg["evaluation"]["calibration_bins"])
    failures = failure_analysis(table, outcomes, ladder)
    math_table = math_saturation(data_dir)

    # Save tables.
    baselines = singles.reset_index()
    baselines.loc[len(baselines)] = {"model": "oracle", **oracle_point}
    for df, name in [(at_budgets, "versus_random_at_budgets"), (budget_wide, "versus_random_at_budgets_wide"),
                     (headline, "headline"), (headline_table_for_readme(headline), "headline_readme"), (in_sample, "headline_in_sample_optimistic"),
                     (thresholds, "thresholds_per_fold"), (baselines, "baselines"),
                     (curves, "curves"), (era_accuracy, "accuracy_by_era"), (year_2026, "accuracy_2026"),
                     (era_savings, "savings_by_era"), (known, "known_answer_by_era"),
                     (sol_table, "separate_finding_vs_sol"), (calib, "calibration_bins"),
                     (failures, "failure_analysis"), (math_table, "math_saturation")]:
        save(df, name, results_dir)
    update_readme_tables(PROJECT_ROOT / "README.md", results_dir)

    # Figures.
    operating = {r: {"accuracy": outcomes[r]["correct"].mean(), "usd_per_1k": 1000 * outcomes[r]["cost"].mean()}
                 for r in ROUTERS}
    plot_cost_accuracy(curves, operating, singles, oracle_point, ladder, sol, figures_dir / "cost_accuracy.png")
    plot_calibration(calib, ladder, figures_dir / "calibration.png")
    plot_accuracy_by_era(era_accuracy, names, figures_dir / "accuracy_by_era.png")

    # Print the essentials.
    pd.set_option("display.width", 250)
    pd.set_option("display.float_format", "{:.4f}".format)
    print("=== Baselines (accuracy, $ per 1k problems) ===")
    print(baselines.to_string(index=False))
    print()
    print("=== Accuracy minus random routing at the same cost, by budget (points, 95% CI) ===")
    print(budget_wide.to_string(index=False))
    print("\n=== One operating point: router vs always deepseek@low (t chosen on other folds; 95% bootstrap CIs) ===")
    cols = ["router", "router_accuracy", "top_accuracy", "accuracy_minus_top", "accuracy_minus_top_lo",
            "accuracy_minus_top_hi", "router_usd_per_1k", "savings_vs_top", "savings_vs_top_lo",
            "savings_vs_top_hi", "gap_closed", "gap_closed_lo", "gap_closed_hi",
            "accuracy_minus_random", "accuracy_minus_random_lo", "accuracy_minus_random_hi"] + [f"share_{r}" for r in ladder]
    print(headline[cols].to_string(index=False))
    print("\n(optimistic: t chosen on all problems)")
    print(in_sample[["router", "threshold", "router_accuracy", "savings_vs_top", "gap_closed", "accuracy_minus_random"]].to_string(index=False))
    print("\n=== Savings by era ===")
    print(era_savings[["era", "router", "n", "router_accuracy", "top_accuracy", "savings_vs_top",
                       "savings_vs_top_lo", "savings_vs_top_hi", "gap_closed"]].to_string(index=False))
    print("\n=== 2026 only (30 problems; NOT an era result) ===")
    print(year_2026.to_string(index=False))
    print("\n=== SEPARATE FINDING (not router savings): vs always Sol ===")
    print(sol_table.to_string(index=False))
    print(f"\nWrote {len(list(results_dir.glob('*.csv')))} tables to {results_dir.name}/ and 3 figures to {figures_dir.name}/")


if __name__ == "__main__":
    main()
