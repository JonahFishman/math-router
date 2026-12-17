"""Model screens: run candidate models on a small set of problems to choose the lineup.

Run:
    .venv/bin/python -m src.screen aime                 # collect missing calls (paid, cached), then report
    .venv/bin/python -m src.screen math
    .venv/bin/python -m src.screen aime --report-only   # re-grade from the cache, zero API calls

Every response is cached, so a model picked for the final lineup reuses its screen answers for free.
"""

import sqlite3
import sys

import pandas as pd

from src.collect import collect, effort_of, max_tokens_for, open_db, total_spend
from src.config import PROJECT_ROOT, load_config
from src.grade import grade_response


# ---------------------------------------------------------------------------
# Which problems each screen uses
# ---------------------------------------------------------------------------

def read_table(cfg: dict, table: str) -> pd.DataFrame:
    with sqlite3.connect(PROJECT_ROOT / cfg["paths"]["db"]) as conn:
        return pd.read_sql(f"SELECT * FROM {table}", conn)


def math_screen_problems(cfg: dict, n: int) -> list[dict]:
    problems = read_table(cfg, "problems")
    # The table is already in a seeded random order, so "first n hard ones" is a random draw.
    hard = problems[problems["level"] >= 4].head(n)
    return hard.to_dict("records")  # list of dicts, one per problem


def aime_screen_problems(cfg: dict, n: int) -> list[dict]:
    """The AIME screen problems (drawn in data_aime.py), in screen order.  DECISION: S2-8"""
    df = read_table(cfg, "aime_problems")
    screen = df[df["split"] == "screen"].sort_values("screen_order")
    assert len(screen) == n, f"expected {n} screen problems, found {len(screen)}"
    return screen.to_dict("records")


# ---------------------------------------------------------------------------
# Run a screen
# ---------------------------------------------------------------------------

def models_by_name(cfg: dict, names) -> list[dict]:
    registry = {m["name"]: m for m in cfg["models"]}
    return [registry[name] for name in names]


def get_screen_problems(cfg: dict, screen_name: str) -> list[dict]:
    n = cfg["screens"][screen_name]["n_problems"]
    return math_screen_problems(cfg, n) if screen_name == "math" else aime_screen_problems(cfg, n)


def run_screen(cfg: dict, screen_name: str) -> None:
    sc = cfg["screens"][screen_name]
    conn = open_db(cfg)
    problems = get_screen_problems(cfg, screen_name)

    # The budget is NEW spend for this run, on top of whatever was spent before.
    spend_limit = total_spend(conn) + sc["budget_usd"]
    print(f"Screen '{screen_name}': {len(problems)} problems, prompt {sc['prompt_version']}, "
          f"new-spend budget ${sc['budget_usd']:.2f} (stop at total ${spend_limit:.2f})")

    # Cheap models first, priciest last: if the budget runs out, the expensive calls get skipped.
    collect(conn, models_by_name(cfg, sc["models"]), problems, cfg, sc["prompt_version"], spend_limit)
    limited = sorted(sc["limited_models"].items(),
                     key=lambda item: models_by_name(cfg, [item[0]])[0]["price_out_per_m"])
    for name, n in limited:
        collect(conn, models_by_name(cfg, [name]), problems[:n], cfg, sc["prompt_version"], spend_limit)


# ---------------------------------------------------------------------------
# Grade + report (free: reads only the cache)
# ---------------------------------------------------------------------------

def grade_screen(cfg: dict, screen_name: str) -> pd.DataFrame:
    """One row per (model, problem) response, with its grade and token/cost info."""
    sc = cfg["screens"][screen_name]
    problems = pd.DataFrame(get_screen_problems(cfg, screen_name))
    problems["screen_order"] = range(len(problems))  # position in the screen list
    prompt = cfg["prompts"][sc["prompt_version"]]

    conn = open_db(cfg)  # also upgrades an old-format cache, if needed
    responses = pd.read_sql("SELECT * FROM responses WHERE prompt_version = ?", conn,
                            params=(sc["prompt_version"],))

    # Attach model names, and keep only responses to this screen's problems and models.
    names = list(sc["models"]) + list(sc["limited_models"])
    # A model entry is identified by (openrouter_id, reasoning effort, max_tokens): effort
    # variants of the same model share an openrouter_id.
    key_to_name = {(m["openrouter_id"], effort_of(m), max_tokens_for(m, prompt)): m["name"]
                   for m in models_by_name(cfg, names)}
    keys = zip(responses["openrouter_id"], responses["reasoning_effort"], responses["max_tokens"])
    responses["model"] = [key_to_name.get(k) for k in keys]
    # Inner merge = keep only rows whose problem_id appears in both tables.
    df = responses.dropna(subset=["model"]).merge(problems, on="problem_id")

    grades = [grade_response(r.reference_answer, r.response_text, r.finish_reason)
              for r in df.itertuples()]
    # Put the grade dicts side by side with the response rows.
    return pd.concat([df.reset_index(drop=True), pd.DataFrame(grades)], axis=1)


def report(cfg: dict, screen_name: str) -> None:
    sc = cfg["screens"][screen_name]
    g = grade_screen(cfg, screen_name)
    names = list(sc["models"]) + list(sc["limited_models"])
    # Size of the problem set EVERY model got (limited models only got a prefix).
    smallest_n = min(sc["limited_models"].values(), default=sc["n_problems"])

    rows = []
    for name in names:
        mine = g[g["model"] == name]
        if mine.empty:
            continue
        shared = mine[mine["screen_order"] < smallest_n]  # the problems EVERY model got
        rows.append({
            "model": name,
            "n": len(mine),
            "accuracy": mine["correct"].mean(),
            f"acc_first{smallest_n}": shared["correct"].mean(),
            "cutoff_rate": (mine["grade_status"] == "truncated").mean(),
            "no_answer": (mine["grade_status"] == "no_answer").sum(),
            "fallback_used": (mine["extraction"] == "final_answer").sum(),  # DECISION: S2-6
            "parse_failed": (mine["grade_status"] == "parse_failed").sum(),
            "mean_out_tok": mine["output_tokens"].mean(),
            "mean_reason_tok": mine["reasoning_tokens"].mean(),  # 0 = no reasoning happened
            "max_out_tok": mine["output_tokens"].max(),
            "usd_per_1k_problems": mine["billed_cost"].mean() * 1000,
            "billed_usd": mine["billed_cost"].sum(),
        })

    pd.set_option("display.width", 250)
    print(f"\n=== Screen '{screen_name}' ===")
    print(pd.DataFrame(rows).round(4).to_string(index=False))

    if screen_name.startswith("aime"):
        # Accuracy per model, split by era and by difficulty band (pivot = model rows x group columns).
        for col in ["era", "number_band"]:
            print(f"\nAccuracy by {col} (n per cell in brackets):")
            acc = g.pivot_table(index="model", columns=col, values="correct", aggfunc="mean")
            n = g.pivot_table(index="model", columns=col, values="correct", aggfunc="size")
            print((acc.round(2).astype(str) + " [" + n.astype(str) + "]").reindex(names).dropna(how="all").to_string())

    with sqlite3.connect(PROJECT_ROOT / cfg["paths"]["db"]) as conn:
        print(f"\nTotal recorded spend (all runs): ${total_spend(conn):.4f}")

    out = PROJECT_ROOT / "data" / f"screen_{screen_name}_grades.csv"
    g.drop(columns=["response_text", "reasoning_text", "solution", "problem"], errors="ignore").to_csv(out, index=False)
    print(f"Per-problem grades saved to {out}")


if __name__ == "__main__":
    cfg = load_config()
    screen_name = sys.argv[1]
    if "--report-only" not in sys.argv:
        run_screen(cfg, screen_name)
    report(cfg, screen_name)
