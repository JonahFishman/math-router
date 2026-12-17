"""Load AIME 1983-2026 from four Hugging Face sources into one clean table.

Run:  .venv/bin/python -m src.data_aime

Output: an `aime_problems` table in the SQLite file, one row per problem:
    problem_id      e.g. "1995-7", "2014-II-12"
    year, contest   contest is "I", "II", or "single" (before 2000 there was one AIME a year)
    problem_number  1-15
    era             pre-2000 / 2000-2019 / 2020+
    number_band     1-5 / 6-10 / 11-15
    problem, reference_answer (integer 0-999, stored as text), source_repo
    split           "screen" (the 40 used to choose models) or "eval" (the rest)  DECISION: S2-8
    screen_order    position in the screen list (screen problems only)

Also writes `aime_figure_drops`: every problem the figure rule removed, with the
phrase that triggered it, so the drops can be checked by eye (DECISION: S1-12).

year, contest, problem_number, era, number_band and source_repo are NEVER router
features (see never_router_features in config.yaml, DECISION: S1-11).
"""

import re
import sqlite3

import pandas as pd
from huggingface_hub import hf_hub_download

from src.config import PROJECT_ROOT, load_config
from src.data import subject_quotas

# A problem "needs a figure" if it mentions one. If the figure is included as
# Asymptote drawing code ([asy] ... [/asy]), the model can still read it, so we keep it.
FIGURE_RE = re.compile(r"\bfigures?\b|\bdiagram\b|\bpictured\b|\bshown\b", re.IGNORECASE)


def download(source: dict) -> pd.DataFrame:
    path = hf_hub_download(source["repo"], source["file"], repo_type="dataset",
                           revision=source["revision"])  # pinned commit
    return pd.read_csv(path) if path.endswith(".csv") else pd.read_parquet(path)


# ---------------------------------------------------------------------------
# One function per source, each returning the same columns:
#   problem_id, year, contest, problem_number, problem, answer, source_repo
# ---------------------------------------------------------------------------

def parse_id(problem_id: str) -> tuple[int, str, int]:
    """'1995-7' -> (1995, 'single', 7);  '2014-II-12' -> (2014, 'II', 12)."""
    parts = problem_id.split("-")
    if len(parts) == 2:
        return int(parts[0]), "single", int(parts[1])
    return int(parts[0]), parts[1], int(parts[2])


def from_ids(df: pd.DataFrame, id_col: str, problem_col: str, answer_col: str, repo: str) -> pd.DataFrame:
    """For sources whose ids already look like '2014-II-12'."""
    out = pd.DataFrame({
        "problem_id": df[id_col],
        "problem": df[problem_col],
        "answer": df[answer_col].astype(str),
        "source_repo": repo,
    })
    # Split each id into its three parts; zip(*...) turns a list of tuples into three columns.
    out["year"], out["contest"], out["problem_number"] = zip(*out["problem_id"].map(parse_id))
    return out


def from_matharena(df: pd.DataFrame, year: int, repo: str) -> pd.DataFrame:
    """MathArena numbers problems 1-30: 1-15 are AIME I, 16-30 are AIME II.

    DECISION: S1-12 - verified for 2025 by matching all 30 problems against the
    opencompass copy (which is split into I and II files); assumed for 2026.
    """
    out = pd.DataFrame({
        "year": year,
        "contest": ["I" if i <= 15 else "II" for i in df["problem_idx"]],
        "problem_number": [i if i <= 15 else i - 15 for i in df["problem_idx"]],
        "problem": df["problem"],
        "answer": df["answer"].astype(str),
        "source_repo": repo,
    })
    out["problem_id"] = [f"{year}-{c}-{n}" for c, n in zip(out["contest"], out["problem_number"])]
    return out


def load_aime(cfg: dict) -> pd.DataFrame:
    s1, s2, s3, s4 = cfg["aime_dataset"]["sources"]

    old = from_ids(download(s1), "ID", "Question", "Answer", s1["repo"])
    # This mirror has only AIME 2024-II (14 problems); 2024 comes complete from the next source.
    old = old[old["year"] <= 2023]

    y2024 = from_ids(download(s2), "ID", "Problem", "Answer", s2["repo"])
    y2025 = from_matharena(download(s3), 2025, s3["repo"])
    y2026 = from_matharena(download(s4), 2026, s4["repo"])

    # Stack all four tables into one.
    df = pd.concat([old, y2024, y2025, y2026], ignore_index=True)
    print(f"Loaded {len(df)} problems: " + ", ".join(
        f"{r['repo']}={n}" for r, n in zip(cfg["aime_dataset"]["sources"], [len(old), len(y2024), len(y2025), len(y2026)])))
    return df


# ---------------------------------------------------------------------------
# Cleaning
# ---------------------------------------------------------------------------

def clean(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    # 1. Drop problems with no single answer (configured list).  DECISION: S1-12
    n = len(df)
    df = df[~df["problem_id"].isin(cfg["aime_dataset"]["drop_ids"])]
    print(f"Dropped {n - len(df)} problem(s) with no single answer: {cfg['aime_dataset']['drop_ids']}")

    # 2. Answers must be integers 0-999. int() also turns "080" into 80.
    df = df.copy()
    df["reference_answer"] = df["answer"].str.strip().map(int)
    assert df["reference_answer"].between(0, 999).all(), "AIME answer outside 0-999"
    df["reference_answer"] = df["reference_answer"].astype(str)

    # 3. Drop problems that mention a figure but don't include it as [asy] code,
    #    unless they were checked by eye and listed in figure_rule_keep_ids.  DECISION: S1-12
    mentions_figure = df["problem"].str.contains(FIGURE_RE)
    has_asy = df["problem"].str.contains(r"\[asy\]", regex=True)
    kept_by_hand = df["problem_id"].isin(cfg["aime_dataset"]["figure_rule_keep_ids"])
    missing_figure = mentions_figure & ~has_asy & ~kept_by_hand

    drops = df[missing_figure].copy()
    drops["trigger"] = drops["problem"].map(figure_trigger)
    print(f"Dropped {len(drops)} problem(s) that refer to a figure not included in the text "
          f"({kept_by_hand.sum()} flagged problem(s) kept by hand)")
    df = df[~missing_figure]

    assert df["problem_id"].is_unique, "duplicate problem ids"
    return df, drops[["problem_id", "year", "trigger"]]


def figure_trigger(problem: str) -> str:
    """The text around the word that made the figure rule fire, for checking by eye."""
    m = FIGURE_RE.search(problem)
    start = max(0, m.start() - 70)
    return "..." + problem[start : m.end() + 50].replace("\n", " ") + "..."


def add_strata(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Add era and number_band labels (for stratifying and the contamination check only)."""
    def label(value, ranges: dict) -> str:
        for name, (lo, hi) in ranges.items():
            if lo <= value <= hi:
                return name
        raise ValueError(f"{value} is in no range")

    df = df.copy()
    df["era"] = df["year"].map(lambda y: label(y, cfg["aime_dataset"]["eras"]))
    df["number_band"] = df["problem_number"].map(lambda n: label(n, cfg["aime_dataset"]["number_bands"]))
    return df


def draw_screen(df: pd.DataFrame, n: int, seed: int) -> list[str]:
    """Pick the n screen problems, spread evenly over era x problem-number band (9 cells).

    DECISION: S2-8. Equal counts per cell, so old (likely memorized) problems can't dominate,
    and easy (1-5) and hard (11-15) problems are equally represented.
    Returns problem ids in screen order.
    """
    cells = df.groupby(["era", "number_band"]).size()  # problems available per cell

    # 40 over 9 cells doesn't divide evenly: give each cell 4, and 4 random cells a 5th.
    # (subject_quotas splits a total in proportion to the counts it's given; equal counts = equal split.)
    equal = pd.Series(1, index=cells.index).sample(frac=1, random_state=seed)
    quotas = subject_quotas(equal, n)

    # Draw each cell's problems, shuffled within the cell.
    per_cell = []
    for (era, band), k in quotas.items():
        pool = df[(df["era"] == era) & (df["number_band"] == band)]
        per_cell.append(list(pool.sample(n=k, random_state=seed)["problem_id"]))

    # Interleave the cells: one from each cell, then a second from each, and so on.
    # That way any prefix (the first 10 or 20, which the pricey models get) is balanced too.
    ordered = []
    for i in range(max(len(c) for c in per_cell)):
        ordered += [c[i] for c in per_cell if i < len(c)]
    return ordered


def main():
    cfg = load_config()
    df, drops = clean(load_aime(cfg), cfg)
    df = add_strata(df, cfg)
    df = df.sort_values(["year", "contest", "problem_number"]).reset_index(drop=True)

    # Mark the screen problems; everything else is the final evaluation set.
    # The screen set is frozen in config (drawn once with draw_screen on 2026-12-16), so
    # restoring/dropping other problems later can't change it.  DECISION: S2-8
    screen_ids = cfg["aime_dataset"]["screen_ids"]
    assert len(screen_ids) == cfg["aime_dataset"]["n_screen"]
    missing = set(screen_ids) - set(df["problem_id"])
    assert not missing, f"frozen screen problems missing from the data: {missing}"
    position = {pid: i for i, pid in enumerate(screen_ids)}
    df["split"] = ["screen" if pid in position else "eval" for pid in df["problem_id"]]
    df["screen_order"] = df["problem_id"].map(position)  # empty (NaN) for eval problems

    columns = ["problem_id", "year", "contest", "problem_number", "era", "number_band",
               "problem", "reference_answer", "source_repo", "split", "screen_order"]
    with sqlite3.connect(PROJECT_ROOT / cfg["paths"]["db"]) as conn:
        df[columns].to_sql("aime_problems", conn, if_exists="replace", index=False)
        drops.to_sql("aime_figure_drops", conn, if_exists="replace", index=False)

    print(f"\nSaved {len(df)} AIME problems: {(df['split'] == 'eval').sum()} eval, "
          f"{(df['split'] == 'screen').sum()} screen.")
    # Grid of problem counts: era down the side, problem-number band across the top.
    print("Eval set:")
    eval_df = df[df["split"] == "eval"]
    print(pd.crosstab(eval_df["era"], eval_df["number_band"], margins=True))


if __name__ == "__main__":
    main()
