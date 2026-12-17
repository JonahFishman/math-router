"""Stage 1: load the MATH dataset, pull out reference answers, and draw a stratified sample.

Run:  .venv/bin/python -m src.data

Output: a `problems` table in the SQLite file at config paths.db, one row per sampled
problem, with columns:
    problem_id, subject, level, problem, solution, reference_answer
"""

import sqlite3

import pandas as pd
from huggingface_hub import hf_hub_download

from src.config import PROJECT_ROOT, load_config


# ---------------------------------------------------------------------------
# 1. Load the raw dataset
# ---------------------------------------------------------------------------

def load_math(cfg: dict) -> pd.DataFrame:
    """Download every subject file of the chosen split and stack them into one table."""
    ds = cfg["math_dataset"]
    tables = []
    for subset in ds["subsets"]:
        path = hf_hub_download(
            repo_id=ds["hf_repo"],
            filename=f"{subset}/{ds['split']}-00000-of-00001.parquet",
            repo_type="dataset",
            revision=ds["hf_revision"],  # pinned commit, so the data can't change under us
        )
        table = pd.read_parquet(path)
        # Stable id: subject folder + row position in that file. Stays the same as long as
        # the pinned revision doesn't change.
        table["problem_id"] = [f"{subset}-{i:04d}" for i in range(len(table))]
        tables.append(table)

    # Stack the per-subject tables on top of each other into one table.
    df = pd.concat(tables, ignore_index=True)

    # "Level 3" -> 3. The level column is text in the source data.
    df["level"] = df["level"].str.replace("Level ", "").astype(int)
    df = df.rename(columns={"type": "subject"})
    return df


# ---------------------------------------------------------------------------
# 2. Reference answers
# ---------------------------------------------------------------------------

def find_boxed_answers(solution: str) -> list[str]:
    r"""Return the contents of every \boxed{...} (or \fbox{...}) in a solution.

    We can't use a simple regex because answers contain nested braces, e.g.
    \boxed{\frac{1}{2}}. So we walk the string and count { and } to find the
    matching closing brace.
    """
    answers = []
    i = 0
    while True:
        # Find the next \boxed{ or \fbox{, whichever comes first.
        candidates = [solution.find(tag, i) for tag in ("\\boxed{", "\\fbox{")]
        candidates = [c for c in candidates if c != -1]
        if not candidates:
            return answers
        start = min(candidates)
        open_brace = solution.index("{", start)

        depth = 0
        for j in range(open_brace, len(solution)):
            if solution[j] == "{":
                depth += 1
            elif solution[j] == "}":
                depth -= 1
                if depth == 0:
                    answers.append(solution[open_brace + 1 : j])
                    break
        else:
            return answers  # unbalanced braces: stop looking
        i = j + 1


def add_reference_answers(df: pd.DataFrame) -> pd.DataFrame:
    """Attach the reference answer and drop problems whose answer is ambiguous.

    DECISION: S1-3. MATH has no separate answer field; the answer is the \\boxed{} inside the
    worked solution. A solution with 2+ boxes (multi-part answers, or a boxed intermediate step)
    has no single answer to grade against, so we drop those problems.
    """
    # Run find_boxed_answers on every solution; each cell becomes a list of strings.
    boxed = df["solution"].apply(find_boxed_answers)
    n_boxes = boxed.apply(len)

    print(f"Solutions by number of boxed answers: {n_boxes.value_counts().sort_index().to_dict()}")

    # Keep only rows with exactly one boxed answer (a True/False mask picks the rows).
    keep = n_boxes == 1
    df = df[keep].copy()
    df["reference_answer"] = boxed[keep].str[0]  # .str[0] takes the first item of each list
    print(f"Kept {len(df)} of {len(keep)} problems (dropped {(~keep).sum()} without exactly one box)")
    return df


# ---------------------------------------------------------------------------
# 3. Stratified sample
# ---------------------------------------------------------------------------

def subject_quotas(counts: pd.Series, total: int) -> pd.Series:
    """Split `total` across subjects in proportion to `counts`, with whole numbers that sum to `total`.

    Uses "largest remainder" rounding: give each subject the floor of its fair share,
    then hand the leftover slots to the subjects with the biggest fractional parts.
    """
    exact = counts / counts.sum() * total
    quotas = exact.astype(int)  # floor
    leftover = total - quotas.sum()
    # Subjects ordered by fractional part, biggest first; the top `leftover` get +1.
    biggest_remainders = (exact - quotas).sort_values(ascending=False).index[:leftover]
    quotas[biggest_remainders] += 1
    return quotas


def stratified_sample(df: pd.DataFrame, per_level: dict, seed: int) -> pd.DataFrame:
    """For each level, draw the configured number of problems, split across subjects proportionally."""
    parts = []
    for level, n_for_level in sorted(per_level.items()):
        level_df = df[df["level"] == int(level)]
        counts = level_df["subject"].value_counts()  # how many problems per subject at this level
        quotas = subject_quotas(counts, n_for_level)
        for subject, n in quotas.items():
            pool = level_df[level_df["subject"] == subject]
            # random_state makes the draw identical on every run.
            parts.append(pool.sample(n=n, random_state=seed))
    sample = pd.concat(parts, ignore_index=True)

    # Shuffle the final order (same seed) so the pilot's "first 50" is a random mix,
    # not 50 level-1 algebra problems. frac=1 means "all rows, in a random order".
    sample = sample.sample(frac=1, random_state=seed).reset_index(drop=True)
    return sample


# ---------------------------------------------------------------------------
# 4. Save
# ---------------------------------------------------------------------------

def save_problems(sample: pd.DataFrame, db_path) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    columns = ["problem_id", "subject", "level", "problem", "solution", "reference_answer"]
    with sqlite3.connect(db_path) as conn:
        # Write the table, replacing any earlier version. The sample is deterministic,
        # so rerunning produces the same rows.
        sample[columns].to_sql("problems", conn, if_exists="replace", index=False)


def main():
    cfg = load_config()
    df = add_reference_answers(load_math(cfg))
    sample = stratified_sample(df, cfg["math_sample"]["per_level"], cfg["seed"])

    db_path = PROJECT_ROOT / cfg["paths"]["db"]
    save_problems(sample, db_path)

    print(f"\nSaved {len(sample)} problems to {db_path}")
    # Count of sampled problems for each (subject, level) pair, as a grid.
    print(pd.crosstab(sample["subject"], sample["level"], margins=True))


if __name__ == "__main__":
    main()
