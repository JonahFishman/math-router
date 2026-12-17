"""Grade a model response against the reference answer.

Grading is the riskiest step in the project: a wrong grade becomes a wrong training label.
So we don't write our own LaTeX normalizer. We use Hugging Face's `math-verify`,
which parses both answers into symbolic math and checks whether they're equal
(so 1/2, 0.5 and \\frac{1}{2} all match).

Every response gets a `grade_status` so failures can be counted and inspected:
    ok           - answer extracted and checked (correct may be True or False)
    truncated    - model hit max_tokens; counted as wrong            (DECISION: S2-2)
    no_answer    - no \\boxed{} and no "Final Answer:" line; wrong   (DECISION: S2-3, S2-6)
    parse_failed - math-verify couldn't parse one side; wrong, logged

and an `extraction` field saying where the answer came from:
    boxed         - the last \\boxed{} in the response (the normal case)
    final_answer  - fallback: the last "Final Answer: X" line   (DECISION: S2-6)
    none          - nothing found
"""

import re
import sqlite3

import pandas as pd
from math_verify import parse, verify

from src.collect import effort_of, max_tokens_for
from src.config import PROJECT_ROOT, load_config
from src.data import find_boxed_answers

# "Final Answer: X" or "**Final Answer:** X", case-insensitive; captures the rest of the line.
FINAL_ANSWER_RE = re.compile(r"final answer\s*:?\**\s*:?\s*(.+)", re.IGNORECASE)


def extract_answer(response_text: str) -> tuple[str | None, str]:
    """Find the model's final answer. Returns (answer, how_it_was_found).

    DECISION: S2-3 - prefer the LAST \\boxed{} in the response.
    DECISION: S2-6 - if there's no box, fall back to the last "Final Answer: X" line.
    Applied identically to every model.
    """
    boxes = find_boxed_answers(response_text)
    if boxes:
        return boxes[-1], "boxed"

    matches = FINAL_ANSWER_RE.findall(response_text)
    if matches:
        answer = matches[-1].strip()
        # Strip surrounding $...$ and a trailing period: "$10$." -> "10"
        answer = answer.rstrip(".").strip().strip("$").strip()
        if answer:
            return answer, "final_answer"

    return None, "none"


def to_mathverify(answer: str):
    # Wrap in \boxed{} inside $...$ so math-verify treats the whole string as the answer.
    return parse(f"$\\boxed{{{answer}}}$")


def grade_response(reference: str, response_text: str, finish_reason: str) -> dict:
    """Return {correct, grade_status, extraction, model_answer}."""
    if finish_reason == "length":
        return {"correct": False, "grade_status": "truncated", "extraction": "none", "model_answer": None}

    model_answer, extraction = extract_answer(response_text or "")
    if model_answer is None:
        return {"correct": False, "grade_status": "no_answer", "extraction": "none", "model_answer": None}

    gold = to_mathverify(reference)
    pred = to_mathverify(model_answer)
    if not gold or not pred:  # parse() returns an empty list when it can't read the LaTeX
        return {"correct": False, "grade_status": "parse_failed", "extraction": extraction,
                "model_answer": model_answer}

    # Order matters: math-verify expects (gold, prediction).
    return {"correct": bool(verify(gold, pred)), "grade_status": "ok", "extraction": extraction,
            "model_answer": model_answer}


# ---------------------------------------------------------------------------
# Full-run grading + report:  .venv/bin/python -m src.grade   (zero API calls)
# ---------------------------------------------------------------------------

def grade_full_run(cfg: dict):
    """Grade every cached eval response of the lineup + reference model.

    Returns one row per (model, problem), and saves it as the `eval_grades` table,
    which Stage 3 builds its per-problem table from.
    """
    registry = {m["name"]: m for m in cfg["models"]}
    names = cfg["lineup"]["ladder"] + [cfg["lineup"]["reference"]]
    version = cfg["full_run"]["prompt_version"]
    prompt = cfg["prompts"][version]

    with sqlite3.connect(PROJECT_ROOT / cfg["paths"]["db"]) as conn:
        problems = pd.read_sql("SELECT * FROM aime_problems WHERE split = ?", conn,
                               params=(cfg["full_run"]["split"],))
        rows = []
        for name in names:
            m = registry[name]
            # This model entry's cached responses (effort variants share an openrouter_id,
            # so match the full cache key).
            mine = pd.read_sql(
                """SELECT * FROM responses WHERE openrouter_id=? AND reasoning_effort=?
                   AND max_tokens=? AND prompt_version=?""", conn,
                params=(m["openrouter_id"], effort_of(m), max_tokens_for(m, prompt), version))
            mine["model"] = name
            rows.append(mine)
        # Stack all models' responses, then attach problem info. Inner merge keeps eval problems only.
        df = pd.concat(rows, ignore_index=True).merge(problems, on="problem_id")

        grades = [grade_response(r.reference_answer, r.response_text, r.finish_reason)
                  for r in df.itertuples()]
        df = pd.concat([df, pd.DataFrame(grades)], axis=1)  # grade columns side by side

        keep = ["model", "problem_id", "year", "era", "contest", "problem_number", "number_band",
                "reference_answer", "model_answer", "correct", "grade_status", "extraction",
                "finish_reason", "input_tokens", "output_tokens", "reasoning_tokens",
                "billed_cost", "provider"]
        df[keep].to_sql("eval_grades", conn, if_exists="replace", index=False)
    return df[keep]


def summarize(g: pd.DataFrame) -> pd.Series:
    """Per-group summary: the report columns, plus cost and reasoning tokens."""
    return pd.Series({
        "n": len(g),
        "accuracy": g["correct"].mean(),
        "cutoff_rate": (g["grade_status"] == "truncated").mean(),
        "fallback_rate": (g["extraction"] == "final_answer").mean(),  # DECISION: S2-6
        "no_answer": int((g["grade_status"] == "no_answer").sum()),
        "parse_failed": int((g["grade_status"] == "parse_failed").sum()),
        "mean_reason_tok": g["reasoning_tokens"].mean(),               # DECISION: S2-5 re-check
        "usd_per_1k": g["billed_cost"].mean() * 1000,
    })


def main():
    cfg = load_config()
    g = grade_full_run(cfg)
    order = cfg["lineup"]["ladder"] + [cfg["lineup"]["reference"]]
    pd.set_option("display.width", 220)

    # groupby(...).apply(summarize) = run summarize() on each model's rows, one output row each.
    print("=== Full run: per model (ladder cheapest -> top, then reference) ===")
    overall = g.groupby("model").apply(summarize).reindex(order)
    print(overall.round(4).to_string())

    print("\n=== Per model x era ===")
    by_era = g.groupby(["model", "era"]).apply(summarize)
    by_era = by_era.reindex(pd.MultiIndex.from_product([order, ["pre-2000", "2000-2019", "2020+"]]))
    print(by_era.round(4).to_string())

    print(f"\nGrades saved to the eval_grades table ({len(g)} rows).")


if __name__ == "__main__":
    main()
