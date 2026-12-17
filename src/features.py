"""Guard against the router seeing difficulty/source metadata.  DECISION: S1-11

MATH's level/subject and AIME's year/contest/problem number tell you how hard a problem
is or where it came from. A real router facing a new problem wouldn't know any of that,
so letting the classifiers see it would inflate the results.

These columns are allowed in exactly two places:
  - the "cheating" difficulty-only baseline router (trained in train.py, used in evaluate.py), and
  - the contamination check (accuracy by era).

train.py must call `check_router_features` on its feature column list before fitting.
(The difficulty-only baseline in train.py deliberately skips this check; see S3-6.)

The second half of this file turns problem text into router inputs: the cleaned text
the embedder sees, and a few cheap hand-made features.
"""
import math
import re

import pandas as pd


def check_router_features(feature_columns: list[str], cfg: dict) -> None:
    """Raise if any router feature is on the never-use list in config.yaml."""
    forbidden = set(cfg["never_router_features"])
    used = forbidden.intersection(feature_columns)
    if used:
        raise ValueError(
            f"Router features include difficulty/source metadata {sorted(used)}. "
            "These may only be used by the difficulty baseline and the contamination check."
        )


# ---------------------------------------------------------------------------
# Problem text -> router inputs. Everything below uses only the problem text,
# which a real router would have for any new problem.
# ---------------------------------------------------------------------------

# An Asymptote figure: "[asy] ...drawing code... [/asy]". Non-greedy so each block matches
# on its own; DOTALL because the code spans lines. All 40 eval problems with one close it.
ASY_BLOCK_RE = re.compile(r"\[asy\].*?\[/asy\]", re.DOTALL | re.IGNORECASE)

# What the embedder sees in place of the drawing code.
FIGURE_PLACEHOLDER = "[figure]"


def text_for_embedding(problem: str) -> str:
    """Problem text with Asymptote drawing code swapped for a short placeholder.  DECISION: S3-2

    The drawing code (up to ~2,000 characters of coordinates and draw() calls) would
    dominate the embedding of a ~300-character problem and could push the wording past the
    embedder's 512-token limit. The fact that a figure exists is kept twice: as the
    placeholder word and as the has_figure feature below.
    The *models* were sent the full text, code included; only the router's view changes.
    """
    text = ASY_BLOCK_RE.sub(FIGURE_PLACEHOLDER, problem)
    return " ".join(text.split())  # collapse the whitespace runs left behind


def cheap_features(problem: str) -> dict:
    """A few hand-made features that cost nothing to compute.  DECISION: S3-3"""
    text = text_for_embedding(problem)
    return {
        # Longer problems tend to be harder; log because 300 vs 600 chars matters more than 2,300 vs 2,600.
        "log_chars": math.log(len(text)),
        # Rough count of math expressions: each $...$ span has two dollar signs.
        "n_math_spans": text.count("$") // 2,
        "has_figure": int(bool(ASY_BLOCK_RE.search(problem))),
    }


def cheap_feature_table(problems: pd.DataFrame) -> pd.DataFrame:
    """One row per problem (indexed by problem_id) with the cheap_features columns."""
    rows = [cheap_features(text) for text in problems["problem"]]
    return pd.DataFrame(rows, index=problems["problem_id"])


# ---------------------------------------------------------------------------
# Cascade router inputs: features of a model's RESPONSE, not of the problem.
# I fixed these on 2026-12-16, before any cascade result was seen.  DECISION: S3-10
# A real cascade has these after paying for the call, so they're allowed router inputs.
# ---------------------------------------------------------------------------

# An AIME answer is an integer 0-999. Leading zeros ("025") are allowed; anything else
# ("58^\circ", "m+n=5", "f(84)=997") is not a plain integer, even if math-verify graded it right.
AIME_INTEGER_RE = re.compile(r"\d{1,3}")


def clean_answer(model_answer) -> str:
    """The extracted answer with surrounding whitespace and $ signs removed ('' if none)."""
    if model_answer is None or (isinstance(model_answer, float) and math.isnan(model_answer)):
        return ""
    return str(model_answer).strip().strip("$").strip()


def response_features(grades: pd.DataFrame, use_reasoning_tokens: bool) -> pd.DataFrame:
    """One row per problem (indexed by problem_id) from one model's graded responses.

    `grades` holds that model's rows from the eval_grades table.
    Reasoning tokens are only used for models that reason (always 0 for haiku@none).
    """
    answers = grades["model_answer"].map(clean_answer)
    features = pd.DataFrame(index=grades["problem_id"])
    # .to_numpy() copies values by position, since `features` has a different index.
    features["answer_extracted"] = ((grades["extraction"] != "none") & (answers != "")).astype(int).to_numpy()
    features["answer_is_aime_integer"] = answers.map(lambda a: int(bool(AIME_INTEGER_RE.fullmatch(a)))).to_numpy()
    features["hit_cutoff"] = (grades["finish_reason"] == "length").astype(int).to_numpy()
    # log1p(x) = log(1 + x): like log, but fine at 0. Long answers often mean the model struggled.
    features["log_output_tokens"] = grades["output_tokens"].map(math.log1p).to_numpy()
    if use_reasoning_tokens:
        features["log_reasoning_tokens"] = grades["reasoning_tokens"].fillna(0).map(math.log1p).to_numpy()
    return features
