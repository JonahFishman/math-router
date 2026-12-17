"""Train one classifier per ladder rung: P(this model answers correctly | problem text).

Run:  python -m src.train          (no API calls; needs src.grade and src.embed to have run)

The main leakage risk in this project lives here, so the rules are strict:  DECISION: S3-5
  - 5 outer folds split by problem. Every problem's prediction comes from a classifier
    that never saw that problem ("out-of-fold" predictions).
  - Everything that learns from data (feature scaling, and the choice of regularization
    strength C) happens inside the outer training fold only. C is chosen by a second,
    inner cross-validation on that training fold ("nested CV"), never on the full data.
  - The same folds are used for every rung, so on any given problem all three
    predictions come from classifiers trained on the same other problems.

Outputs (in data/router.db):
  router_table       one row per eval problem: correct_/cost_/p_/p_meta_ per rung, pc_ for the
                     cascade's accept-or-escalate classifiers (haiku, luna),
                     plus Sol's correct_/cost_ and the metadata columns (for evaluation only)
  classifier_report  one row per (rung, feature set): out-of-fold AUC with bootstrap CI, etc.
"""
import sqlite3

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.collect import effort_of, max_tokens_for
from src.config import PROJECT_ROOT, load_config
from src.features import cheap_feature_table, check_router_features, response_features

METADATA_COLUMNS = ["year", "contest", "problem_number", "era", "number_band"]


# ---------------------------------------------------------------------------
# 1. Build the per-problem table (labels, costs, metadata)
# ---------------------------------------------------------------------------

def load_problem_table(conn: sqlite3.Connection, cfg: dict) -> pd.DataFrame:
    """One row per eval problem with correct_<rung> (0/1) and cost_<rung> ($) for every model."""
    grades = pd.read_sql("SELECT model, problem_id, correct, billed_cost FROM eval_grades", conn)
    problems = pd.read_sql(
        "SELECT problem_id, problem, " + ", ".join(METADATA_COLUMNS)
        + " FROM aime_problems WHERE split = 'eval' ORDER BY problem_id", conn)

    table = problems.set_index("problem_id")
    short = cfg["lineup"]["short_names"]
    for model_name in cfg["lineup"]["ladder"] + [cfg["lineup"]["reference"]]:
        rows = grades[grades["model"] == model_name].set_index("problem_id")
        # Assigning a Series lines rows up by problem_id (the index), not by position.
        table[f"correct_{short[model_name]}"] = rows["correct"].astype(int)
        table[f"cost_{short[model_name]}"] = rows["billed_cost"]

    # Every eval problem must have a grade from every model; a gap would silently become NaN.
    assert not table.isna().any().any(), "missing grades: rerun src.collect / src.grade"
    return table


def assign_outer_folds(table: pd.DataFrame, cfg: dict) -> pd.Series:
    """Give every problem a fold number 0-4, the same for all rungs.  DECISION: S3-7

    Stratified on how many ladder rungs got the problem wrong (0, 1, or 2+), so each fold
    gets its share of the rare failures (Luna ~49, DeepSeek ~27). Without this, one fold
    could end up with almost no DeepSeek failures to learn from or test on.
    """
    rungs = [cfg["lineup"]["short_names"][m] for m in cfg["lineup"]["ladder"]]
    n_wrong = sum(1 - table[f"correct_{r}"] for r in rungs)
    strata = n_wrong.clip(upper=2)  # only 1 problem has all 3 wrong, too few for its own group

    splitter = StratifiedKFold(n_splits=cfg["training"]["n_outer_folds"],
                               shuffle=True, random_state=cfg["seed"])
    folds = pd.Series(-1, index=table.index, name="fold")
    # split() yields (train positions, test positions); we only need the test side to label folds.
    for fold_number, (_, test_positions) in enumerate(splitter.split(table, strata)):
        folds.iloc[test_positions] = fold_number
    return folds


# ---------------------------------------------------------------------------
# 2. Feature sets
# ---------------------------------------------------------------------------

def router_features(conn: sqlite3.Connection, table: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """What the real router sees: the text embedding plus a few cheap text features."""
    emb = pd.read_sql("SELECT * FROM embeddings", conn).set_index("problem_id")
    assert (emb["embed_model"] == cfg["embedding"]["model"]).all(), "embeddings are stale: rerun src.embed"
    emb = emb.drop(columns=["embed_model", "embed_revision"])

    cheap = cheap_feature_table(table.reset_index())
    # Join on problem_id, then keep exactly the eval problems in table order.
    features = emb.join(cheap).loc[table.index]
    check_router_features(list(features.columns), cfg)  # refuses year, problem_number, ... (S1-11)
    return features


def metadata_features(table: pd.DataFrame) -> pd.DataFrame:
    """The "cheating" difficulty-only baseline: problem number + era, nothing from the text.  DECISION: S3-6

    Deliberately NOT passed through check_router_features: this is the reference that
    tests whether the embedding learns more than "late problems are hard".
    """
    features = pd.DataFrame({"problem_number": table["problem_number"]}, index=table.index)
    # One 0/1 column per era (era_2000-2019, era_2020+, era_pre-2000).
    era_columns = pd.get_dummies(table["era"], prefix="era", dtype=int)
    return features.join(era_columns)


# ---------------------------------------------------------------------------
# 3. Nested cross-validation -> out-of-fold predictions
# ---------------------------------------------------------------------------

def make_classifier(cfg: dict) -> GridSearchCV:
    """Scaler + logistic regression, with C picked by an inner CV on the training data only.

    The Pipeline matters: inside GridSearchCV the scaler is re-fit on each inner training
    split, so not even the scaling sees the inner validation problems.
    No class_weight: we want honest probabilities for the routing threshold.  DECISION: S3-4
    """
    tr = cfg["training"]
    pipeline = Pipeline([
        ("scale", StandardScaler()),
        ("logreg", LogisticRegression(max_iter=5000)),
    ])
    inner_cv = StratifiedKFold(n_splits=tr["n_inner_folds"], shuffle=True, random_state=cfg["seed"])
    # After trying every C, GridSearchCV refits the pipeline on the whole outer training fold
    # with the best C; that refit model is what predicts the held-out fold.
    return GridSearchCV(pipeline, {"logreg__C": tr["C_grid"]}, cv=inner_cv,
                        scoring=tr["inner_scoring"])


def out_of_fold_predictions(X: pd.DataFrame, y: pd.Series, folds: pd.Series, cfg: dict):
    """P(correct) for every problem from a classifier that never saw it, plus the C chosen per fold."""
    predictions = pd.Series(np.nan, index=X.index)
    base_rate_predictions = pd.Series(np.nan, index=X.index)
    chosen_C = []
    for fold_number in sorted(folds.unique()):
        test = folds == fold_number   # True for the problems held out in this fold
        train = ~test

        classifier = make_classifier(cfg)
        classifier.fit(X[train], y[train])
        # predict_proba gives one column per class [P(wrong), P(correct)]; keep P(correct).
        predictions[test] = classifier.predict_proba(X[test])[:, 1]
        chosen_C.append(classifier.best_params_["logreg__C"])

        # Reference with no features at all: predict the training fold's accuracy for everyone.
        base_rate_predictions[test] = y[train].mean()
    return predictions, base_rate_predictions, chosen_C


# ---------------------------------------------------------------------------
# 4. How learnable is each routing decision? (AUC with a bootstrap CI)
# ---------------------------------------------------------------------------

def bootstrap_aucs(y: np.ndarray, p: np.ndarray, cfg: dict) -> np.ndarray:
    """AUC on each of n_bootstrap resamples of the problems (drawn with replacement).  DECISION: S3-8

    The random generator restarts from the config seed on every call, so every
    classifier is scored on the SAME resamples. Subtracting two of these arrays gives a
    "paired" difference: both classifiers judged on the same problems each time.
    This covers which problems we happened to test on, not retraining; see DECISIONS S3-8.
    """
    rng = np.random.default_rng(cfg["seed"])
    n = len(y)
    aucs = []
    for _ in range(cfg["training"]["n_bootstrap"]):
        sample = rng.integers(0, n, size=n)  # n random row positions, repeats allowed
        if y[sample].min() == y[sample].max():
            continue  # one class only: no AUC. Depends only on y, so every classifier skips the same ones.
        aucs.append(roc_auc_score(y[sample], p[sample]))
    return np.array(aucs)


def ci95(values: np.ndarray) -> tuple[float, float]:
    """Percentile 95% interval: the values below which 2.5% and 97.5% of resamples fall."""
    low, high = np.percentile(values, [2.5, 97.5])
    return float(low), float(high)


def brier_skill(y, p, p_base) -> float:
    """1 - Brier(model) / Brier(base rate). Above 0 = better probabilities than knowing only the average."""
    return 1 - brier_score_loss(y, p) / brier_score_loss(y, p_base)


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def report_row(model_name, feature_set, y, p, p_base, C, meta_samples, cfg) -> dict:
    """One line of the classifier report: AUC + CI, paired difference vs the metadata baseline, calibration."""
    samples = bootstrap_aucs(y.to_numpy(), p.to_numpy(), cfg)
    auc_lo, auc_hi = ci95(samples)
    diff_lo, diff_hi = ci95(samples - meta_samples)
    return {
        "model": model_name, "features": feature_set, "n_wrong": int((1 - y).sum()),
        "auc": roc_auc_score(y, p), "auc_lo": auc_lo, "auc_hi": auc_hi,
        "minus_meta_lo": diff_lo, "minus_meta_hi": diff_hi,
        "brier_skill": brier_skill(y, p, p_base),
        "mean_p": p.mean(), "accuracy": y.mean(),
        "C_per_fold": ", ".join(f"{c:g}" for c in C),
    }


# ---------------------------------------------------------------------------
# 5. Cascade router (added after Stage 3; features pre-specified)  DECISION: S3-10
# ---------------------------------------------------------------------------

def load_grades(conn: sqlite3.Connection, model_name: str, table: pd.DataFrame) -> pd.DataFrame:
    """One model's graded responses, in the same problem order as `table`."""
    grades = pd.read_sql("SELECT * FROM eval_grades WHERE model = ?", conn, params=(model_name,))
    return grades.set_index("problem_id").loc[table.index].reset_index()


def cascade_features(conn, table, model_name: str, cfg: dict) -> pd.DataFrame:
    """Features of this rung's own response, used to decide whether to accept it or escalate."""
    model_cfg = next(m for m in cfg["models"] if m["name"] == model_name)
    reasons = model_cfg.get("reasoning_effort") != "none"  # haiku@none never reasons
    features = response_features(load_grades(conn, model_name, table), use_reasoning_tokens=reasons)
    check_router_features(list(features.columns), cfg)
    return features.loc[table.index]


# "The known answer is 197": the model citing a remembered answer. EXPLORATORY ONLY:
# I ruled it out as a cascade feature; it's reported in its own labeled report row
# and never reaches router_table or any routing curve.
KNOWN_ANSWER_RE = r"known (?:AIME )?answer|standard answer"


def exploratory_known_answer_feature(conn, table, model_name: str, cfg: dict) -> pd.Series:
    """1 if this model's response text mentions a known/standard answer, else 0."""
    model_cfg = next(m for m in cfg["models"] if m["name"] == model_name)
    rows = pd.read_sql(
        "SELECT problem_id, response_text FROM responses "
        "WHERE openrouter_id = ? AND reasoning_effort = ? AND max_tokens = ? AND prompt_version = ?",
        conn, params=(model_cfg["openrouter_id"], effort_of(model_cfg),
                      max_tokens_for(model_cfg, cfg["prompts"][cfg["full_run"]["prompt_version"]]),
                      cfg["full_run"]["prompt_version"]))
    cites = rows.set_index("problem_id")["response_text"].str.contains(KNOWN_ANSWER_RE, case=False, regex=True)
    return cites.loc[table.index].astype(int)


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main() -> None:
    cfg = load_config()
    conn = sqlite3.connect(PROJECT_ROOT / cfg["paths"]["db"])

    table = load_problem_table(conn, cfg)
    table["fold"] = assign_outer_folds(table, cfg)
    X_router = router_features(conn, table, cfg)
    X_meta = metadata_features(table)
    print(f"{len(table)} eval problems, {X_router.shape[1]} router features, "
          f"{X_meta.shape[1]} metadata features, {table['fold'].nunique()} folds")

    ladder = cfg["lineup"]["ladder"]
    report_rows = []
    for model_name in ladder:
        rung = cfg["lineup"]["short_names"][model_name]
        y = table[f"correct_{rung}"]
        print(f"--- {model_name}: {int((1 - y).sum())} wrong of {len(y)} ---")

        p_router, p_base, C_router = out_of_fold_predictions(X_router, y, table["fold"], cfg)
        p_meta, _, C_meta = out_of_fold_predictions(X_meta, y, table["fold"], cfg)
        table[f"p_{rung}"] = p_router
        table[f"p_meta_{rung}"] = p_meta
        meta_samples = bootstrap_aucs(y.to_numpy(), p_meta.to_numpy(), cfg)
        report_rows.append(report_row(model_name, "text", y, p_router, p_base, C_router, meta_samples, cfg))
        report_rows.append(report_row(model_name, "metadata", y, p_meta, p_base, C_meta, meta_samples, cfg))

        # The cascade needs a classifier for every rung except the top one, whose answer
        # is always accepted. Same folds, same nested CV, no class weights.
        if model_name != ladder[-1]:
            X_cascade = cascade_features(conn, table, model_name, cfg)
            p_cascade, _, C_cascade = out_of_fold_predictions(X_cascade, y, table["fold"], cfg)
            table[f"pc_{rung}"] = p_cascade
            report_rows.append(report_row(model_name, "cascade", y, p_cascade, p_base, C_cascade,
                                          meta_samples, cfg))

            # EXPLORATORY (not used anywhere downstream): does "known answer" add anything?
            X_explore = X_cascade.assign(cites_known_answer=exploratory_known_answer_feature(
                conn, table, model_name, cfg))
            p_explore, _, C_explore = out_of_fold_predictions(X_explore, y, table["fold"], cfg)
            report_rows.append(report_row(model_name, "EXPLORATORY cascade+known_answer", y, p_explore,
                                          p_base, C_explore, meta_samples, cfg))

    report = pd.DataFrame(report_rows)
    with pd.option_context("display.width", 250, "display.float_format", "{:.3f}".format):
        print("\n=== Out-of-fold classifier quality (AUC: 0.5 = no better than chance) ===")  # DECISION: S3-9
        print("minus_meta_lo/hi: 95% CI of (this AUC - metadata AUC) on the same resamples")
        print(report.to_string(index=False))

    out = table.drop(columns=["problem"]).reset_index()
    out.to_sql("router_table", conn, if_exists="replace", index=False)
    report.to_sql("classifier_report", conn, if_exists="replace", index=False)
    print(f"\nSaved router_table ({len(out)} rows, {len(out.columns)} columns) and classifier_report.")


if __name__ == "__main__":
    main()
