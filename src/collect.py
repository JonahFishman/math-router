"""Call models through OpenRouter, cache every response in SQLite, and enforce the spend cap.

The three rules this file exists to enforce (from the project rules):
  1. Never pay for the same call twice: every response is cached by
     (openrouter_id, reasoning_effort, max_tokens, problem_id, prompt_version),
     and a cached call is never re-sent.
  2. Never go over the spend limit: before each call we check that
        money already spent + money reserved by calls in flight + this call's worst case
     stays under the limit. "Worst case" = the call uses all of max_tokens.
  3. Never print or store the API key.
"""

import os
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import httpx
import pandas as pd
from dotenv import load_dotenv

from src.config import PROJECT_ROOT

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"


class BudgetExceeded(Exception):
    """Raised when the next call could push total spend over the limit."""


# ---------------------------------------------------------------------------
# Database
# ---------------------------------------------------------------------------

CREATE_RESPONSES_TABLE = """
CREATE TABLE IF NOT EXISTS responses (
    openrouter_id    TEXT NOT NULL,
    reasoning_effort TEXT NOT NULL,  -- 'default' if no reasoning setting was sent  (REVIEW: S2-5)
    max_tokens       INTEGER NOT NULL, -- the output limit actually sent             (REVIEW: S2-10)
    problem_id       TEXT NOT NULL,
    prompt_version   TEXT NOT NULL,
    provider         TEXT,      -- which host actually served the call
    response_text    TEXT,      -- the visible answer
    reasoning_text   TEXT,      -- hidden reasoning, if the API returns it
    finish_reason    TEXT,      -- 'stop' = finished normally, 'length' = hit max_tokens
    input_tokens     INTEGER,
    output_tokens    INTEGER,   -- includes reasoning tokens
    reasoning_tokens INTEGER,
    billed_cost      REAL,      -- what OpenRouter actually charged (used for the spend cap)
    latency_s        REAL,
    created_at       TEXT DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (openrouter_id, reasoning_effort, max_tokens, problem_id, prompt_version)
)
"""


def open_db(cfg: dict) -> sqlite3.Connection:
    # check_same_thread=False lets worker threads share this connection;
    # we guard every write with a lock, so only one thread writes at a time.
    conn = sqlite3.connect(PROJECT_ROOT / cfg["paths"]["db"], check_same_thread=False)
    migrate_cache_key(conn, cfg)
    conn.execute(CREATE_RESPONSES_TABLE)
    return conn


def migrate_cache_key(conn, cfg: dict) -> None:
    """One-time upgrade (2026-12-16): add reasoning_effort and max_tokens to the cache key.

    Responses saved before this change were all made with no reasoning setting, and with the
    max_tokens their prompt version + model cap implied, so we can fill both in exactly.
    Does nothing if the table is already in the new format (or doesn't exist yet).
    """
    columns = [row[1] for row in conn.execute("PRAGMA table_info(responses)")]
    if not columns or "max_tokens" in columns:
        return
    print("Migrating response cache to the new cache key (reasoning_effort, max_tokens)...")
    conn.execute("ALTER TABLE responses RENAME TO responses_old")
    conn.execute(CREATE_RESPONSES_TABLE)
    models = {m["openrouter_id"]: m for m in cfg["models"] if "reasoning_effort" not in m}
    old = conn.execute("SELECT * FROM responses_old").fetchall()
    names = [d[0] for d in conn.execute("SELECT * FROM responses_old").description]
    for values in old:
        row = dict(zip(names, values))
        row["reasoning_effort"] = "default"
        row["max_tokens"] = max_tokens_for(models[row["openrouter_id"]], cfg["prompts"][row["prompt_version"]])
        cols = ", ".join(row)
        conn.execute(f"INSERT INTO responses ({cols}) VALUES ({', '.join('?' * len(row))})", list(row.values()))
    conn.execute("DROP TABLE responses_old")
    conn.commit()
    print(f"  migrated {len(old)} responses")


def total_spend(conn: sqlite3.Connection) -> float:
    """Total money spent, summed over every response ever saved."""
    (spent,) = conn.execute("SELECT COALESCE(SUM(billed_cost), 0) FROM responses").fetchone()
    return spent


def effort_of(model: dict) -> str:
    """The reasoning effort we send for this model entry ('default' = send nothing)."""
    return model.get("reasoning_effort", "default")


def get_cached(conn, model: dict, prompt: dict, problem_id: str, prompt_version: str) -> bool:
    row = conn.execute(
        """SELECT 1 FROM responses WHERE openrouter_id=? AND reasoning_effort=? AND max_tokens=?
           AND problem_id=? AND prompt_version=?""",
        (model["openrouter_id"], effort_of(model), max_tokens_for(model, prompt), problem_id, prompt_version),
    ).fetchone()
    return row is not None


# ---------------------------------------------------------------------------
# One API call
# ---------------------------------------------------------------------------

def max_tokens_for(model: dict, prompt: dict) -> int:
    """The prompt version's max_tokens, unless the model's host allows less.

    REVIEW: S2-10 - e.g. DeepInfra caps llama-3.1-8b at 16,384 output tokens, so a
    32k request is rejected outright. Such models get `max_tokens_cap` in config.
    """
    return min(prompt["max_tokens"], model.get("max_tokens_cap", prompt["max_tokens"]))


def build_request(model: dict, problem_text: str, prompt: dict, cfg: dict) -> dict:
    """`prompt` is one entry of cfg["prompts"] (template + max_tokens)."""
    col = cfg["collection"]
    body = {
        "model": model["openrouter_id"],
        "messages": [
            {"role": "user", "content": prompt["template"].replace("{problem}", problem_text)}
        ],
        "max_tokens": max_tokens_for(model, prompt),
        # REVIEW: S1-7 - always use the same host for a model, never silently switch.
        "provider": {"order": [model["provider"]], "allow_fallbacks": False},
        # Ask OpenRouter to include the billed cost in the response.
        "usage": {"include": True},
    }
    # REVIEW: S2-2 - many newer models reject temperature, so only send it where supported.
    if model.get("temperature_supported", False):
        body["temperature"] = col["temperature"]
    # REVIEW: S2-5 - effort variants (e.g. "low", "none") are separate entries in the model
    # registry. Default entries send no reasoning setting at all.
    if "reasoning_effort" in model:
        body["reasoning"] = {"effort": model["reasoning_effort"]}
    return body


def worst_case_cost(model: dict, problem_text: str, prompt: dict) -> float:
    """Most this call could cost: generously estimated input + the full max_tokens of output."""
    # ~1 token per 3 characters is a generous over-estimate for English + LaTeX.
    est_input_tokens = (len(prompt["template"]) + len(problem_text)) / 3
    return (
        est_input_tokens * model["price_in_per_m"]
        + max_tokens_for(model, prompt) * model["price_out_per_m"]
    ) / 1e6


class RateLimiter:
    """Space out calls to one model so we stay under its requests-per-minute limit.

    Simple rule: each call must start at least 60/rpm seconds after the previous one
    to the same model. Threads ask `wait_turn()` before calling; it sleeps if needed.
    """

    def __init__(self, rpm: float):
        self.min_gap_s = 60.0 / rpm
        self.next_free = 0.0  # earliest time the next call may start
        self.lock = threading.Lock()

    def wait_turn(self):
        with self.lock:
            now = time.time()
            start_at = max(now, self.next_free)
            self.next_free = start_at + self.min_gap_s  # book our slot
        time.sleep(start_at - now)


MAX_ATTEMPTS = 6


def call_openrouter(body: dict, api_key: str, timeout_s: float, limiter: RateLimiter) -> tuple[dict, float]:
    """Send one request, retrying on rate limits / server errors. Returns (json, latency)."""
    headers = {"Authorization": f"Bearer {api_key}"}
    for attempt in range(MAX_ATTEMPTS):
        limiter.wait_turn()  # retries count against the rate limit too
        start = time.time()
        try:
            r = httpx.post(OPENROUTER_URL, json=body, headers=headers, timeout=timeout_s)
        except httpx.TransportError as e:
            error = f"network error: {e!r}"
        else:
            latency = time.time() - start
            if r.status_code == 200:
                data = r.json()
                # OpenRouter sometimes returns HTTP 200 with an error inside the body.
                if "error" not in data:
                    return data, latency
                error = f"error in body: {data['error']}"
            elif r.status_code in (429, 500, 502, 503, 504):
                error = f"HTTP {r.status_code}: {r.text[:150]}"
            else:
                # 4xx errors like a bad model id won't fix themselves, so don't retry.
                raise RuntimeError(f"HTTP {r.status_code}: {r.text[:500]}")
        # Back off: 10s, 20s, 40s, 80s, 120s (capped).
        wait = min(10 * 2**attempt, 120)
        print(f"  retry in {wait}s ({error})")
        time.sleep(wait)
    raise RuntimeError(f"gave up after {MAX_ATTEMPTS} attempts: {error}")


def parse_response(data: dict) -> dict:
    """Pull the fields we store out of OpenRouter's JSON."""
    choice = data["choices"][0]
    usage = data.get("usage", {})
    details = usage.get("completion_tokens_details") or {}
    return {
        "provider": data.get("provider"),
        "response_text": choice["message"].get("content") or "",
        "reasoning_text": choice["message"].get("reasoning"),
        "finish_reason": choice.get("finish_reason"),
        "input_tokens": usage.get("prompt_tokens"),
        "output_tokens": usage.get("completion_tokens"),
        "reasoning_tokens": details.get("reasoning_tokens") or 0,
        "billed_cost": usage.get("cost"),
    }


# ---------------------------------------------------------------------------
# Many calls, with cache + budget
# ---------------------------------------------------------------------------

def collect(conn, models: list[dict], problems: list[dict], cfg: dict, prompt_version: str,
            spend_limit: float) -> None:
    """Make sure every (model, problem) pair has a cached response.

    `problems` is a list of dicts with problem_id and problem.
    `spend_limit` is the most total recorded spend may reach; it is never allowed
    above the global cap in config.
    """
    load_dotenv(PROJECT_ROOT / ".env")
    api_key = os.environ["OPENROUTER_API_KEY"]  # never printed
    col = cfg["collection"]
    spend_limit = min(spend_limit, col["spend_cap_usd"])
    prompt = cfg["prompts"][prompt_version]

    # Work list: only pairs not already in the cache.
    # Ordered problem by problem (all models for problem 1, then problem 2, ...), so the
    # per-model rate limiters run side by side instead of one model at a time.
    todo = [
        (m, p)
        for p in problems
        for m in models
        if not get_cached(conn, m, prompt, p["problem_id"], prompt_version)
    ]
    print(f"{len(todo)} calls to make ({len(models) * len(problems) - len(todo)} already cached). "
          f"Spent so far: ${total_spend(conn):.4f}, limit ${spend_limit:.2f}")

    # One rate limiter per model. rpm comes from the model's config entry, else the default.
    limiters = {m["openrouter_id"]: RateLimiter(m.get("rate_limit_rpm", col["default_rate_limit_rpm"]))
                for m in models}

    lock = threading.Lock()
    # A Condition lets a thread sleep until another thread says "something changed".
    # It shares `lock`, so holding one means holding the other.
    budget_changed = threading.Condition(lock)
    reserved = {"usd": 0.0}  # money set aside for calls currently in flight
    stop = threading.Event()  # set once the budget is hit, so no new calls start

    def run_one(model, problem):
        if stop.is_set():
            return False  # budget already hit: skip without calling
        worst = worst_case_cost(model, problem["problem"], prompt)
        with budget_changed:
            while True:
                if stop.is_set():
                    return False
                spent = total_spend(conn)
                # Even with nothing else running, this call could go over: stop for good.
                if spent + worst > spend_limit:
                    stop.set()
                    raise BudgetExceeded(
                        f"next call ({model['name']}, worst case ${worst:.4f}) could exceed ${spend_limit:.2f}"
                    )
                # Fits once in-flight calls are counted too: reserve our worst case and go.
                if spent + reserved["usd"] + worst <= spend_limit:
                    break
                # Only doesn't fit because of calls in flight: wait for one to finish
                # (it will release its reservation, usually much more than it actually cost).
                budget_changed.wait()
            reserved["usd"] += worst

        try:
            data, latency = call_openrouter(build_request(model, problem["problem"], prompt, cfg),
                                            api_key, col["request_timeout_s"],
                                            limiters[model["openrouter_id"]])
            row = parse_response(data)
            if row["billed_cost"] is None:
                # Fallback if OpenRouter didn't report cost: compute it from list prices.
                row["billed_cost"] = (row["input_tokens"] * model["price_in_per_m"]
                                      + row["output_tokens"] * model["price_out_per_m"]) / 1e6
            with lock:
                conn.execute(
                    """INSERT OR REPLACE INTO responses
                       (openrouter_id, reasoning_effort, max_tokens, problem_id, prompt_version,
                        provider, response_text, reasoning_text, finish_reason, input_tokens,
                        output_tokens, reasoning_tokens, billed_cost, latency_s)
                       VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                    (model["openrouter_id"], effort_of(model), max_tokens_for(model, prompt),
                     problem["problem_id"], prompt_version,
                     row["provider"], row["response_text"], row["reasoning_text"],
                     row["finish_reason"], row["input_tokens"], row["output_tokens"],
                     row["reasoning_tokens"], row["billed_cost"], latency),
                )
                conn.commit()  # commit each row so a crash never loses a paid-for answer
        finally:
            with budget_changed:
                reserved["usd"] -= worst
                budget_changed.notify_all()  # wake any thread waiting for budget room
        return True

    done = 0
    failures = 0
    skipped = 0
    with ThreadPoolExecutor(max_workers=col["max_parallel_calls"]) as pool:
        futures = [pool.submit(run_one, m, p) for m, p in todo]
        for fut in as_completed(futures):
            try:
                if fut.result():
                    done += 1
                else:
                    skipped += 1
            except BudgetExceeded as e:
                print(f"  BUDGET STOP: {e}")
            except Exception as e:  # one bad call shouldn't kill the run; it's retried next time
                failures += 1
                print(f"  call failed: {e}")
            if done and done % 25 == 0:
                # Take the lock: workers write on this same connection, and an unguarded
                # read here crashed the full run once (sqlite cursors aren't thread-safe).
                with lock:
                    spent_now = total_spend(conn)
                print(f"  {done}/{len(todo)} done, spent ${spent_now:.4f}")

    print(f"Finished: {done} calls ok, {failures} failed, {skipped} skipped (budget). Total spent: ${total_spend(conn):.4f}")


# ---------------------------------------------------------------------------
# Full run: the fixed lineup + reference model on the eval set
# ---------------------------------------------------------------------------

def eval_problems(cfg: dict) -> list[dict]:
    """The AIME evaluation problems (everything except the 40 screen problems)."""
    with sqlite3.connect(PROJECT_ROOT / cfg["paths"]["db"]) as conn:
        df = pd.read_sql("SELECT * FROM aime_problems WHERE split = ?", conn,
                         params=(cfg["full_run"]["split"],))
    return df.to_dict("records")


def main():
    """Collect every (lineup model, eval problem) pair that isn't cached yet.

    Safe to rerun: cached pairs are skipped, so adding problems later (e.g. restoring
    figure problems) only pays for the new ones.
    """
    from src.config import load_config
    cfg = load_config()
    registry = {m["name"]: m for m in cfg["models"]}
    ladder = [registry[name] for name in cfg["lineup"]["ladder"]]
    reference = registry[cfg["lineup"]["reference"]]

    conn = open_db(cfg)
    problems = eval_problems(cfg)
    spend_limit = total_spend(conn) + cfg["full_run"]["budget_usd"]
    print(f"Full run: {len(problems)} eval problems; new-spend budget ${cfg['full_run']['budget_usd']:.2f} "
          f"(stop at total ${spend_limit:.2f})")

    # Ladder first, reference last: if the budget runs out, the ladder data is complete.
    collect(conn, ladder, problems, cfg, cfg["full_run"]["prompt_version"], spend_limit)
    collect(conn, [reference], problems, cfg, cfg["full_run"]["prompt_version"], spend_limit)


if __name__ == "__main__":
    main()
