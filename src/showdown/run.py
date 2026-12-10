"""Run contestants on a dataset (HARNESS_SPEC §6).

    uv run python -m showdown.run --dataset smoke
    uv run python -m showdown.run --dataset smoke --contestants vader,claude_haiku_55 --runs 0
    uv run python -m showdown.run --dataset smoke --latency
    uv run python -m showdown.run --dataset smoke --dry-run

Only ``smoke`` runs until the freeze gate exists and passes (Phase 4). Writes:

* ``outputs/predictions/<dataset>/<contestant>__run<k>.csv`` (``__latency.csv`` for the
  latency pass): one row per item, no text, only its SHA-256;
* ``outputs/cache/<contestant>/<key>.json``: one record per call (the per-call log);
* ``outputs/logs/<UTC time>__<dataset>.json``: machine, versions, device, settings,
  totals and spend.

Non-LLM contestants are deterministic and run once (run 0). The latency pass runs
every selected contestant at concurrency 1 on the latency sample (D12): the whole
smoke set, or the seeded 100-item sample of the fresh set.
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from showdown.cache import Cache
from showdown.common import ROOT, atomic_write_json, load_env, load_yaml, rel, utc_now, utf8_stdio
from showdown.contestants.base import PRED_COLUMNS, FatalError, Prediction, RunContext
from showdown.contestants.registry import ORDER, build
from showdown.datasets import DATASETS, FreezeGateError, Item, load_items
from showdown.pricing import load_prices
from showdown.prompts import load_prompt
from showdown.runinfo import environment

OUTPUTS = ROOT / "outputs"


def latency_sample(items: list[Item], seed: int, n: int) -> list[Item]:
    """Seeded sample for the official latency pass (D12). Ids are sorted first so the
    draw doesn't depend on file order."""
    if len(items) <= n:
        return list(items)
    ordered = sorted(items, key=lambda it: (len(it.id), it.id))
    idx = np.random.default_rng(seed).choice(len(ordered), size=n, replace=False)
    return [ordered[i] for i in sorted(idx)]


def write_predictions(path: Path, preds: list[Prediction]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".csv.tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=PRED_COLUMNS, lineterminator="\n")
        w.writeheader()
        for p in preds:
            row = p.row()
            for k in ("confidence", "cost_usd", "cost_usd_actual", "latency_ms"):
                if isinstance(row[k], float):
                    row[k] = repr(row[k])
            w.writerow(row)
    tmp.replace(path)


def summarise(cid: str, run_index, preds: list[Prediction]) -> dict:
    new = [p for p in preds if not p.from_cache and not p.error]
    return {
        "contestant": cid,
        "run_index": run_index,
        "items": len(preds),
        "cached": sum(p.from_cache for p in preds),
        "new_calls": len(new),
        "transport_failed": sum(bool(p.error) for p in preds),
        "parse_failures": sum((not p.parse_ok) and not p.error for p in preds),
        "retries": sum(max(p.attempts - 1, 0) for p in preds),
        "new_input_tokens": sum(p.input_tokens for p in new),
        "new_output_tokens": sum(p.output_tokens for p in new),
        "new_reasoning_tokens": sum(p.reasoning_tokens for p in new),
        "new_cost_usd_list": sum(p.cost_usd for p in new),
        "new_cost_usd_actual": sum(p.cost_usd_actual for p in new),
        "all_cost_usd_list": sum(p.cost_usd for p in preds),
    }


def print_summary(rows: list[dict], log=print) -> None:
    log("")
    log(f"{'contestant':<22}{'run':>8}{'items':>6}{'cached':>7}{'new':>5}{'parse_fail':>11}"
        f"{'in_tok':>9}{'out_tok':>9}{'(reason)':>9}{'list $':>10}{'actual $':>10}")
    for r in rows:
        log(f"{r['contestant']:<22}{str(r['run_index']):>8}{r['items']:>6}{r['cached']:>7}{r['new_calls']:>5}"
            f"{r['parse_failures']:>11}{r['new_input_tokens']:>9}{r['new_output_tokens']:>9}"
            f"{r['new_reasoning_tokens']:>9}{r['new_cost_usd_list']:>10.4f}{r['new_cost_usd_actual']:>10.4f}")
    tot_l = sum(r["new_cost_usd_list"] for r in rows)
    tot_a = sum(r["new_cost_usd_actual"] for r in rows)
    tok_i = sum(r["new_input_tokens"] for r in rows)
    tok_o = sum(r["new_output_tokens"] for r in rows)
    log(f"Spend this invocation (new calls only): {tok_i} input + {tok_o} output tokens, "
        f"${tot_l:.4f} at list price, ${tot_a:.4f} actual.")
    failed = sum(r["transport_failed"] for r in rows)
    if failed:
        log(f"{failed} item(s) failed on transport errors and were NOT cached; run the same command again.")


def run(dataset: str, contestant_ids: list[str], runs: list[int], *, latency: bool = False,
        ctx: RunContext | None = None, out_root: Path = OUTPUTS, items: list[Item] | None = None,
        dry_run: bool = False, log=print) -> dict:
    config = load_yaml("config/contestants.yaml")
    prompt = load_prompt(config["llm_protocol"]["prompt_version"])
    if items is None:
        items = load_items(dataset)   # raises FreezeGateError for fresh/phrasebank
    if ctx is None:
        ctx = RunContext(dataset=dataset, cache=Cache(), prices=load_prices(), env=load_env())
    ctx.log = log
    if latency:
        n = load_yaml("config/datasets.yaml")["fresh"]["latency_sample_n"]
        seed = load_yaml("config/seeds.yaml")["seeds"]["latency_sample"]
        items = latency_sample(items, seed, n)
    contestants = build(contestant_ids, config, ctx, prompt)

    if dry_run:
        for c in contestants:
            for r in (["latency"] if latency else (runs if c.kind == "llm" else [0])):
                log(f"{c.id}: run {r}: {len(items)} items (cache is checked after setup)")
        return {"dry_run": True}

    started = utc_now()
    summary: list[dict] = []
    described = []
    for c in contestants:
        log(f"{c.id}: setting up")
        c.setup()
        indices = ["latency"] if latency else (runs if c.kind == "llm" else [0])
        if latency:
            c.warmup()
        for r in indices:
            log(f"{c.id}: run {r} on {len(items)} {dataset} items")
            preds = c.run(items, r, concurrency=1 if latency else None)
            name = f"{c.id}__latency.csv" if r == "latency" else f"{c.id}__run{r}.csv"
            write_predictions(out_root / "predictions" / dataset / name, preds)
            summary.append(summarise(c.id, r, preds))
        described.append(c.describe())

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_log = {
        "started_utc": started,
        "finished_utc": utc_now(),
        "dataset": dataset,
        "n_items": len(items),
        "latency_pass": latency,
        "concurrency": 1 if latency else ctx.concurrency,
        "claude_transport": ctx.claude_transport,
        "prompt": {"version": prompt.version, "sha256": prompt.sha256},
        "environment": environment(),
        "contestants": described,
        "summary": summary,
        "totals": {
            "new_cost_usd_list": sum(s["new_cost_usd_list"] for s in summary),
            "new_cost_usd_actual": sum(s["new_cost_usd_actual"] for s in summary),
            "transport_failed": sum(s["transport_failed"] for s in summary),
        },
    }
    log_path = out_root / "logs" / f"{stamp}__{dataset}{'__latency' if latency else ''}.json"
    atomic_write_json(log_path, run_log)
    print_summary(summary, log)
    log(f"Run log: {rel(log_path)}")
    return run_log


def main(argv: list[str] | None = None) -> int:
    utf8_stdio()
    ap = argparse.ArgumentParser(prog="python -m showdown.run", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, choices=DATASETS)
    ap.add_argument("--contestants", default="all", help="comma-separated ids, or 'all'")
    ap.add_argument("--runs", default="0", help="LLM run indices, e.g. 0 or 0,1,2 (non-LLMs always run 0)")
    ap.add_argument("--latency", action="store_true", help="official latency pass (concurrency 1)")
    ap.add_argument("--concurrency", type=int, default=8, help="parallel API calls per contestant (default 8)")
    ap.add_argument("--claude-transport", choices=["sync", "batch"], default=None,
                    help="default: batch for scored fresh/phrasebank runs, sync otherwise")
    ap.add_argument("--device", choices=["cuda", "mps", "cpu"], default=None,
                    help="FinBERT device override, smoke set only (default: cuda, required)")
    ap.add_argument("--dry-run", action="store_true", help="make no calls; list what would run")
    a = ap.parse_args(argv)

    ids = ORDER if a.contestants == "all" else [s.strip() for s in a.contestants.split(",") if s.strip()]
    runs = [int(x) for x in a.runs.split(",")]
    transport = a.claude_transport or ("batch" if a.dataset != "smoke" and not a.latency else "sync")
    try:
        env = {} if a.dry_run else load_env()   # a dry run never reads .env
        ctx = RunContext(dataset=a.dataset, cache=Cache(), prices=load_prices(), env=env,
                         concurrency=max(1, a.concurrency), device=a.device, claude_transport=transport)
        result = run(a.dataset, ids, runs, latency=a.latency, ctx=ctx, dry_run=a.dry_run)
    except FreezeGateError as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return 2
    except FatalError as e:
        print(f"STOPPED: {e}", file=sys.stderr)
        return 1
    return 1 if result.get("totals", {}).get("transport_failed") else 0


if __name__ == "__main__":
    sys.exit(main())
