"""Draw the second-labeller and relabel samples (HARNESS_SPEC §9).

Both are drawn from the scored set only: rows labelled Positive, Neutral or Negative
whose notes don't mark them as the separate challenge set (pre-registration, "Human
reference"). Seeds come from config/seeds.yaml. Run once, after main labelling is
finished; existing samples are never overwritten without --force.

Writes:
  data/fresh/samples/second_ids.txt     100 ids                       (public)
  data/fresh/samples/relabel_ids.txt    10% of the scored set          (public)
  data/fresh/samples/samples.json       seeds, frame size, input hash  (public)
  data/fresh/private/second_packet.csv  id, ticker, headline for the second labeller (private)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from showdown import fresh
from showdown.tools.label import _id_key


def draw(ids: list[str], n: int, seed: int) -> list[str]:
    ordered = sorted(ids, key=_id_key)
    if n > len(ordered):
        raise ValueError(f"cannot draw {n} from a frame of {len(ordered)}")
    pick = np.random.default_rng(seed).choice(len(ordered), size=n, replace=False)
    return sorted((ordered[int(i)] for i in pick), key=_id_key)


def make_samples(rows: list[dict], second_n: int, relabel_fraction: float, seeds: dict) -> dict:
    unlabelled = [r["id"] for r in rows if not r.get("label")]
    if unlabelled:
        raise ValueError(f"{len(unlabelled)} rows are not labelled yet; finish main labelling first")
    frame = [r["id"] for r in rows if fresh.in_scored_frame(r)]
    relabel_n = round(relabel_fraction * len(frame))
    return {
        "frame_size": len(frame),
        "second": draw(frame, second_n, seeds["second_labeller_sample"]),
        "relabel": draw(frame, relabel_n, seeds["relabel_sample"]),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m showdown.tools.sample", description=__doc__.split("\n\n")[0])
    ap.add_argument("--labels", help="labelled file (default: the private labels file)")
    ap.add_argument("--force", action="store_true", help="overwrite existing samples")
    args = ap.parse_args(argv)

    p = fresh.paths()
    cfg = fresh.load_yaml("config/datasets.yaml")["fresh"]
    labels_path = Path(args.labels) if args.labels else p["labels_private"]
    outs = [p["second_ids"], p["relabel_ids"], p["second_packet"]]
    if any(o.exists() for o in outs) and not args.force:
        print("Samples already exist; they are drawn once. Use --force to redraw.", file=sys.stderr)
        return 2
    rows = fresh.read_rows(labels_path)
    try:
        s = make_samples(rows, cfg["second_labeller_n"], cfg["relabel_fraction"], fresh.seeds())
    except ValueError as e:
        print(str(e), file=sys.stderr)
        return 2

    for key, ids in (("second_ids", s["second"]), ("relabel_ids", s["relabel"])):
        p[key].parent.mkdir(parents=True, exist_ok=True)
        p[key].write_text("\n".join(ids) + "\n", encoding="utf-8")
    by_id = {r["id"]: r for r in rows}
    fresh.write_rows(p["second_packet"], [by_id[i] for i in s["second"]], ["id", "ticker", "headline"])
    meta = {
        "frame": "label in {Positive, Neutral, Negative} and notes without 'challenge'",
        "frame_size": s["frame_size"],
        "second": {"n": len(s["second"]), "seed": fresh.seeds()["second_labeller_sample"]},
        "relabel": {"n": len(s["relabel"]), "fraction": cfg["relabel_fraction"],
                    "seed": fresh.seeds()["relabel_sample"]},
        "labels_file_sha256": fresh.sha256_file(labels_path),
    }
    (p["second_ids"].parent / "samples.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"Scored frame: {s['frame_size']} rows. Second labeller: {len(s['second'])}. "
          f"Relabel: {len(s['relabel'])}.")
    print(f"Give the second labeller {p['second_packet'].relative_to(fresh.ROOT)} and "
          f"docs/LABELLING_GUIDELINES.md, nothing else.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
