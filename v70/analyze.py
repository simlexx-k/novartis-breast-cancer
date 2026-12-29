"""Summarise a v70 matched-fold screen and re-score saved votes.

Reads ``folds.csv`` and ``oof.csv`` written by ``v70.evaluate``.  Nothing is
refitted: every candidate below is a function of the saved per-fold rankings.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from v70.source import PairEngine, scores_of, rank01

STAGES = ("seven", "v15", "v17", "fixed", "core", "G", "final")
CONSENSUS_KEYS = ("blend", "K", "P", "Free time", "C", "W", "Clinical pairs")


def consensus(anchor, votes):
    """Deciding Vote registry consensus: median of seven families, 40% capped move."""
    keys = [k for k in CONSENSUS_KEYS if k in votes]
    middle = np.median(np.stack([scores_of(votes[k]) for k in keys]), axis=0)
    a = scores_of(anchor)
    return rank01(a + 0.40 * np.clip(middle - a, -0.75, 0.75))


def per_fold(oof, folds):
    out = {}
    for (split, seed, fold), g in oof.groupby(["split", "seed", "fold"], sort=False):
        engine = PairEngine(g["t"].to_numpy(float), g["e"].to_numpy(bool))
        row = {}
        for s in STAGES:
            row[s] = engine(g[f"stage_{s}"].to_numpy(float))
        votes = {}
        for c in g.columns:
            if c.startswith("vote_"):
                votes[c[5:]] = g[c].to_numpy(float)
        row["consensus"] = engine(consensus(g["stage_final"].to_numpy(float), votes))
        row["consensus_G"] = engine(consensus(g["stage_G"].to_numpy(float), votes))
        for k in sorted(votes):
            row[f"vote_{k}"] = engine(votes[k])
        out[(split, seed, fold)] = row
    return pd.DataFrame.from_dict(out, orient="index")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest", default="artifacts/v70/screen_a")
    args = ap.parse_args(argv)
    dest = Path(args.dest)
    folds = pd.read_csv(dest / "folds.csv")
    oof = pd.read_csv(dest / "oof.csv")
    table = per_fold(oof, folds)

    print("Per split (mean C-index)")
    print(table.groupby(level=0).mean().round(5).to_string())
    print()
    print("Overall")
    print(table.mean().round(5).sort_values(ascending=False).to_string())
    print()
    print("Per fold")
    show = [c for c in ("seven", "v15", "fixed", "core", "G", "final", "consensus") if c in table]
    print(table[show].round(5).to_string())

    print()
    print("Paired deltas vs final (mean, wins-against-final)")
    for c in show:
        if c == "final":
            continue
        d = table[c] - table["final"]
        print(f"  {c:>10} {d.mean():+.5f}  win {int((d > 0).sum())}/{len(d)}")
    for c in ("consensus", "consensus_G"):
        if c in table:
            d = table[c] - table["final"]
            print(f"  {c:>10} {d.mean():+.5f}  win {int((d > 0).sum())}/{len(d)}")

    votes = [c for c in table.columns if c.startswith("vote_")]
    if votes:
        print()
        print("Individual votes (mean C-index)")
        print(table[votes].mean().sort_values(ascending=False).round(5).to_string())
    return table


if __name__ == "__main__":
    main()
