"""Run V20 without retraining; use python -m v20 {smoke,quick,full,audit}."""
import argparse
import json
import os
from pathlib import Path
from importlib.metadata import version

from .search import (REFERENCE_SHA, COMPLEXITY_PENALTY, load_blocks, candidates,
                     reference_weights, verify_reference, evaluate, select, search_table, digest)
from .report import report


def run(mode, oof, train, reference, dest, draws):
    if draws < 0:
        raise ValueError("Bootstrap draws must be nonnegative")
    dest.mkdir(mode=0o700, parents=True, exist_ok=True)
    choice_path = dest/"choice.json"
    # A failed rerun must not leave a seemingly current choice.
    choice_path.unlink(missing_ok=True)
    p, blocks = load_blocks(oof, train)
    weights = None
    if mode in ("full", "audit"):
        weights = reference_weights(reference)
        verify_reference(blocks, weights)
    configs = candidates("quick" if mode in ("smoke","quick") else "full", weights)
    if mode == "smoke":
        configs = configs[:10]
    print(f"{len(p)} patients, {len(blocks)} folds, {len(configs)} candidates (no fitting)", flush=True)
    # Freeze selection on original folds before computing repeat metrics.
    original = evaluate([b for b in blocks if b.key[0]=="original"], configs)
    selected = select(original, configs)
    print("Selected from original:", selected.name, selected.weights, flush=True)
    repeat = evaluate([b for b in blocks if b.key[0]=="repeat"], configs)
    import pandas as pd
    scores = pd.concat([original, repeat], ignore_index=True)
    scores.to_csv(dest/"search_folds.csv", index=False)
    search_table(scores, configs, selected).to_csv(dest/"search.csv", index=False)
    summary = report(p, blocks, selected, scores, configs, dest, draws)
    # A conservative exploratory submission gate; not independent validation.
    gain = summary.selected - summary[["registry","compact"]].max(axis=1)
    promote = bool((gain > 0).all()) and mode in ("full","audit")
    manifest = dict(protocol="exploratory_cached_oof_v20", reference_sha=REFERENCE_SHA,
                    oof_sha256=digest(oof), train_sha256=digest(train),
                    source_sha256={f.name: digest(f) for f in sorted(Path(__file__).parent.glob("*.py"))},
                    packages={k: version(k) for k in ("numpy","pandas","scikit-learn")},
                    patients=len(p), folds=len(blocks), mode=mode, draws=draws,
                    penalty=COMPLEXITY_PENALTY, selection="original_only",
                    warning="Same patients across seeds; repeat previously inspected; no independent validation.")
    (dest/"manifest.json").write_text(json.dumps(manifest, indent=2))
    choice = dict(candidate=selected.name, weights=selected.weights, promote=promote,
                  score=summary.selected.to_dict(), gain_over_best_single=gain.to_dict(),
                  oof_sha256=manifest["oof_sha256"], train_sha256=manifest["train_sha256"],
                  reference_sha=REFERENCE_SHA, protocol=manifest["protocol"])
    tmp = choice_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(choice, indent=2))
    tmp.replace(choice_path)
    print(summary.to_string(), "\n", json.dumps(choice, indent=2), flush=True)
    return choice


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("smoke","quick","full","audit"))
    parser.add_argument("--oof", type=Path, default=Path("artifacts/v19/full/oof.csv"))
    parser.add_argument("--train", type=Path, default=Path("data/raw/train.csv"))
    parser.add_argument("--reference", type=Path, default=Path("artifacts/research/peak/novartis-bc-v13-peak-072.py"))
    parser.add_argument("--dest", type=Path)
    parser.add_argument("--draws", type=int)
    a = parser.parse_args()
    os.umask(0o077)
    run(a.mode, a.oof, a.train, a.reference, a.dest or Path("artifacts/v20")/a.mode,
        a.draws if a.draws is not None else {"smoke":0,"quick":0,"full":2000,"audit":2000}[a.mode])


if __name__=="__main__":
    main()
