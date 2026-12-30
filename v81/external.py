"""Independent, aggregate-only checks of the frozen five-field component. See V81.md."""
import argparse
import hashlib
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits
from v64.model import concordance, pairs
from v70 import source as S
from v73.evaluate import bootstrap
from .model import fit81, groups81, panel81, transform81

DEST = Path("artifacts/v81")
SOURCES = {
    "Park": ("PMC10360358", "13073_2023_1201_MOESM1_ESM.xlsx",
             "c58381269bf884c6fa6932b1914ebb1c958c6118559b991e35cc68dccb8e36b8"),
    "Gomez": ("PMC10951222", "41467_2024_45835_MOESM5_ESM.xlsx",
              "24232826798be6ab14f2cd50f03fbaec266867d01dec640f3204e1dd5bdb92ce"),
    "Darrigues": ("PMC7937332", "13058_2021_1411_MOESM2_ESM.xlsx",
                  "80f11ef24ca0c07811f5a6040f55be85b3265d0690db0bedca05c1ad2ff73d50"),
}


def workbook(name, fetch):
    from openpyxl import load_workbook
    pmc, filename, digest = SOURCES[name]
    path = DEST / "external" / filename
    if fetch and not path.exists():
        path.parent.mkdir(exist_ok=True, parents=True)
        with urlopen(f"https://pmc-oa-opendata.s3.amazonaws.com/{pmc}.1/{filename}", timeout=60) as r:
            data = r.read()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError("Unexpected supplement")
        path.write_bytes(data)
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError("Supplement changed")
    return load_workbook(path, read_only=True, data_only=True)


def records(name, book):
    if name == "Park":
        rows = list(book["S1b"].values)[2:]
        if len({r[1] for r in rows}) != len(rows):
            raise ValueError("Duplicate subject")
        status = {"Postmenopause": 1, "Premenopause": 0, "N/A": np.nan}
        for r in rows:
            yield dict(older=r[4] >= 60, post=status[r[5]], denovo=r[11].strip() == "De novo",
                       prior={"No therapy": 0, "Neo/Adj therapy": 1, "M1 therapy": 1}[r[16]],
                       time=r[2], event=r[3])
    elif name == "Gomez":
        rows = list(book["Clinical trial pt metadata"].values)[1:]
        if len({r[0] for r in rows}) != len(rows):
            raise ValueError("Duplicate subject")
        for r in rows:
            midpoint = np.mean([int(x) for x in r[1].split("-")])
            sites = sum(r[i] for i in (4, 5, 6, 8, 9, 10, 11, 12))
            yield dict(older=midpoint >= 60, denovo=r[15].startswith("1:"), impaired=r[3] >= 1,
                       multiple=sites >= 3, time=r[20], event=r[19])
    elif name == "Darrigues":
        for r in list(book.worksheets[0].values)[4:]:
            if isinstance(r[3], (int, float)):
                value = str(r[8]).strip()
                yield dict(older=r[3] >= 60, multiple=len(r[5].split(",")) >= 3,
                           time=float(value.rstrip("*⍭")), event=not value.endswith("*"))


def landmark(frame):
    days = frame.time * (365.25 / 12)
    if not (days >= 0).all() or not frame.event.isin([0, 1]).all():
        raise ValueError("Invalid PFS")
    return frame.loc[days > 99].reset_index(drop=True)


def cohorts(fetch):
    for name, n in zip(SOURCES, (71, 32, 25)):
        book = workbook(name, fetch)
        try:
            raw = pd.DataFrame(records(name, book)).astype(float)
        finally:
            book.close()
        if len(raw) != n:
            raise ValueError("Unexpected sample size")
        yield name, landmark(raw)


def main(fetch=False):
    S.THREADS = 1
    torch.set_num_threads(1)
    base, tabs = S.load_split("data/raw", "train")
    x = panel81(base, tabs)
    y = base.set_index(S.ID)[S.TARGETS]
    groups = groups81(base, tabs)
    matched = fit81(x, y, groups)
    pooled = fit81(x, y, groups * 0)
    print("Group sizes", groups.value_counts().sort_index().to_list())
    print("Matched coefficients", dict(zip(x.columns, matched[2].round(5))))
    # Both fits and the pretrained comparator see only registry outcomes.
    train = x.fillna(x.mean())
    pfn = S.SurvivalPFN().fit(train, *y.to_numpy().T)
    results = []
    for name, data in cohorts(fetch):
        ij = pairs(data.time.to_numpy(), data.event.to_numpy())
        z = data.reindex(columns=x.columns)
        predictions = {
            "matched": transform81(matched, z)[1],
            "pooled": transform81(pooled, z)[1],
            "pfn": pfn.predict(z.fillna(x.mean())),
            "no_sites": transform81(matched, z.assign(multiple=np.nan))[1],
            "no_age": transform81(matched, z.assign(older=np.nan))[1],
        }
        row = dict(study=name, n=len(data), events=int(data.event.sum()), pairs=len(ij[0]))
        for key, pred in predictions.items():
            if not np.isfinite(pred).all():
                raise ValueError("Invalid risk")
            row[key] = concordance(ij, pred)
        low, high = bootstrap(ij, np.zeros(len(z)), predictions["matched"])
        row.update(low=.5 + low, high=.5 + high)
        row["diff_low"], row["diff_high"] = bootstrap(ij, predictions["pooled"], predictions["matched"])
        results.append(row)
    report = pd.DataFrame(results)
    report.to_csv(DEST / "external.csv", index=False)
    print(report.round(5).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fetch", action="store_true", help="Download missing licensed supplements")
    with threadpool_limits(limits=1):
        main(parser.parse_args().fetch)
