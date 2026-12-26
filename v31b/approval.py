"""Fail closed before accessing an external workbook.

The manifest records human-reviewed evidence; software cannot adjudicate rights,
cohort independence or semantic equivalence. No network access or ID linkage.
"""
import hashlib
import json
import re
from pathlib import Path

SOURCE_URL = "https://github.com/LucaMastrantoni/cdk46i-metastatic-bc-ml"
DOI = "10.1016/j.breast.2026.104715"
CODEBOOK = "https://www.kaggle.com/competitions/novartis-breastcancer/data"
FEATURES = {
    "postmenopause": ("Menopausal", "MENOSTAT"),
    "de_novo": ("Sinc", "STAGEINIT"),
    "age60": ("Age", "AGEGROUP"),
}
REQUIRED_EVIDENCE = (
    "public_equal_access", "training_permission", "sponsor_usage_permission",
    "reproducibility_permission", "independent_cohort", "endpoint_time_alignment",
)
ATTESTATIONS = (
    "reviewed_rights", "reviewed_independence", "reviewed_landmark",
    "reviewed_feature_semantics", "accepted_endpoint_difference",
)


def template():
    return dict(
        source_url=SOURCE_URL, publication_doi=DOI, codebook=CODEBOOK,
        artifact="Datasets/validation_dataset.xlsx", sha256="",
        reviewed_by="", review_date="",
        attestations={k: False for k in ATTESTATIONS},
        evidence={k: "" for k in REQUIRED_EVIDENCE},
        # Different time origins must not be treated as interchangeable.
        # Default excludes age at diagnosis vs registry baseline age.
        features=["postmenopause", "de_novo"],
        feature_evidence={k: "" for k in FEATURES},
        external_time_unit="months", external_time_column="PFS",
        external_event_column="PD", external_time_origin="treatment_start",
        endpoint_difference="External PFS may include death; registry event is documented progression.",
    )


def problems(spec):
    if not isinstance(spec, dict):
        return ["Manifest must be a JSON object."]
    errors=[]
    for key,value in (("source_url",SOURCE_URL),("publication_doi",DOI),("codebook",CODEBOOK),
                      ("artifact","Datasets/validation_dataset.xlsx"),
                      ("external_time_unit","months"),("external_time_column","PFS"),
                      ("external_event_column","PD"),("external_time_origin","treatment_start")):
        if spec.get(key)!=value:
            errors.append("Pinned source/definition mismatch: "+key)
    for key in ("reviewed_by","review_date","endpoint_difference"):
        if not isinstance(spec.get(key),str) or not spec[key].strip():
            errors.append("Required: "+key)
    if not isinstance(spec.get("sha256"),str) or not re.fullmatch(r"[a-f0-9]{64}",spec["sha256"]):
        errors.append("Required: exact approved file SHA-256")
    for group,keys in (("attestations",ATTESTATIONS),("evidence",REQUIRED_EVIDENCE)):
        values=spec.get(group)
        if not isinstance(values,dict):
            errors.append("Required: "+group);continue
        for key in keys:
            val=values.get(key)
            if group=="attestations":
                valid=val is True
            else:
                valid=isinstance(val,str) and bool(val.strip())
            if not valid:
                errors.append("Required: "+group+"."+key)
    fs=spec.get("features")
    if (not isinstance(fs,list) or not all(isinstance(k,str) for k in fs)
            or not 2<=len(fs)<=3 or len(set(fs))!=len(fs) or not set(fs)<=set(FEATURES)):
        errors.append("Predeclare 2-3 documented common features; masked variables are forbidden.")
    else:
        evidence=spec.get("feature_evidence")
        for k in fs:
            v=evidence.get(k) if isinstance(evidence,dict) else None
            if not isinstance(v,str) or not v.strip():
                errors.append("Required: feature_evidence."+k)
    return errors


def read_manifest(path):
    return json.loads(Path(path).read_text())


def checked_manifest(path):
    spec=read_manifest(path)
    errors=problems(spec)
    if errors:
        raise ValueError("External use is BLOCKED. "+ "; ".join(errors))
    return spec


def verified_bytes(path,spec):
    # The caller must check the manifest first; repeat the check here to make
    # direct library use fail closed as well. Parse the exact bytes hashed.
    errors=problems(spec)
    if errors:
        raise ValueError("External use is BLOCKED. "+"; ".join(errors))
    if Path(path).suffix.lower() not in {".xlsx",".csv"}:
        raise ValueError("Only locally supplied XLSX or CSV is supported")
    data=Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest()!=spec["sha256"]:
        raise ValueError("External file differs from approved SHA-256")
    return data
