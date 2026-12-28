"""Build and verify the standalone offline Kaggle notebook for V63_noqs."""
import json
from pathlib import Path

SOURCE = Path(__file__).resolve().parent
UPLOAD = SOURCE.parent / "kaggle" / "v63"
BOOK = "novartis_v63.ipynb"
META = "kernel-metadata.json"


def notebook():
    title = (
        "# Novartis V63 | Latent-Subgroup Mixture Survival (No Questionnaires)\n\n"
        "Standalone right-censored parametric latent-subgroup mixture survival model "
        "combining 50% linear EM + joint MLE 2-component AFT mixtures and 50% "
        "2nd-order Newton EM-boosted 2-component mixtures across Weibull, Log-Normal, "
        "and Log-Logistic families.\n\n"
        "- No Cox, PairLogit, IPCW horizon classifiers, V13 code, or external weights.\n"
        "- Questionnaire tables (`QS1`/`QS2`), QRS/PR ECG intervals, visit counts, "
        "sparse MedDRA/ATC flags, and missingness indicators are excluded.\n"
        "- Every head is ranked strictly within each `STUDYTYPE` cohort; higher "
        "predictions indicate earlier expected progression.\n"
        "- Offline CPU run; only the competition data are required."
    )
    cells = [dict(cell_type="markdown", id="overview", metadata={}, source=title.splitlines(True))]
    for name in ("panel", "mixture", "inference", "run"):
        if name == "run":
            code = "predictions = submit(find_root())\n"
        else:
            lines = (SOURCE / f"{name}.py").read_text().splitlines(True)
            code = "".join(line for line in lines if not line.startswith("from ."))
        compile(code, f"{name}.py", "exec")
        cells.append(dict(
            cell_type="code",
            id=name,
            execution_count=None,
            metadata={},
            outputs=[],
            source=code.splitlines(True),
        ))
    return dict(
        nbformat=4,
        nbformat_minor=5,
        cells=cells,
        metadata=dict(
            kernelspec=dict(name="python3", display_name="Python 3", language="python"),
            language_info=dict(name="python"),
        ),
    )


def metadata():
    return dict(
        id="simonkosgei/novartis-v63",
        title="Novartis V63",
        code_file=BOOK,
        language="python",
        kernel_type="notebook",
        is_private="true",
        enable_gpu="false",
        enable_internet="false",
        competition_sources=["novartis-breastcancer"],
        dataset_sources=[],
        kernel_sources=[],
        model_sources=[],
    )


def verify():
    if {p.name for p in UPLOAD.iterdir()} != {BOOK, META}:
        raise ValueError(f"Unexpected upload folder contents in {UPLOAD}")
    for name, expected in ((BOOK, notebook()), (META, metadata())):
        path = UPLOAD / name
        if path.is_symlink() or json.loads(path.read_text()) != expected:
            raise ValueError(f"Notebook differs from local source: {name}")


if __name__ == "__main__":
    UPLOAD.mkdir(exist_ok=True, parents=True)
    for name, value in ((BOOK, notebook()), (META, metadata())):
        (UPLOAD / name).write_text(json.dumps(value, indent=1) + "\n")
    verify()
    print(UPLOAD)
