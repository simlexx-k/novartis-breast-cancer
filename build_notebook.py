"""Generate an offline, standalone notebook from the tested local pipeline."""
from pathlib import Path
import argparse
import nbformat as nb


def inline_module(path):
    source = Path(path).read_text().split('if __name__ == "__main__":')[0]
    lines = [line for line in source.splitlines()
             if not line.startswith(("from features import ", "from models import "))]
    return "\n".join(lines).strip()


def build():
    book = nb.v4.new_notebook()
    book.metadata.kernelspec = {"name": "python3", "display_name": "Python 3", "language": "python"}
    cells = book.cells
    cells.append(nb.v4.new_markdown_cell(
        "# Novartis | Day 99 progression risk\n"
        "Fit survival models on the full registry cohort. Higher scores indicate earlier progression. "
        "The notebook reads the mounted competition data on every run. It needs no network access."))
    for title, path, note in [
        ("Patient features", "features.py", "Aggregate visits within each patient before joining tables. "
         "Exclude ECG intervals unavailable in the clinical trial. The final model disables "
         "both questionnaire tables based on repeated registry validation."),
        ("Survival models", "models.py", "Combine ridge Cox, CatBoost and XGBoost by within-study "
         "percentile rank. Stratification keeps risk scales independent across study types."),
        ("Submission checks", "predict.py", "Match the current template and reject missing or invalid scores."),
    ]:
        cells.append(nb.v4.new_markdown_cell(f"## {title}\n{note}"))
        cells.append(nb.v4.new_code_cell(inline_module(path)))
    cells.append(nb.v4.new_code_cell('''roots = [
    Path("/kaggle/input/competitions/novartis-breastcancer"),
    Path("/kaggle/input/novartis-breastcancer"),
    Path("data/raw"),
]
root = next((p for p in roots if (p / "train.csv").is_file()), None)
if root is None:
    raise FileNotFoundError("Attach novartis-breastcancer to this notebook.")
make_submission(root, "submission.csv")'''))
    for i, cell in enumerate(cells):
        cell.id = f"novartis-{i}"
    nb.validate(book)
    nb.write(book, "novartis.ipynb")


def check():
    # Run the actual saved notebook from an isolated directory with only a data link.
    from tempfile import TemporaryDirectory
    from nbclient import NotebookClient
    import pandas as pd
    book = nb.read("novartis.ipynb", as_version=4)
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        (folder / "data").symlink_to(Path("data").resolve(), target_is_directory=True)
        NotebookClient(book, timeout=600, kernel_name="python3").execute(cwd=tmp)
        expected = pd.read_csv("artifacts/submission.csv")
        actual = pd.read_csv(folder / "submission.csv")
        pd.testing.assert_frame_equal(expected, actual)
        print(f"Notebook matched local predictions for all {len(actual)} sample patients.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    build()
    if args.check:
        check()
