"""Generate an offline, standalone notebook from the tested local pipeline."""
from pathlib import Path
import argparse
import nbformat as nb


def inline_module(path):
    source = Path(path).read_text().split('if __name__ == "__main__":')[0]
    lines = [line for line in source.splitlines()
             if not line.startswith(("from features import ", "from models import ", "from ranking import ",
                                     "from pfn import ", "from probit import ", "from domain import ",
                                     "from probit_tuning import "))]
    return "\n".join(lines).strip()


def add_trial_cells(cells, recipe, use_cox, use_pfn):
    """Extract only the V13 helper functions needed at inference from the pinned source."""
    import ast
    from peak_reference import parse_reference, reviewed_tree

    def take(tree, names):
        selected = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
        if len(selected) != len(names):
            raise ValueError("Missing public trial functions")
        return "\n\n".join(map(ast.unparse, selected))

    modules, _ = parse_reference()
    cells.append(nb.v4.new_markdown_cell(
        "## Trial scoring\nUse only trial patients to rank trial predictions. "
        "Optional helpers are extracted from the same V13 source. "
        "Compact PFN features are credited to AlekseiProvorov."))
    cells.append(nb.v4.new_code_cell(inline_module("trial_branch.py")))
    options = [repr(recipe)]
    if use_cox:
        prep = take(ast.parse(modules["pub_models.py"]), {"prep_fit", "prep_apply"})
        cox = take(reviewed_tree(), {"opponent_counts", "fit_pred_opp_cox"})
        cells.append(nb.v4.new_code_cell(
            prep + "\n\npm = ModuleType('prep')\npm.prep_fit, pm.prep_apply = prep_fit, prep_apply\n\n" + cox))
        options.append("fitter=fit_pred_opp_cox")
    if use_pfn:
        cells.append(nb.v4.new_code_cell(take(ast.parse(modules["public_wide.py"]), {"compact_features"})))
        cells.append(nb.v4.new_code_cell(inline_module("trial_pfn.py")))
        options.append("pfn=compact_trial_pfn(root, compact_features)")
    return f"registry_adjustment(root, trio, trial_adjustment({', '.join(options)}))"


def build(study=False, pfn=False, trio=False, trial=None, probit=False, probit_only=False,
          transfer=None, domain=None, probit_tuned=None, probit_features=None):
    if probit_features:
        feature_note = {
            "history": "prior treatment intervals and recorded outcomes",
            "burden": "interactions between disease sites, pathology and history",
            "changes": "changes in vital signs, weight and performance status",
            "combined": "treatment intervals, disease burden and longitudinal changes",
            "subset": "the selected disease-site interactions",
        }[probit_features]
        probit_only = True
    if probit_tuned:
        from probit_tuning import VARIANTS as tuned_variants
        share, seeds = tuned_variants[probit_tuned]
        probit_only = True
    if domain:
        from domain import VARIANTS
        if domain not in [*VARIANTS, "mixture"]:
            raise ValueError("Unknown domain model")
        probit_only = True
    if transfer:
        from transfer import RECIPES
        if transfer not in RECIPES or transfer == "probit":
            raise ValueError("Choose a trial transfer recipe")
        probit_only = True
    if probit:
        trial = "with_pfn"
    trio = trio or trial is not None
    title_text = "Study-specific survival ranking" if study else "Day 99 progression risk"
    weights = ("Keep the registry at 50% Cox and 50% clinical. For the trial, use 25% Cox and "
               "75% clinical to reduce sensitivity to visit schedules. The trial weights are a "
               "hypothesis based on registry stress tests. Trial labels are unavailable."
               if study else "Give the Cox and clinical ensembles equal weights in both studies.")
    if pfn:
        title_text = "Day 99 SurvivalPFN ensemble"
        weights = ("Use 90% of the original Cox and clinical blend and 10% SurvivalPFN. "
                   "The PFN weight was selected on registry folds. "
                   "Rank patients separately within each study.")
    if trio:
        title_text = "Clinical Cox Trio for the registry"
        weights = ("Rank the baseline and the five-seed Trio within the registry and average "
                   "those ranks equally. Preserve the original trial scores. The Trio uses "
                   "questionnaire data and the baseline excludes it.")
    if trial:
        from trial_branch import TRIAL_WEIGHTS
        settings = TRIAL_WEIGHTS[trial]
        names = ["baseline", "trial Trio", "opponent-weighted Cox", "compact SurvivalPFN"]
        mix = ", ".join(f"{v:.0%} {k}" for k, v in zip(names, settings) if v)
        title_text = "Separate trial and registry risk rankings"
        weights = ("Average baseline and registry Trio ranks equally for the registry. "
                   f"Trial weights are {mix}. Registry sensitivity checks informed these weights. "
                   "Trial outcomes are unavailable.")
    if probit:
        title_text = "Probit survival ensemble"
        weights += " These form the starting predictions before adding the Probit ensemble."
    if probit_only:
        title_text = "Six-family Probit survival ranking"
    if probit_tuned:
        title_text = "Day 99 Probit with tuned family weights"
    if probit_features:
        title_text = "Day 99 Probit with additional clinical features"
    if transfer:
        title_text = "Day 99 Probit with study-specific trial ranking"
    if domain:
        title_text = "Day 99 Probit and a trial model with standardized visits"
        if domain == "mixture":
            title_text = "Probit and patient-specific clinical expert weights"
    book = nb.v4.new_notebook()
    book.metadata.kernelspec = {"name": "python3", "display_name": "Python 3", "language": "python"}
    cells = book.cells
    cells.append(nb.v4.new_markdown_cell(
        f"# Novartis | {title_text}\n"
        "Fit survival models on the full registry cohort. Higher scores indicate earlier progression. "
        "The notebook reads the mounted competition data on every run. It needs no network access."))
    sections = [
        ("Patient features", "features.py", "Aggregate visits within each patient before joining tables. "
         "Exclude ECG intervals unavailable in the clinical trial. The baseline disables "
         "both questionnaire tables based on repeated registry validation."),
        ("Survival models", "models.py", "Combine ridge Cox, CatBoost and XGBoost by within-study "
         "percentile rank. Stratification keeps risk scales independent across study types."),
        ("Clinical ranking", "ranking.py", "Use prior treatment timing, two comparable-pair rankers, "
         "four time horizons and a boosted accelerated failure time model. "
         "Related competition approaches include [Breasts and Hope](https://www.kaggle.com/code/prvsiyan/breasts-and-hope) "
         "and [Day 100 Risk Set](https://www.kaggle.com/code/leoprovorov/novartis-day-100-risk-set)."),
        ("Final blend", "predict.py", weights + " Match the template and reject invalid scores."),
    ]
    if pfn or (trial and settings[3]):
        sections.insert(-1, ("SurvivalPFN v0.1", "pfn.py",
            "Attach [SurvivalPFN v0.1 Offline Inference, version 1]"
            "(https://www.kaggle.com/datasets/leoprovorov/survivalpfn-v01-offline/versions/1) "
            "along with the competition dataset. This uses [SurvivalPFN by Qi et al.]"
            "(https://github.com/rgklab/SurvivalPFN) under Apache 2.0. "
            "Average the within-study ranks of negative median and negative restricted mean survival time."))
    if probit_only:
        sections = []
        cells.append(nb.v4.new_code_cell(
            inline_module("features.py").split("def baseline_features(")[0].strip()))
    for title, path, note in sections:
        cells.append(nb.v4.new_markdown_cell(f"## {title}\n{note}"))
        cells.append(nb.v4.new_code_cell(inline_module(path)))
    adjust = "add_pfn" if pfn else "None"
    if trio:
        from peak_reference import parse_reference
        source = parse_reference()[0]["public_trio.py"]
        cells.append(nb.v4.new_markdown_cell(
            "## Clinical Cox Trio\nRoman M (helloromiro), *Day 99 – Ranking Breast Cancer "
            "Progression*, Apache 2.0. Embedded module from [SpeedSci V13, version 1]"
            "(https://www.kaggle.com/code/caoyupeng/novartis-bc-v13-peak-072?scriptVersionId=386179584). "
            "The wrapper ranks each study separately."))
        cells.append(nb.v4.new_code_cell(
            "from types import ModuleType\ntrio = ModuleType('public_trio')\n"
            "exec(r'''" + source + "''', trio.__dict__)"))
        cells.append(nb.v4.new_code_cell(inline_module("trio_candidate.py")))
        adjust = "registry_adjustment(root, trio)"
        if trial:
            adjust = add_trial_cells(cells, trial, *settings[2:])
    if probit or probit_only:
        from peak_reference import probit_source
        note = ("Use the six Probit families for the registry and as the trial baseline. " if transfer or domain else
                "Use the six Probit families alone. " if probit_only else
                "Use 80% of the starting prediction ranks and 20% of the Probit ensemble ranks within each study. ")
        detail = ("This adaptation fits each family on all training rows, with four CatBoost "
                  "AFT scales. It omits the repeated fold bagging in V13.")
        if probit_tuned:
            detail = (f"Assign {share:.0%} to CatBoost AFT averaged across {len(seeds)} seeds and "
                      "four scales. Preserve the relative weights of the other five families. "
                      "Rank patients separately within each study.")
            if probit_tuned == "bagged":
                detail += (" For both kernel rankers, give equal weight to the full fit and "
                           "the average of five stratified fold fits after rank normalization.")
        cells.append(nb.v4.new_markdown_cell(
            "## Probit blend\n" + note + "The v3 features and six model classes come from "
            "[SpeedSci V13](https://www.kaggle.com/code/caoyupeng/novartis-bc-v13-peak-072?scriptVersionId=386179584) "
            "and its embedded V1 Probit ensemble. " + detail))
        cells.append(nb.v4.new_code_cell(
            "from types import ModuleType\nprobit_module = ModuleType('peak_probit')\n"
            "exec(r'''" + probit_source() + "''', probit_module.__dict__)\n"
            "probit_module.torch.set_num_threads(2)"))
        cells.append(nb.v4.new_code_cell(inline_module("probit.py")))
        adjust = f"probit_adjustment(root, probit_module, {adjust}, .20, .20)"
    run = ('probit_submission(root, probit_module, "submission.csv")' if probit_only else
           f'make_submission(root, "submission.csv", study_specific={study}, adjust={adjust})')
    if probit_tuned:
        cells.append(nb.v4.new_code_cell(inline_module("probit_tuning.py")))
        run = f'tuned_submission(root, probit_module, {probit_tuned!r}, "submission.csv")'
    if probit_features:
        cells.append(nb.v4.new_markdown_cell(
            "## Clinical features for the two polynomial rankers\n"
            f"Add {feature_note} to both rankers. Fit the pairwise logistic objective "
            "with a Cholesky factor of the kernel matrix. Keep the other four families "
            "and the original weights. Rank patients separately within each study."))
        solver = inline_module("probit_tuning.py").split("def bagged_kernels(")[0].strip()
        cells.append(nb.v4.new_code_cell(solver))
        cells.append(nb.v4.new_code_cell(inline_module("probit_features.py")))
        selection = ""
        if probit_features == "subset":
            from probit_ablation import selected_features
            selection = f", interactions={selected_features()!r}"
        run = f'feature_submission(root, probit_module, {probit_features!r}, "submission.csv"{selection})'
    if transfer:
        labels = ["ridge Cox", "boosted Cox", "first-year RMST", "second and third year RMST"]
        mix = ", ".join(f"{w:.0%} {label}" for w, label in zip(RECIPES[transfer], labels) if w)
        cells.append(nb.v4.new_markdown_cell(
            "## Clinical trial branch\nKeep registry scores unchanged. For trial patients use "
            f"80% Probit, {mix}. Fit only on registry patients with pre-landmark features. "
            "The two-clock approach uses [restricted mean survival time pseudo-observations]"
            "(https://pubmed.ncbi.nlm.nih.gov/15690989/) and was inspired by "
            "[Two Clocks](https://www.kaggle.com/code/dxeeeee/novartis-two-clocks-for-survival-ranking)."))
        cells.append(nb.v4.new_code_cell(inline_module("transfer.py")))
        run = f'transfer_submission(root, probit_module, {transfer!r}, "submission.csv")'
    if domain:
        component = ("a mixture of three ridge Cox experts" if domain == "mixture"
                     else f"the {domain} ridge Cox model")
        cells.append(nb.v4.new_markdown_cell(
            "## Trial model\nKeep registry Probit unchanged. For trial patients, use 75% Probit "
            f"and 25% of {component}. The clinical panel keeps one observed "
            "visit day in each of three windows. The registry supplies all training labels. "
            "Monitoring intensity, treatment group and survey availability define the "
            "sensitivity checks used by the stable and core variants."))
        cells.append(nb.v4.new_code_cell(inline_module("models.py").split("def ridge_risk(")[0].strip()))
        cells.append(nb.v4.new_code_cell(inline_module("domain.py")))
        run = f'domain_submission(root, probit_module, {domain!r}, "submission.csv")'
        if domain == "mixture":
            import ast
            tree = ast.parse(Path("ranking.py").read_text())
            pairs = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                         and n.name == "comparable_pairs")
            cells.append(nb.v4.new_markdown_cell(
                "## Patient-specific weights\nThree inner folds supply held-out predictions from "
                "the core, history and functional status experts. A regularized softmax model "
                "learns their weights from comparable pairs within each inner fold. Refit all "
                "three experts on the registry, then rank each expert within the trial."))
            cells.append(nb.v4.new_code_cell(ast.unparse(pairs) + "\n\n" + inline_module("mixture.py")))
            run = ('domain_submission(root, probit_module, None, "submission.csv", '
                   'trial_predictor=mixture_trial)')
    cells.append(nb.v4.new_code_cell(f'''roots = [
    Path("/kaggle/input/competitions/novartis-breastcancer"),
    Path("/kaggle/input/novartis-breastcancer"),
    Path("data/raw"),
]
root = next((p for p in roots if (p / "train.csv").is_file()), None)
if root is None:
    raise FileNotFoundError("Attach novartis-breastcancer to this notebook.")
{run}'''))
    if trio or probit_only:
        license_text = Path("/usr/share/common-licenses/Apache-2.0").read_text()
        title = "License" if probit or probit_only else "Trio license"
        cells.append(nb.v4.new_markdown_cell(f"## {title}\n\n```\n" + license_text + "\n```"))
    for i, cell in enumerate(cells):
        cell.id = f"novartis-{i}"
    nb.validate(book)
    suffix = "_pfn" if pfn else "_study" if study else ""
    path = "artifacts/novartis_trio.ipynb" if trio else f"novartis{suffix}.ipynb"
    if trial:
        path = "artifacts/novartis_trial.ipynb"
    if probit:
        path = "artifacts/novartis_probit.ipynb"
    if probit_only:
        path = "artifacts/novartis_probit_only.ipynb"
    if probit_tuned:
        path = "artifacts/novartis_probit_tuned.ipynb"
    if probit_features:
        path = ("artifacts/novartis_probit_subset.ipynb" if probit_features == "subset"
                else "artifacts/novartis_probit_features.ipynb")
    if transfer:
        path = "artifacts/novartis_transfer.ipynb"
    if domain:
        path = ("artifacts/novartis_mixture.ipynb" if domain == "mixture"
                else "artifacts/novartis_domain.ipynb")
    nb.write(book, path)
    return path


def check(path):
    # Run the actual saved notebook from an isolated directory with only a data link.
    from tempfile import TemporaryDirectory
    from nbclient import NotebookClient
    import pandas as pd
    book = nb.read(path, as_version=4)
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        (folder / "data").symlink_to(Path("data").resolve(), target_is_directory=True)
        NotebookClient(book, timeout=1200 if "artifacts/" in path else 600, kernel_name="python3").execute(cwd=tmp)
        prefix = {"novartis_pfn.ipynb": "pfn_", "novartis_study.ipynb": "study_",
                  "artifacts/novartis_trio.ipynb": "trio_",
                  "artifacts/novartis_probit.ipynb": "probit_",
                  "artifacts/novartis_probit_only.ipynb": "probit_only_",
                  "artifacts/novartis_probit_tuned.ipynb": "probit_tuned_",
                  "artifacts/novartis_probit_features.ipynb": "probit_features_",
                  "artifacts/novartis_probit_subset.ipynb": "probit_subset_",
                  "artifacts/novartis_transfer.ipynb": "transfer_",
                  "artifacts/novartis_domain.ipynb": "domain_",
                  "artifacts/novartis_mixture.ipynb": "mixture_",
                  "artifacts/novartis_trial.ipynb": "trial_"}.get(path, "")
        expected = pd.read_csv(f"artifacts/{prefix}submission.csv")
        actual = pd.read_csv(folder / "submission.csv")
        pd.testing.assert_frame_equal(expected, actual)
        print(f"Notebook matched local predictions for all {len(actual)} sample patients.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    variant = parser.add_mutually_exclusive_group()
    variant.add_argument("--study", action="store_true")
    variant.add_argument("--pfn", action="store_true")
    variant.add_argument("--trio", action="store_true")
    variant.add_argument("--trial", metavar="RECIPE")
    variant.add_argument("--probit", action="store_true")
    variant.add_argument("--probit-only", action="store_true")
    variant.add_argument("--probit-tuned", metavar="VARIANT")
    variant.add_argument("--probit-features", choices=["history", "burden", "changes", "combined", "subset"])
    variant.add_argument("--transfer", choices=["clinical", "clocks", "combined"])
    variant.add_argument("--domain", choices=["pooled", "stable", "core", "mixture"])
    args = parser.parse_args()
    path = build(args.study, args.pfn, args.trio, args.trial, args.probit, args.probit_only,
                 args.transfer, args.domain, args.probit_tuned, args.probit_features)
    if args.check:
        check(path)
