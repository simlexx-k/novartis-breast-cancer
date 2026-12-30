# Novartis Kaggle

- Keep replies brief. Start with `git status -sb` and the first 25 lines of `README.md`. Read only the relevant version report and source. Filter logs and avoid dumping notebooks.
- Goal 0.80. Best verified public score through V82 is **V70 at 0.74**. V71, V73 and V77 scored 0.73. V78–V82 stayed local. Update this snapshot when results change.
- Use records through day 99. Higher scores predict earlier progression. Kaggle equally weights trial and registry concordance. All 1,146 labeled patients are registry patients. The six preview rows only test execution and format.
- Seven matched local gains produced no displayed public improvement (`V78.md`). For new work, state the hypothesis, compare against V70 and the V79 normalized linear control, and check group shifts and pair changes against V77. V82 won 6/6 single exclusions against V79 but lost ground after year one. See `V82.md` and `V81.md` for external cohort limits. Prioritize new evidence over more blend tuning.
- Reuse cached V70 trial ranks via `v80.reference.anchor80`. Use `.venv/bin/python -B -m unittest v82.test_v82` for V82. Adapt the version for new work. Each report lists reproduction commands.
- Commit and push task changes to the current public GitHub branch. Stage explicit paths. Keep patient data, predictions, weights, credentials and local artifacts out of Git.
- Kaggle runs and competition submissions need separate authorization. Check existing runs and submissions first. Submit the pinned notebook version, never the preview CSV.
