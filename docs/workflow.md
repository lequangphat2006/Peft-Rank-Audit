# Workflow
> **Every new Kaggle session:** read and follow `docs/SETUP_KAGGLE.md` before running any cell.

## Cycle

### 1. Local — prepare
- git pull
- pytest
- prepare_vsfc.py
- git push

### 2. Kaggle — train
- Update Dataset peft-code
- Mount peft-code, peft-data
- Run the notebook
- Save Version

### 3. Local — pull
- pull_kaggle.ps1
- merge_results.py
- analyze_pilot.py

### 4. Local — update + push
- update_readme.py
- push_cycle.ps1

## Resume

run_pilot.py reads the --out file if it exists and skips runs already done.

## When Kaggle is interrupted

1. Save Version again
2. Upload the old output to the Dataset peft-results
3. Mount it in the notebook
4. Re-run; the script resumes by itself
