# Kaggle setup — checklist for EVERY new session

Updated: 2026-10-16. Applies to every Kaggle notebook, every account.

**Read section 1 before running any cell.**

OSF Pre-registration: https://osf.io/a2mn5/ · DOI: 10.17605/OSF.IO/A2MN5

---

## 0. Notebook configuration (Settings, right column)

| Item | Value |
|---|---|
| Accelerator | GPU T4 ×2 |
| Internet | On (REQUIRED — check in every new session) |
| Persistence | Files only |
| Add Data | `lequangphat260206/peft-data` |

---

## 1. REQUIRED — Remove torchao before running

The Kaggle image comes with torchao 0.10.0 preinstalled. Peft 0.20.0 requires torchao ≥ 0.16 at import time, so if the old version is kept, every `get_peft_model` call will crash with:

```text
ImportError: Found an incompatible version of torchao. Found version 0.10.0, but only versions above 0.16.0 are supported
```

Run this cell **FIRST** in every new session:

```python
import subprocess

r = subprocess.run(["pip","uninstall","-y","torchao"], capture_output=True, text=True)
print(r.stdout[-300:])
r2 = subprocess.run(["python","-c",
    "import importlib.util as u; print('torchao present:', u.find_spec('torchao') is not None)"],
    capture_output=True, text=True)
print(r2.stdout, r2.stderr)
```

Expected: `Successfully uninstalled torchao-0.10.0` and `torchao present: False`.

### Why uninstall instead of upgrade?

- Peft only needs torchao when quantization is enabled (`load_in_4bit` / `load_in_8bit`). This project does not use it.
- Upgrading torchao is heavy (~500 MB download) and may conflict with torch 2.11.
- Removing 0.10.0 takes ~5 seconds and breaks nothing else.

> **Note:** A new Kaggle session reinstalls torchao 0.10.0. You must re-run this cell on every restart.

---

## 2. Standard environment check

Run after the torchao-removal cell:

```python
import torch, transformers, peft
print(f"torch        : {torch.__version__}")
print(f"transformers : {transformers.__version__}")
print(f"peft         : {peft.__version__}")
print(f"CUDA         : {torch.version.cuda}")
print(f"GPU          : {torch.cuda.get_device_name(0)}")
print(f"SM           : {torch.cuda.get_device_capability(0)}")
print(f"bf16 flag    : {torch.cuda.is_bf16_supported()} (BUG on T4: always True despite SM 7.5)")
```

Expected (Kaggle 2026-10):

```text
torch        : 2.11.0+cu128
transformers : 5.16.1
peft         : 0.20.0
CUDA         : 12.8
GPU          : Tesla T4
SM           : (7, 5)
bf16 flag    : True   (but it is a bug, the T4 has NO native bf16)
```

If peft ≠ 0.20.0 → reinstall: `pip install "peft==0.20.0"`.

---

## 3. Clone code

```python
import os, subprocess, sys, shutil

os.chdir("/kaggle/working")
CODE_DIR = "/kaggle/working/code"
if os.path.exists(CODE_DIR): shutil.rmtree(CODE_DIR)
subprocess.run(["git","clone","https://github.com/lequangphat2006/Peft-Rank-Audit.git", CODE_DIR],
               check=True)
os.chdir(CODE_DIR)
sys.path.insert(0, os.path.join(CODE_DIR, "code"))
print(subprocess.run(["git","log","--oneline","-3"], capture_output=True, text=True).stdout)
print(subprocess.run(["git","tag"], capture_output=True, text=True).stdout)
```

**Note:** the code lives in `/kaggle/working/code/code/` (double `code/`).

- Repo root: `/kaggle/working/code/`
- Python scripts: `/kaggle/working/code/code/run_pilot.py`
- Docs: `/kaggle/working/code/docs/`

When calling `run_pilot.py` from a subprocess, use `cwd="/kaggle/working/code/code"` or full paths.

Confirm the tags: you must see `analysis-plan-v2.0` and `osf-preregistered-v2.0` in the `git tag` output.

---

## 4. Check the data mount

```python
import os

DATA_DIR = "/kaggle/input/datasets/lequangphat260206/peft-data"
assert os.path.exists(DATA_DIR), f"DATA_DIR not found: {DATA_DIR}. Add dataset peft-data."
for f in ["train.csv","calibration.csv","test.csv"]:
    p = os.path.join(DATA_DIR, f)
    print(f"{f}: {os.path.getsize(p)/1e6:.2f} MB")
```

Expected: 3 files of ~1 MB, ~0.13 MB, ~0.13 MB.

---

## 5. Common errors and fixes

| Error | Cause | Fix |
|---|---|---|
| `fatal: Unable to read current working directory` | CWD points to a deleted folder | `os.chdir("/kaggle/working")` at the start of every cell |
| `Could not resolve host: github.com` | Internet is not on | Turn on Internet in Settings |
| `ImportError: torchao 0.10.0...` | Forgot to remove torchao | Re-run the section 1 cell |
| `No module named 'rankcap'` | Missing `sys.path.insert` or wrong clone | `sys.path.insert(0, "/kaggle/working/code/code")` |
| `FileNotFoundError: train.csv` | Wrong `DATA_DIR` | Use the full path from section 4 |
| `CUDA out of memory` | Batch too large | Reduce to `--batch_size 16` or `--max_len 96` |
| Notebook resets midway | Session expired (12h) | Save `/kaggle/working/results` to a Dataset before time runs out |
| Tag `analysis-plan-v2.0` not visible | Cloned old code | `shutil.rmtree` + clone again |

---

## 6. Cell 0 template — copy to the top of every notebook

```python
# === CELL 0: REQUIRED SETUP (run first) ===
import os, subprocess, sys, shutil

# 1. Remove torchao (conflicts with peft 0.20.0)
subprocess.run(["pip","uninstall","-y","torchao"], capture_output=True, text=True)

# 2. Chdir to a valid directory
os.chdir("/kaggle/working")

# 3. Clone code
CODE_DIR = "/kaggle/working/code"
if os.path.exists(CODE_DIR): shutil.rmtree(CODE_DIR)
subprocess.run(["git","clone","https://github.com/lequangphat2006/Peft-Rank-Audit.git", CODE_DIR], check=True)
os.chdir(CODE_DIR)
sys.path.insert(0, os.path.join(CODE_DIR, "code"))

# 4. Check
import torch, transformers, peft
print(f"torch={torch.__version__} transformers={transformers.__version__} peft={peft.__version__}")
print(f"GPU={torch.cuda.get_device_name(0)} SM={torch.cuda.get_device_capability(0)}")
print(subprocess.run(["git","log","--oneline","-1"], capture_output=True, text=True).stdout.strip())
print("Tags:", subprocess.run(["git","tag"], capture_output=True, text=True).stdout.split())
print("Setup done. Ready to run jobs.")
```

Once this cell has run, the environment is ready. Every following cell can call `run_pilot.py` with `cwd="/kaggle/working/code/code"`.

---

## 7. Multiple Kaggle accounts — splitting notes

When running multiple accounts in parallel, make sure each account runs the right shard, with no duplicated seeds:

| Account | Shard | Seeds | Notes |
|---|---|---|---|
| A | `--shard 0/4` | 200–203 | |
| B | `--shard 1/4` | 204–207 | |
| C | `--shard 2/4` | 208–211 | |
| D | `--shard 3/4` | 212–215 | |

**Important:**

- Each account uses its own output file (`/kaggle/working/global_gpu_a.csv`, etc.)
- After each account finishes, download to local and merge with `pd.concat` locally
- Do not run 2 accounts with the same shard — it will produce duplicate results
- `run_id` includes the seed, so merging has no collisions

Check the quota: each new account has ~30 GPU-hours/week. 4 accounts → ~120 GPU-hours/week, enough to run Phase 1 (~28 GPU-hours) in 1 week.

---

## 8. Checklist before starting the real experiments

- [ ] Ran the torchao-removal cell (section 1)
- [ ] Confirmed the environment (section 2): torch 2.11, transformers 5.16, peft 0.20
- [ ] Cloned the code and saw the correct commit hash (section 3)
- [ ] Mounted the data and checked the 3 files (section 4)
- [ ] `analysis_plan_v2.0.md` has the tag `analysis-plan-v2.0` (not just a draft) before running R1
- [ ] Output files use a separate name for each shard/account
- [ ] Have a plan to save results to a Dataset within 12h (session limit)
- [x] OSF pre-registration is public: https://osf.io/a2mn5/ (DOI: 10.17605/OSF.IO/A2MN5)

---

## 9. When a session is interrupted midway

A Kaggle session lasts at most 12 hours. If a job is cut off:

1. Go to the notebook and **Save Version** to keep the current `/kaggle/working`
2. The new output will be in `/kaggle/working/results/...` — download it
3. Open a new session and run cell 0 (setup)
4. Copy the partially completed CSV files into `/kaggle/working/results/` before re-running
5. Re-run the same command — `run_pilot.py` reads the existing `--out` file and skips finished runs (resume by `run_id`)

See also: `docs/workflow.md` section "When Kaggle is interrupted".

---

## 10. Standard run cells

### 10.1. Tune LR by rank (Phase 1, seeds 400–402)

```python
import os, subprocess, time
import pandas as pd
os.chdir("/kaggle/working")

RUNNER   = "/kaggle/working/code/code/run_pilot.py"
WORKDIR  = "/kaggle/working/code/code"
DATA_DIR = "/kaggle/input/datasets/lequangphat260206/peft-data"
OUT_DIR  = "/kaggle/working/results/tuning"
os.makedirs(OUT_DIR, exist_ok=True)

base_args = [
    "python", RUNNER,
    "--data_dir", DATA_DIR,
    "--model", "FacebookAI/xlm-roberta-base",
    "--cell", "TUNE",
    "--sweep_global",
    "--ranks", "1", "4", "8", "16", "32",
    "--lr_list", "1e-4", "2e-4", "5e-4", "1e-3",
    "--epochs_list", "6",
    "--seeds", "400", "401", "402",
    "--precision", "fp16",
    "--eval_file", "calibration.csv",
    "--epoch_eval", "none",
]

procs = []
for gpu, shard in [(0, "0/2"), (1, "1/2")]:
    out = f"{OUT_DIR}/tuning_gpu{gpu}.csv"
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)}
    log = open(f"{OUT_DIR}/tuning_gpu{gpu}.log", "w")
    p = subprocess.Popen(base_args + ["--shard", shard, "--out", out],
                         cwd=WORKDIR, env=env, stdout=log, stderr=subprocess.STDOUT)
    procs.append((gpu, p, out, log))
    print(f"Launched tune GPU{gpu}")

t0 = time.time()
for gpu, p, out, log in procs:
    p.wait(); log.close()
    print(f"GPU{gpu} done, exit={p.returncode}, elapsed={time.time()-t0:.0f}s")

dfs = [pd.read_csv(f"{OUT_DIR}/tuning_gpu{g}.csv") for g in (0, 1)]
merged = pd.concat(dfs, ignore_index=True)
merged.to_csv(f"{OUT_DIR}/tuning.csv", index=False)
print(f"\ntuning.csv: {len(merged)} rows (expected 60)")
```

### 10.2. R1 confirmatory (Phase 2, seeds 200–215)

```python
import os, subprocess, time
import pandas as pd
os.chdir("/kaggle/working")

RUNNER   = "/kaggle/working/code/code/run_pilot.py"
WORKDIR  = "/kaggle/working/code/code"
DATA_DIR = "/kaggle/input/datasets/lequangphat260206/peft-data"
OUT_DIR  = "/kaggle/working/results/global"
os.makedirs(OUT_DIR, exist_ok=True)

base_args = [
    "python", RUNNER,
    "--data_dir", DATA_DIR,
    "--model", "FacebookAI/xlm-roberta-base",
    "--cell", "R1",
    "--sweep_global",
    "--ranks", "1", "4", "8", "16", "32",
    "--epochs_list", "3", "6",
    "--seeds", "200", "201", "202", "203", "204", "205", "206", "207",
    "--lr", "2e-4",
    "--precision", "fp16",
    "--eval_file", "test.csv",
    "--cal_file", "calibration.csv",
    "--epoch_eval", "cal",
]

procs = []
for gpu, shard in [(0, "0/2"), (1, "1/2")]:
    out = f"{OUT_DIR}/global_gpu{gpu}.csv"
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)}
    log = open(f"{OUT_DIR}/global_gpu{gpu}.log", "w")
    p = subprocess.Popen(base_args + ["--shard", shard, "--out", out],
                         cwd=WORKDIR, env=env, stdout=log, stderr=subprocess.STDOUT)
    procs.append((gpu, p, out, log))
    print(f"Launched R1 GPU{gpu}")

t0 = time.time()
for gpu, p, out, log in procs:
    p.wait(); log.close()
    print(f"GPU{gpu} done, exit={p.returncode}, elapsed={time.time()-t0:.0f}s")

dfs = [pd.read_csv(f"{OUT_DIR}/global_gpu{g}.csv") for g in (0, 1)]
merged = pd.concat(dfs, ignore_index=True)
merged.to_csv(f"{OUT_DIR}/global_merged.csv", index=False)
print(f"\nglobal_merged.csv: {len(merged)} rows (expected 80 for batch 1)")
```

### 10.3. H1–H3 analysis

```python
import subprocess, os
os.chdir("/kaggle/working/code")

r = subprocess.run(["python", "code/analyze_global.py",
                    "/kaggle/working/results/global/global_merged.csv",
                    "--primary_epochs", "6",
                    "--delta_f1", "0.01",
                    "--lr_decision", "/kaggle/working/results/tuning/tuning_decision.json",
                    "--fixed_lr", "2e-4",
                    "--logits_dir", "/kaggle/working/results/global/logits",
                    "--out", "/kaggle/working/results/analysis/global_v1.json"],
                   capture_output=True, text=True)
print(r.stdout)
if r.stderr: print("STDERR:", r.stderr)
```

### 10.4. Save Version at the end of the session

1. Click **Save Version** in the top-right corner
2. Choose **Save & Run All (Commit)**
3. Go to the **Output** tab → download the needed result files
