# Multimodal X-ray Anatomy Project

Compare three ways of recognizing anatomy in X-ray images, then build a text-to-image search system and test one novel idea of our own:

1. **Supervised CNN**: an ImageNet-pretrained CNN fine-tuned on labeled X-rays.
2. **Zero-shot vision-language model**: CLIP and BiomedCLIP with no training.
3. **Few-shot adapted vision-language model**: the better VLM adapted with k labeled images per class.

Plain classification on this dataset is easy (most models exceed 95% accuracy). The real questions are *how much labeled data is needed*, *whether language can replace labels*, and *what the models actually rely on*.

**Dataset:** [A Multi-Class X-ray Image Dataset for Human Anatomy Classification](https://data.mendeley.com/datasets/dpzwsncw97/1) (Mendeley Data, v1, June 2026, CC BY 4.0, DOI `10.17632/dpzwsncw97.1`).
1,256 de-identified X-rays, 7 classes, images and labels only (no reports, no patient data):

| Chest | Pelvis | Teeth | Leg | Hand | Neck | Head |
|------:|-------:|------:|----:|-----:|-----:|-----:|
| 353 | 246 | 231 | 151 | 99 | 91 | 85 |

---

## Table of contents

- [Project structure](#project-structure)
- [Setup guide](#setup-guide)
- [What each notebook generates](#what-each-notebook-generates-in-order)
- [Tasks and how they map to the project](#tasks-and-how-they-map-to-the-project)
- [Rules (read before touching the test set)](#rules-read-before-touching-the-test-set)
- [Deliverables, timeline and grading](#deliverables-timeline-and-grading)
- [Team workflow conventions](#team-workflow-conventions)
- [Contribution statement](#contribution-statement)
- [Citations and AI-assistant declaration](#citations-and-ai-assistant-declaration)

---

## Project structure

```
Deep Learning Project/
├── README.md
├── requirements.txt            # pinned dependencies
├── .gitignore
├── data/
│   ├── dataset_split.csv       # THE shared train/val/test split (tracked in Git)
│   ├── duplicate_review.csv    # tracked manual decisions for near-duplicate candidates
│   ├── raw/                    # downloaded dataset (NOT in Git)
│   │   └── Anatomy Dataset/
│   │       └── Chest/ Hand/ Head/ Leg/ Neck/ Pelvis/ Teeth/
│   └── processed/              # cached embeddings, resized images, etc. (NOT in Git)
├── models/                     # saved weights/checkpoints (NOT in Git)
│   ├── supervised/             #   Task 1
│   ├── few_shot/               #   Task 3
│   └── novelty/                #   Task 5
├── notebooks/
│   ├── 00_test.ipynb                  # environment sanity check
│   ├── 01_data_exploration.ipynb      # Task 0
│   ├── 02_supervised_cnn.ipynb        # Task 1
│   ├── 03_zero_shot_clip.ipynb        # Task 2
│   ├── 04_few_shot_adaptation.ipynb   # Task 3
│   ├── 05_text_image_retrieval.ipynb  # Task 4
│   └── 06_novelty_experiment.ipynb    # Task 5
└── results/                    # tracked in Git: what goes into the report
    ├── figures/                #   plots, confusion matrices, retrieval grids
    ├── predictions/            #   per-image predictions (CSV)
    └── tables/                 #   metric tables (CSV)
```

What is and isn't in Git (see [.gitignore](.gitignore)):

| Ignored (local only) | Tracked |
|---|---|
| `.venv/`, `__pycache__/`, `.ipynb_checkpoints/`, `*.pyc` | notebooks, `requirements.txt`, README |
| contents of `data/raw/`, `data/processed/` and `models/*/` | `data/dataset_split.csv` |
| | `results/` (figures, tables, predictions) |
| | empty `.gitkeep` placeholders so the folder structure exists after cloning |

The folders in the tree above are therefore present after `git clone`, even when empty. Keep the `.gitkeep` files, and still make every notebook create the folders it writes to (`Path(...).mkdir(parents=True, exist_ok=True)`) and be able to regenerate its outputs from the raw data and `dataset_split.csv`.

---

## Setup guide

These instructions are for **Windows** (PowerShell). Prerequisites: **Python 3.11** (the project was set up with 3.11.9), **Git**, and ~1 GB free disk space. VS Code with the *Python* and *Jupyter* extensions is recommended. A GPU is optional; CPU is enough for exploration, retrieval and linear probes, while fine-tuning the CNN (Tasks 1 and 3) is faster on a GPU.

### 1. Clone the repository

```powershell
git clone <REPOSITORY_URL> "Deep Learning Project"
cd "Deep Learning Project"
```

### 2. Create and activate the virtual environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

> If activation is blocked, run once: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.

Your prompt should now start with `(.venv)`.

### 3. Install dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Pinned stack: PyTorch / torchvision, `open_clip_torch` (CLIP + BiomedCLIP) with `transformers` (BiomedCLIP's PubMedBERT text tower), NumPy, pandas, Pillow, scikit-learn, ImageHash (near-duplicate detection), matplotlib, seaborn, tqdm, Jupyter, ipykernel.

> Don't bump versions on your own. If you need a new package, add it to `requirements.txt` with a pinned version and tell the team.

### 4. Register the Jupyter kernel

The notebooks expect a kernel named **`xray-project`** (display name **Python (DL Project)**):

```powershell
python -m ipykernel install --user --name xray-project --display-name "Python (DL Project)"
```

In VS Code: open a notebook, click **Select Kernel** (top right), choose **Jupyter Kernel...**, then **Python (DL Project)**. (Selecting the `.venv` interpreter directly also works.)

### 5. Download the dataset

1. Open <https://data.mendeley.com/datasets/dpzwsncw97/1> and download `Anatomy Dataset.zip` (~231 MB).
2. Extract it, then copy the **Anatomy Dataset** folder inside `data/raw/` (which already exists after cloning) so the layout is exactly:

```
data/raw/Anatomy Dataset/Chest/
data/raw/Anatomy Dataset/Hand/
data/raw/Anatomy Dataset/Head/
data/raw/Anatomy Dataset/Leg/
data/raw/Anatomy Dataset/Neck/
data/raw/Anatomy Dataset/Pelvis/
data/raw/Anatomy Dataset/Teeth/
```

The raw data is ignored by Git. Never commit it.

### 6. Verify the environment

Open `notebooks/00_test.ipynb`, select the **Python (DL Project)** kernel, and run all cells. You should see:

```
All imports successful!
PyTorch: 2.15.0(+cpu)
Torchvision: 0.29.2(+cpu)
CUDA available: False        # True if you have a working GPU
```

If something fails, see [Troubleshooting](#troubleshooting).

### 7. Project status and the shared split

> **Status:** Tasks 0-2 are implemented (`01_data_exploration.ipynb`, `02_supervised_cnn.ipynb`, `03_zero_shot_clip.ipynb`), and `data/dataset_split.csv` has been generated and committed. Notebooks `04`-`06` are still empty placeholders and will be filled in as each remaining task is completed.

Once Task 0 (`01_data_exploration.ipynb`) is done, `data/dataset_split.csv` will be generated once and committed. From then on, **never regenerate or edit it after the team has agreed on it**, otherwise results stop being comparable between teammates. Always `git pull` first to get the latest version.

*See the section below to get an idea on what files are generated by running the notebooks.*

#### What each notebook generates (in order)

Notebooks `01`-`03` are implemented; `04`-`06` are still empty templates. This section describes how every notebook should work, implemented or not. Run them in order from the `notebooks/` folder. Each notebook should read `data/dataset_split.csv` and write to `results/` (and `models/` / `data/processed/` where needed).

`01_data_exploration.ipynb` creates `data/dataset_split.csv` (image path, label, train/val/test split, duplicate group id) plus audit tables and figures in `results/` (image formats and sizes, class counts, duplicate groups).

`02_supervised_cnn.ipynb` saves the best CNN checkpoint to `models/supervised/` and its test predictions, metrics (accuracy, macro-F1, per-class recall) and confusion matrix to `results/`.

`03_zero_shot_clip.ipynb` caches the CLIP and BiomedCLIP image embeddings in `data/processed/` (reused by the next notebooks) and writes the per-model and per-template macro-F1 tables and failure analysis to `results/`.

`04_few_shot_adaptation.ipynb` writes the few-shot weights to `models/few_shot/` and the macro-F1 vs. k table and error-bar plot (VLM vs. CNN) to `results/`.

`05_text_image_retrieval.ipynb` writes the Precision@5, Precision@10 and mAP tables and the top-5 result figures to `results/`.

`06_novelty_experiment.ipynb` saves any models to `models/novelty/` and the comparison against baselines plus the final summary table of all methods to `results/`. Hand-made annotations, if any, go in a tracked folder (e.g. `data/annotations.csv`), not `data/processed/`.

Files in `results/` and `data/dataset_split.csv` are committed; files in `data/processed/` and `models/` stay local and are regenerated by re-running the notebook.

Each notebook should create its own output folders with `Path(...).mkdir(parents=True, exist_ok=True)`.

#### Conventions for every notebook

Use `device = "cuda" if torch.cuda.is_available() else "cpu"`, and set seeds at the top:

```python
SEED = 42
import random, numpy as np, torch
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
```

### Troubleshooting

| Problem | Fix |
|---|---|
| Kernel *Python (DL Project)* not listed | Re-run step 4 with the venv active, then reload VS Code (`Developer: Reload Window`). |
| `ModuleNotFoundError` in a notebook | Wrong kernel selected; switch to *Python (DL Project)*. |
| `pip install` fails on a pinned version | Check `python --version` is 3.11 and pip is up to date. Tell the team before changing pins. |
| Image path not found | The folder must be exactly `data/raw/Anatomy Dataset/<Class>/` (watch for double nesting after unzip). |
| Huge notebook diffs in Git | Clear outputs before committing (see [conventions](#team-workflow-conventions)). |

---

## Tasks and how they map to the project

All teams complete Tasks 0-5, using **one shared test split** so all results are directly comparable.

### Task 0: Data audit and splits (`01_data_exploration.ipynb`)

- Audit image formats, sizes, grayscale vs RGB, and burned-in text or markers (L/R markers, annotations), which are potential shortcuts for models.
- Detect near-duplicates (perceptual hashing with `ImageHash`, or embedding similarity) and keep each duplicate group in the **same split**.
- Create a **stratified 70 / 15 / 15** train/val/test split with a fixed seed, group-aware so duplicates don't leak. Save it as `data/dataset_split.csv` (e.g. columns `filepath`, `label`, `split`, `group_id`).
- *Project role:* the foundation. Every later notebook loads this CSV and never makes its own split.
- *Outputs:* `data/dataset_split.csv`, tracked `data/duplicate_review.csv` (manual near-duplicate decisions), and audit tables and figures in `results/`. Review non-exact candidates in the CSV by setting `confirmed_near_duplicate` to `True` or `False`; blank candidates are conservatively kept in the same split group until reviewed. Do not put this reviewed file under ignored `data/processed/`.

### Task 1: Supervised baseline (`02_supervised_cnn.ipynb`)

- Fine-tune one ImageNet-pretrained CNN (ResNet-50, DenseNet-121, or MobileNetV3) via `torchvision`.
- Handle class imbalance (weighted loss, focal loss, or oversampling; the dataset runs from 353 Chest to 85 Head) and **justify the choice**.
- Report accuracy, **macro-F1**, per-class recall, and a confusion matrix. Tune on validation, report on test once.
- *Project role:* the supervised reference. Its architecture and training code are reused in Task 3 (CNN trained on k images per class) and as a Task 5 baseline. Checkpoints go to `models/supervised/`.

### Task 2: Zero-shot vision-language classification (`03_zero_shot_clip.ipynb`)

- Classify the test set with **no training** using two models via `open_clip`: a general CLIP and a medical one (BiomedCLIP).
- Write **at least 3 prompt templates** (e.g. "an X-ray of a {}", "a radiograph of the human {}", "a medical image showing the {}") and try **prompt ensembling**.
- Report macro-F1 per model and per template, and analyze **which classes fail and why** (e.g. Head/Neck/Teeth overlap).
- *Project role:* picks the better VLM for Task 3. Cache image embeddings in `data/processed/` so Tasks 3-5 don't recompute them. Choose prompts on validation.

### Task 3: Few-shot adaptation (`04_few_shot_adaptation.ipynb`)

- Using the better model from Task 2, adapt it with **k = 1, 4, 8, 16** labeled images per class (linear probe on image embeddings at minimum; CoOp-style prompt learning is a bonus).
- Train the Task 1 CNN on the **same k images per class**.
- Repeat every setting with **3 random seeds**, plot macro-F1 vs. k for both approaches with **error bars**, and state at what k the CNN catches up.
- *Project role:* answers "how much labeled data do you need?". The k-shot samples come from the **train** split only. The plot goes to `results/figures/`, the numbers to `results/tables/`.

### Task 4: Text-to-image retrieval (`05_text_image_retrieval.ipynb`)

- Build a search system: a text query returns the top-k **test** images ranked by cosine similarity of embeddings.
- Evaluate with **Precision@5, Precision@10, and mAP**, using the class names and **at least 5 free-text queries** written by the team (e.g. "dental panoramic radiograph").
- Show the top 5 results for 3 queries, **including one failure**, and explain it.
- *Project role:* reuses the cached embeddings from Task 2. Retrieval grids go to `results/figures/`.

### Task 5: Novelty, required (`06_novelty_experiment.ipynb`)

Each team proposes and tests **one idea beyond Tasks 1-4**, compared against our own baselines on the same test split. A sound negative result earns full marks. Re-running Tasks 1-4 with a different model does **not** count.

Example directions: anatomy-aware descriptive prompts; hierarchical zero-shot (region, then body part); pseudo-labeling with the zero-shot model to train the CNN; CNN + VLM fusion; unknown-class detection with out-of-dataset body parts; composed retrieval queries; new annotations (view, laterality, age group, implants); cross-dataset generalization.

Requirements:
- **Proposal** (Phase 2): one paragraph (idea, why it might work, how it will be tested), approved by the instructor before work starts.
- **Related-work check:** 3-5 papers showing the idea isn't a copy of existing work.
- **Controlled comparison:** same test split, same baseline, **at least 3 random seeds**.
- *Project role:* artifacts go to `models/novelty/`. Any new annotations (CSV) must be documented and tracked in Git, not stored under ignored folders.

---

## Rules (read before touching the test set)

- **The test split is touched only for final evaluation.** Tune everything (prompts, hyperparameters, thresholds, model selection) on validation. Evaluating on test during tuning costs **-3**.
- **No label leakage through text.** Text must add information or be absent at test time. Turning the class label into a caption and feeding it to the model earns **zero** for that task.
- **Do not use an LLM to invent clinical findings or reports** for the images.
- Pretrained models and public code are allowed **if cited**. AI coding assistants are allowed **if declared in the report**. Undeclared AI use or uncited code costs **-3** plus an academic-integrity review.
- Free GPUs (Colab/Kaggle) are enough for all required tasks.

---

## Deliverables, timeline and grading

| Phase | Dates | Work | Due | Marks |
|---|---|---|---|---|
| 1. Data and baseline | 5 Nov - 26 Nov 2026 | Tasks 0 and 1 | **26 Nov 2026:** split CSV + 1-page checkpoint report | 5 |
| 2. Multimodal experiments | 27 Nov - 17 Dec 2026 | Tasks 2, 3, 4 + novelty proposal | **3 Dec 2026:** novelty proposal<br>**17 Dec 2026:** Phase 2 results report | 10 |
| 3. Novelty and final | 18 Dec 2026 - 5 Jan 2027 | Task 5, final report, presentation | **5 Jan 2027:** final report, code, presentation | 15 |

Deliverables:
1. **Code:** this repository, which must run end to end from this README with fixed seeds, the split CSV, and `requirements.txt`.
2. **Report:** 6-8 pages, conference format (Introduction, Data, Methods, Results, Discussion, Limitations), including a **summary table comparing all methods on the same test set**.
3. **Presentation:** 10 min + 5 min questions; every member presents and answers on their own work.
4. **Contribution statement:** one paragraph on who did what (see below).

Grading (30 total): Task 0 (2), Task 1 (3), Task 2 (3), Task 3 (3), Task 4 (3), novelty proposal (1), novelty originality/related work (2), novelty experiment (3), novelty analysis (2), final report (4), code and reproducibility (1), presentation (3).

---

## Team workflow conventions

- **Pull before you work, commit small, push often.** Use a branch per task (e.g. `task2-zero-shot`) and merge via pull request.
- **One owner per notebook** to avoid notebook merge conflicts; coordinate before editing someone else's.
- **Clear notebook outputs before committing** (or keep them lightweight). Never commit images from `data/raw/` or weights from `models/`.
- **Don't change shared contracts silently:** `dataset_split.csv`, seeds, and class order.
- **Save every number that goes into the report** as a CSV in `results/tables/` and every figure in `results/figures/`, so the report can be reproduced from the repo.
- Use the same class order everywhere: `Chest, Hand, Head, Leg, Neck, Pelvis, Teeth` (alphabetical).

---

## Contribution statement

> _To be completed before final submission (one paragraph stating who did what)._

| Member | Responsibilities |
|---|---|
| _Name 1_ | |
| _Name 2_ | |
| _Name 3_ | |
| _Name 4_ | |

---

## Citations and AI-assistant declaration

- Dataset: Mahmud, A. (2026). *A Multi-Class X-ray Image Dataset for Human Anatomy Classification*, Mendeley Data, V1. doi: [10.17632/dpzwsncw97.1](https://doi.org/10.17632/dpzwsncw97.1). CC BY 4.0.
- Models and libraries to cite in the report: CLIP, BiomedCLIP, OpenCLIP (`open_clip_torch`), PyTorch/torchvision, scikit-learn, ImageHash. Add any further papers or code used.
- AI coding assistant use: _declare tools and how they were used here and in the report._
