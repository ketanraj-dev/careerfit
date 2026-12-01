# CareerFit AI

An end-to-end **CIE-3 MLOps project** for resume–job matching, missing-skill analysis, model comparison and numeric feature-drift monitoring. A FastAPI server serves an accessible HTML/CSS/JavaScript interface and a documented JSON API. No paid API key is required.

## Start the prepared project

From this folder:

```bash
.venv/bin/python -m careerfit.cli serve
```

Open **http://127.0.0.1:8000**. Load a fictional example, click **Find my fit**, then visit **Model lab** and **Monitoring**. API docs: http://127.0.0.1:8000/docs.

On this prepared Mac, you can also double-click `start.command` to launch the server in Terminal. Open the local URL after the server starts. Stop the server with Control-C before retraining or starting another instance on the same port.

## Set up on a new machine

Requires **Python 3.12**, an internet connection for installation and the first pipeline run, and about 2 GB of free disk space. The actual workspace installation is larger because it contains build caches. A CPU is sufficient.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lock.txt
python -m careerfit.cli pipeline
python -m careerfit.cli serve
```

On Windows, activate with `.venv\Scripts\activate` and use `python`. If you use uv, `uv venv --python 3.12` can create the environment. Keep the terminal in the repository root. Once trained, matching works without internet using the downloaded encoder and stored model bundles.

## What is implemented

- PDF, DOCX and UTF-8 TXT resume parsing; text can also be pasted.
- Three-class fit prediction: No Fit, Potential Fit and Good Fit.
- **v1:** train-only TF-IDF and explicit lexical/skill features.
- **v2:** those features plus frozen, chunk-averaged MiniLM semantic embeddings.
- Validation-based classifier selection and champion selection, with separate test metrics.
- Dictionary-based detected skills, text-level gaps and actionable resume suggestions.
- Ranking against 350 deduplicated historical benchmark descriptions, with source text available.
- MLflow experiment tracking, registered classifier versions and candidate/champion aliases.
- Checksummed application model bundles, pinned source revision and dataset checksums.
- Automated validation, parsing, leakage, inference and API tests; GitHub Actions configuration.
- Local SQLite telemetry, Prometheus HTTP metrics and a minimum-sample KS drift detector.
- Dockerfile, Compose configuration, health/readiness endpoints and a container CI job.

## Pipeline commands

```bash
python -m careerfit.cli download    # public source files, pinned revision
python -m careerfit.cli prepare     # validation, redaction, resume-grouped splitting
python -m careerfit.cli train       # compare models, log runs, save selected bundles
python -m careerfit.cli verify      # checksums and inference for both stored models
python -m careerfit.cli drift-demo  # isolated synthetic feature-shift demonstration
python -m pytest --cov=careerfit
```

Run MLflow from this same directory in a second terminal:

```bash
.venv/bin/mlflow server --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000
```

Open http://127.0.0.1:5000. Registered MLflow objects are **classifiers on engineered numeric features**. Their input is not raw resume text. The application bundle also contains the fitted TF-IDF vectorizer; v2 additionally uses the separately stored MiniLM encoder. The FastAPI service performs the full text-to-prediction path.

## Run with Docker

Train locally first so `models/`, `data/processed/jobs.json` and the data manifests exist. Start Docker Desktop, then:

```bash
docker compose up --build
```

Open http://127.0.0.1:8000. The container uses a non-root account, local encoder, readiness health check and a named telemetry volume. Stop it with `docker compose down`. To rebuild after retraining, run `docker compose up --build` again.

## Data and evaluation

Source: [cnamuangtoun/resume-job-description-fit](https://huggingface.co/datasets/cnamuangtoun/resume-job-description-fit), pinned to revision `08978e21714984bb417547d2c0f9b477f5298163`. The public benchmark contains 8,000 externally sourced pairs; 7,964 remain after cleaning. We pool the source splits and create new resume-grouped splits because repeatedly occurring resumes must not cross evaluation boundaries. See [docs/DATA_CARD.md](docs/DATA_CARD.md).

The source uploader does not provide a data license or verified label provenance. Raw benchmark files and full pair tables are excluded from the distributable ZIP. The download command fetches them for a local educational experiment. The bundled job catalog in the **local workspace** is not a live vacancy feed. No claim is made that labels represent actual hiring decisions. The score is `100 × [P(Good Fit) + 0.5 × P(Potential Fit)]`, not a chance of employment.

## Folder map

| Path | Purpose |
|---|---|
| `careerfit/data.py` | Download, validate, clean, redact and split |
| `careerfit/features.py`, `skills.py` | TF-IDF, token chunks, embeddings and skill dictionary |
| `careerfit/train.py` | Two-model training, evaluation and MLflow registration |
| `careerfit/service.py` | Shared matching and ranking inference |
| `careerfit/api.py`, `static/` | API and browser interface |
| `careerfit/monitor.py` | SQLite telemetry and feature-drift checks |
| `tests/` | Automated checks |
| `docs/` | Architecture, data card, demonstration and viva preparation |
| `models/` | Local trained artifacts and encoder; generated by pipeline |
| `output/` | CIE-3 report, presentation and submission bundle |

## Submission details

Semester VII · RV University · School of Computer Science and Engineering.

| Member | USN |
|---|---|
| Ketan Raj | 1RVU23BSC065 |
| Riya H | 1RVU23BSC120 |
| Kuldeep Singh | 1RVU23BSC073 |
| Abhishek Nair | 1RVU23BSC003 |

Course code and faculty name are intentionally blank in the report. See `docs/DEMO_AND_VIVA.md` for the demo sequence, a proposed four-person presentation split, and viva questions. The project has no login or public hosting configuration; run it on loopback for the college demonstration.
