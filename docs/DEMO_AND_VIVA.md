# Demonstration and viva preparation

## Before the assessment

1. Keep this folder and its generated `models/`, `data/processed/jobs.json`, manifests and `.venv` on the laptop. Download and train in advance; the demo then works offline.
2. Start `.venv/bin/python -m careerfit.cli serve` from the project root. Open http://127.0.0.1:8000. If the port is in use, use `serve --port 8001` and open that port.
3. In a second terminal, start `.venv/bin/mlflow server --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000` and open http://127.0.0.1:5000.
4. Open the report and presentation in `output/`. Course code and faculty name still need filling if the teacher requires them. Signatures and dates must be completed by the appropriate people; they have not been fabricated.
5. Run `.venv/bin/python -m pytest` and `.venv/bin/python -m careerfit.cli verify`. Bring the test summary and `output/evidence/` results.

## Six to eight minute live demonstration

1. **Problem (45 sec):** Explain that resumes and job descriptions use different terms. The project compares a lexical baseline and a semantic hybrid, explains text-level skill gaps, and manages the experiment lifecycle.
2. **Input and matching (90 sec):** Load the fictional Data and MLOps example. Select Find my fit. Explain the detected skill coverage and gaps. The index is not a probability of getting hired. Optionally upload a prepared fictional TXT or DOCX from `samples/`.
3. **Model comparison (90 sec):** Open Model lab. Explain test macro-F1 and why it differs from accuracy. Click Compare both models. The same input can receive different scores, but a larger score does not prove that model is better. Show the validation-selected champion and resume-grouped split counts.
4. **Job ranking (45 sec):** Return to the workspace and choose Explore benchmark jobs. Read a source description and use it for a pair analysis. State that this catalog contains historical descriptions, not live vacancies.
5. **MLOps evidence (90 sec):** In MLflow, show the two successful runs, parameters, dataset digest, test/validation metrics, registered models and aliases. Explain that registry models accept numeric features while FastAPI performs complete text preprocessing.
6. **Monitoring (60 sec):** Open Monitoring. A small real window should show insufficient data. Run drift simulation. Explain that baseline and shifted numerical distributions are separate from live telemetry. Feature drift alone cannot prove performance degradation.
7. **Execution and automation (45 sec):** Show the passing test results, `/api/ready`, `/metrics`, Dockerfile and CI workflow. State honestly whether Docker and remote CI were executed; refer to `output/evidence/verification.json`.

## Suggested team speaking roles

These are proposed demonstration roles, not claims about who wrote which component.

| Member | Presentation responsibility |
|---|---|
| Ketan Raj | Problem statement, dataset source, cleaning and grouped split |
| Riya H | TF-IDF, embeddings, fit index and skill-gap explanation |
| Kuldeep Singh | MLflow tracking, model bundles, API and container design |
| Abhishek Nair | Tests, monitoring, drift simulation, results and limitations |

All four members should understand the full flow and be ready to run the app.

## Likely viva questions

**1. Why is this an MLOps project rather than only a matching application?**
It versions source data and model artifacts, separates training from serving, tracks experiments, validates inputs and splits, automates tests and container checks, and monitors numeric input features.

**2. What is TF-IDF?**
Term frequency measures how prominent a term is in a document; inverse document frequency reduces the weight of terms common across documents. L2-normalized vectors allow cosine similarity through a dot product.

**3. What does MiniLM add?**
It maps text chunks to dense 384-dimensional vectors so related language can be similar even without identical words. It is a pretrained, frozen component here, not a model trained from scratch by the team.

**4. Why split by resume?**
Repeated resumes can make a random pair split look better than it generalizes. Grouping all normalized versions with the same exact resume text prevents that exact resume from crossing train, validation and test.

**5. Is all leakage eliminated?**
No. The split protects exact normalized resume identities, but near-duplicate variants can remain. Jobs overlap across train and test, so the result is conditional on an overlapping job catalog.

**6. Why keep a validation set and a test set?**
Validation chooses classifier and default version. The test set estimates agreement with benchmark labels after selection; it is not used to choose the champion.

**7. Why macro-F1?**
Classes are imbalanced. Macro-F1 averages class-specific F1 values equally and exposes poor minority-class performance better than accuracy alone. F1 is the harmonic mean of precision and recall.

**8. What does 70 fit index mean?**
The index is 100 times P(Good Fit) plus half P(Potential Fit). It expresses this classifier's ordinal prediction and is not a hiring probability. The probabilities have not been calibrated on real hiring outcomes.

**9. How are skills extracted?**
A versioned alias dictionary and boundary-aware regular expressions detect mentions. Gaps are job-mentioned skills not detected in the resume, not proof of missing expertise. Optional or negated mentions can be misinterpreted.

**10. Why chunk the resume?**
MiniLM has a limited token window. Overlapping 220-token chunks fit the encoder; averaging them allows later sections to contribute. Averaging can still lose the importance of individual requirements.

**11. What does MLflow store?**
Run parameters, metrics, artifacts and registered feature classifiers. Each application model also needs its vectorizer and v2 encoder. The UI exposes the full application model versions.

**12. How can you reproduce a run?**
Use Python 3.12, the exact dependency pins, pinned data and encoder revisions, source checksums, seed 42 and recorded preprocessing. Numerical results may vary slightly across hardware and library builds.

**13. What is drift?**
A change in the distribution of monitored features relative to the reference. The project checks length, lexical cosine and detected skill coverage. It does not monitor correctness without labelled feedback.

**14. Why 30 observations and multiple-test correction?**
A minimum avoids interpreting very tiny windows; Bonferroni reduces false positives across four tests. The thresholds are configurable demonstration defaults, not universally validated values.

**15. How is privacy handled?**
The local service does not retain uploaded files or input text after a request. It records numeric features only. Public benchmark redaction removes common contacts but does not guarantee complete anonymization.

**16. Is this a real dataset?**
The experiment uses an existing public benchmark downloaded from Hugging Face, rather than invented training pairs. However, the uploader does not document license or verified label provenance. We cannot claim authentic hiring decisions or human annotation based solely on that source.

**17. Does v2 always beat v1?**
No. Compare the actual held-out metrics and individual predictions. The default is selected by validation macro-F1, and each version can select a different classifier recipe.

**18. What happens on an invalid or scanned PDF?**
The API returns a clear error. It rejects encrypted documents, unsupported formats, overly large files and insufficient extracted text. OCR is outside the current scope.

**19. How do you deploy a new model?**
Stop the app, run the training pipeline, verify artifacts and restart so the service loads the new registry. Rebuild Docker if serving in a container. Do not replace files in a live loaded generation.

**20. What would you improve next?**
Use a clearly licensed, expert-labelled matching dataset; evaluate unseen job groups and near-duplicate resumes; improve negation and skill context; add labelled feedback, fairness testing and probability calibration; automate controlled model promotion.
