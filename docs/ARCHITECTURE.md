# Architecture and MLOps design

## System flow

```mermaid
flowchart LR
  A[Public pinned CSVs] --> B[Validate and redact]
  B --> C[Split by resume group]
  C --> D[Train only TF-IDF]
  C --> E[Frozen MiniLM embeddings]
  D --> F[v1 lexical classifier]
  D --> G[v2 semantic hybrid classifier]
  E --> G
  F --> H[Validation selection]
  G --> H
  H --> I[Test evaluation and MLflow]
  I --> J[Checksummed bundles and registry]
  J --> K[FastAPI and browser UI]
  K --> L[Numeric SQLite telemetry]
  L --> M[Reference versus current KS drift]
```

## Features and learning

Both versions start with TF-IDF cosine, job-mentioned skill coverage, skill Jaccard, token overlap relative to the job and character-length ratio. v2 adds MiniLM cosine. Each document is tokenized into 220-token chunks with a 190-token stride; normalized chunk embeddings are averaged and normalized again. MiniLM has 384 output dimensions. The aggregate embeds the whole document rather than relying only on its opening paragraph.

For each version, training compares a standardized, balanced logistic regression and a balanced histogram gradient boosting classifier. The validation macro-F1 chooses the classifier. The winning classifier per version is evaluated on the test set once after selection. The default version is chosen using validation macro-F1. This is a comparison of practical model recipes; because the chosen classifier can differ, it is not a controlled causal claim that one extra feature alone explains the difference.

## Versioning and artifact contracts

Each training execution creates a timestamped model directory. Its bundles store the vectorizer, classifier, version, feature names and run identifier. A SHA-256 checksum is verified before local loading. Use only trusted locally produced joblib files: the checksum detects accidental modification relative to the registry; it is not a cryptographic signature against an attacker who can also edit the registry.

MLflow records parameters, validation/test metrics, dataset digest and the application bundle. The registered sklearn model accepts **engineered numeric feature arrays**. Full application inference also requires the TF-IDF vectorizer, skill logic and, for v2, separately versioned encoder. Registry aliases mark candidates and the validation champion. A temporary registry file is atomically replaced after both model entries finish. Existing serving processes keep their loaded generation; restart the server after retraining. Retraining should be performed while the app is stopped to keep the job catalog, drift reference and registry in sync.

## Serving and monitoring

FastAPI serves local HTML/CSS/JavaScript and JSON endpoints in one process. Files are read as bytes for parsing, and text is not retained after the request. Multipart upload handling may temporarily spool a file before it is closed. Prediction telemetry stores only timestamps, versions, fit indices, latency and four numeric features. HTTP request counters and histograms are exposed in Prometheus format at `/metrics`.

The drift detector compares the last 500 scored observations against training reference features. It waits for at least 30 observations, performs a two-sample Kolmogorov–Smirnov test on each of four features, uses a Bonferroni threshold of 0.01/4 and additionally requires KS distance above 0.20. These thresholds are demonstration defaults. Correlated repeated observations and multiple monitoring windows limit a simple p-value interpretation. Input drift does not establish concept drift or model degradation without fresh labels. The numerical simulation is explicitly separated from live records.

## Delivery and automation

GitHub Actions runs tests on push and pull requests. Pushes to `main` also download data, retrain, verify artifacts, build a non-root Docker image and smoke-test readiness. This configuration is provided but is not evidence of a completed remote GitHub run. The local app is the deployment demonstrated for CIE-3. Public publishing and registry pushes are not configured.
