# Dataset card

## Source and intended use

The project downloads the publicly hosted `cnamuangtoun/resume-job-description-fit` benchmark from Hugging Face, revision `08978e21714984bb417547d2c0f9b477f5298163`. Source URL: https://huggingface.co/datasets/cnamuangtoun/resume-job-description-fit. The repository contains CSV files with `resume_text`, `job_description_text` and `label` columns. Labels are No Fit, Potential Fit and Good Fit. This external benchmark is separate from our handwritten fictional UI examples.

The uploader does not document a data license, collection consent, annotator process or verification against real hiring outcomes. Public availability does not establish unrestricted redistribution rights. Therefore the source ZIP excludes raw files, processed pair tables and the extracted job catalog. A user can run the explicit download pipeline for local educational analysis. Model metrics measure agreement with benchmark labels and should not be interpreted as validated employment suitability.

## Preparation and split

The two source CSVs contain 8,000 rows in total. We reject nulls, invalid labels, and pairs with fewer than 80 characters on either side, normalize whitespace, remove every pair with conflicting labels, and deduplicate identical pairs. There are 7,964 remaining pairs, 643 normalized/redacted unique resumes and 350 descriptions. Six conflicting pair identities are removed; 36 rows in total are removed through the combined filters.

Email, URL and phone-like patterns are redacted. This is a best-effort transformation, **not complete anonymization**: names, addresses, organizations and other personal information can remain in public benchmark text. The interface uses fictional examples for repeatable demonstrations. It never displays benchmark resume text.

The source partitions are pooled and re-split with `GroupShuffleSplit`, seed 42, targeting 70%/15%/15% of resume groups. Actual pair proportions differ because group sizes vary. After redaction, resumes with the same lowercase normalized text receive the same SHA-256 group identity. There is no exact resume-group overlap between training, validation and test.

| Split | Pairs | Resumes | No Fit | Potential Fit | Good Fit |
|---|---:|---:|---:|---:|---:|
| Train | 5,751 | 450 | 2,850 | 1,420 | 1,481 |
| Validation | 1,032 | 96 | 492 | 275 | 265 |
| Test | 1,181 | 97 | 645 | 286 | 250 |

There are **299 job descriptions shared between train and test**. The evaluation is about generalization to held-out resumes in an overlapping job catalog. It does not establish performance on both unseen resumes and unseen jobs. Exact grouping also cannot rule out near-duplicate resume variants.

## Reproducibility

`data/source_manifest.json` records pinned URLs, revision, file sizes and SHA-256 digests. `data/data_profile.json` records filters, class counts, split sizes, overlap and a digest of cleaned rows. TF-IDF is fitted exclusively on training documents. The pretrained encoder is frozen and pinned to revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` in the source configuration; its downloaded identity is also recorded under `models/encoder/careerfit_revision.json`. Its pretrained weights are not fine-tuned on the benchmark.

Train SHA-256: `b86fa488a21258015de1750633a9ac410f701ff96bf533f68978dbe3adec6d40`.

Test SHA-256: `f3c48f4cc3559bf192ebb9c241a30c601b5b8b3eee6f1656dd4d26dfd4b0887a`.

## Deployment limitations

English text is expected. Scanned/image-only PDFs require OCR outside this application. Skill extraction is a fixed dictionary of aliases with word boundaries; it does not infer proficiency, distinguish all negated mentions, or identify every domain-specific skill. Historical benchmark job descriptions are not current vacancies. Matching indices and uncalibrated classifier outputs are career-exploration aids, not hiring probabilities or automated employment decisions.
