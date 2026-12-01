FROM python:3.12-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 CAREERFIT_HOME=/app HF_HUB_OFFLINE=1
COPY pyproject.toml requirements-lock.txt ./
COPY careerfit ./careerfit
RUN pip install --no-cache-dir -r requirements-lock.txt
COPY models ./models
COPY data/processed/jobs.json ./data/processed/jobs.json
COPY data/data_profile.json data/source_manifest.json ./data/
RUN useradd --create-home --uid 10001 careerfit && mkdir runtime && chown -R careerfit:careerfit /app
USER careerfit
EXPOSE 8000
HEALTHCHECK --interval=30s --start-period=30s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/ready')"
CMD ["uvicorn", "careerfit.api:app", "--host", "0.0.0.0", "--port", "8000"]
