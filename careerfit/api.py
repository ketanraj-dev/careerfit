"""One local FastAPI process serves both the UI and documented inference API."""
import json
import time
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from pydantic import BaseModel, Field, field_validator

from careerfit.config import MODELS
from careerfit.examples import EXAMPLES
from careerfit.monitor import drift_demo, monitoring_snapshot
from careerfit.parsing import MAX_BYTES, parse_resume
from careerfit.service import MatchingService

app=FastAPI(title="CareerFit AI",version="1.0.0",description="CIE-3: local resume–job matching and observable model comparison")
STATIC=Path(__file__).parent / "static"
app.mount("/static",StaticFiles(directory=STATIC),name="static")
REQUESTS=Counter("careerfit_http_requests_total","HTTP requests",["method","route","status"])
LATENCY=Histogram("careerfit_http_request_seconds","Request duration",["route"])


@app.middleware("http")
async def metrics(request,call_next):
    start=time.perf_counter()
    response=await call_next(request)
    route=request.scope.get("route")
    label=route.path if route else "unmatched"
    REQUESTS.labels(request.method,label,str(response.status_code)).inc()
    LATENCY.labels(label).observe(time.perf_counter()-start)
    return response


@lru_cache(maxsize=1)
def service():
    try:
        return MatchingService()
    except (RuntimeError, FileNotFoundError) as exc:
        raise HTTPException(503,str(exc)) from exc


class MatchRequest(BaseModel):
    resume_text: str=Field(min_length=40,max_length=50000)
    job_description: str=Field(min_length=40,max_length=50000)
    model_version: str|None=Field(default=None,pattern=r"^v[12]$")

    @field_validator("resume_text","job_description")
    @classmethod
    def meaningful(cls,value):
        if len(value.strip())<40:
            raise ValueError("Please provide at least 40 non-whitespace characters.")
        return value.strip()


class RankRequest(BaseModel):
    resume_text: str=Field(min_length=40,max_length=50000)
    model_version: str|None=Field(default=None,pattern=r"^v[12]$")
    top_k: int=Field(default=5,ge=1,le=20)

    @field_validator("resume_text")
    @classmethod
    def meaningful(cls,value):
        if len(value.strip())<40:
            raise ValueError("Please provide at least 40 non-whitespace characters.")
        return value.strip()


@app.get("/",include_in_schema=False)
def home():
    return FileResponse(STATIC / "index.html")


@app.get("/api/health")
def health():
    return {"status":"ok","application":"CareerFit AI","trained":(MODELS / "registry.json").exists()}


@app.get("/api/ready")
def ready():
    current=service()
    if not (MODELS / "encoder" / "config.json").exists():
        raise HTTPException(503,"Semantic encoder missing; rerun training.")
    return {"status":"ready","champion":current.registry["champion"],"run_key":current.registry["run_key"]}


@app.get("/api/examples")
def examples():
    return {"fictional_examples":True,"examples":EXAMPLES}


@app.get("/api/models")
def models():
    return service().registry


@app.post("/api/parse")
async def parse(file:UploadFile=File(...)):
    content=await file.read(MAX_BYTES+1)
    await file.close()
    try:
        text=parse_resume(file.filename or "",content)
    except ValueError as exc:
        raise HTTPException(400,str(exc)) from exc
    return {"text":text,"characters":len(text),"saved":False}


@app.post("/api/match")
def match(body:MatchRequest):
    return service().match(body.resume_text,body.job_description,body.model_version)


@app.post("/api/compare")
def compare(body:MatchRequest):
    current=service()
    return {"champion":current.registry["champion"],"results":[current.match(body.resume_text,body.job_description,v) for v in ("v1","v2")]}


@app.post("/api/rank")
def rank(body:RankRequest):
    return service().rank(body.resume_text,body.model_version,body.top_k)


@app.get("/api/monitoring")
def monitoring():
    return monitoring_snapshot()


@app.get("/api/monitoring/demo")
def simulation():
    service()
    return drift_demo()


@app.get("/metrics",include_in_schema=False)
def prometheus():
    return Response(generate_latest(),media_type=CONTENT_TYPE_LATEST)
