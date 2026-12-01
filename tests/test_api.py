import pytest
from fastapi.testclient import TestClient
from careerfit.api import app


@pytest.fixture
def client():
    return TestClient(app)


def test_health_and_ui(client):
    assert client.get('/api/health').json()['status']=='ok'
    assert 'CareerFit' in client.get('/').text
    assert client.get('/static/app.js').status_code==200
    assert client.get('/docs').status_code==200


@pytest.mark.parametrize('body',[
    {'resume_text':'short','job_description':'x'*80},
    {'resume_text':' '*80,'job_description':'x'*80},
    {'resume_text':'x'*80,'job_description':'x'*80,'model_version':'v999'},
    {'resume_text':'x'*50001,'job_description':'x'*80},
])
def test_input_validation(client,body):
    assert client.post('/api/match',json=body).status_code==422


def test_rank_limit(client):
    assert client.post('/api/rank',json={'resume_text':'x'*80,'top_k':1000}).status_code==422


def test_upload_and_parse_error(client):
    response=client.post('/api/parse',files={'file':('resume.txt',b'Python SQL machine learning engineer with three years of experience.','text/plain')})
    assert response.status_code==200 and response.json()['saved'] is False
    assert client.post('/api/parse',files={'file':('resume.exe',b'x'*100)}).status_code==400


def test_examples_are_explicitly_fictional(client):
    assert client.get('/api/examples').json()['fictional_examples'] is True


def test_metrics_route(client):
    response=client.get('/metrics')
    assert response.status_code==200
    assert 'careerfit_http_requests_total' in response.text
