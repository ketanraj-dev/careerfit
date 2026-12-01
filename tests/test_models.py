import pytest
from careerfit.config import MODELS
from careerfit.examples import EXAMPLES

pytestmark=pytest.mark.skipif(not (MODELS/'registry.json').exists(),reason='Run the training pipeline for artifact integration checks.')


def test_stored_models_produce_valid_distributions():
    from careerfit.service import MatchingService
    service=MatchingService()
    for version in ('v1','v2'):
        result=service.match(EXAMPLES[0]['resume'],EXAMPLES[0]['job'],version,record=False)
        assert 0<=result['fit_score']<=100
        assert sum(result['probabilities'].values())==pytest.approx(1)
        assert result['model_version']==version


def test_champion_uses_validation_not_test():
    from careerfit.service import MatchingService
    registry=MatchingService().registry
    best=max(registry['models'],key=lambda m:m['validation']['macro_f1'])
    assert best['version']==registry['champion']
    assert registry['dataset']['resume_overlap_across_splits']==0


def test_artifact_api_end_to_end(tmp_path,monkeypatch):
    import careerfit.monitor as monitor
    from fastapi.testclient import TestClient
    from careerfit.api import app
    monkeypatch.setattr(monitor,'RUNTIME',tmp_path)
    client=TestClient(app)
    body={'resume_text':EXAMPLES[0]['resume'],'job_description':EXAMPLES[0]['job'],'model_version':'v2'}
    assert client.get('/api/ready').status_code==200
    result=client.post('/api/match',json=body)
    assert result.status_code==200 and result.json()['model_version']=='v2'
    compared=client.post('/api/compare',json=body)
    assert len(compared.json()['results'])==2
    ranked=client.post('/api/rank',json={'resume_text':EXAMPLES[0]['resume'],'top_k':3})
    assert len(ranked.json()['matches'])==3
    assert ranked.json()['matches'][0]['fit_score']>=ranked.json()['matches'][2]['fit_score']
    snapshot=client.get('/api/monitoring').json()
    assert snapshot['total_predictions']==4
    demo=client.get('/api/monitoring/demo').json()
    assert demo['stored_in_live_telemetry'] is False
    assert demo['shifted']['status']=='drift_detected'
