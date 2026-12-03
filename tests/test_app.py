import base64
import io
import json
import sqlite3
import threading
import time

import pytest

from app import create_app, database
from detect import AudioInputError, ModelUnavailable


def fake_detect(path, progress=None):
    if progress:
        progress(50)
    return {'prediction': 'Human', 'confidence': .9, 'risk_score': .1,
            'confidence_level': 'High', 'model_used': 'test-model', 'model_revision': 'test-revision',
            'metadata': {'duration_seconds': 2.5, 'truncated': False},
            'indicators': ['test'], 'processing_time_ms': 12}


@pytest.fixture
def application(tmp_path):
    instance = create_app({'TESTING': True, 'DATA_DIR': str(tmp_path / 'data'),
        'UPLOAD_DIR': str(tmp_path / 'uploads'), 'SECRET_KEY': 'test-only-secret',
        'SESSION_COOKIE_SECURE': False, 'DETECT_FUNCTION': fake_detect})
    yield instance
    instance.extensions['inference_executor'].shutdown(wait=True)


def client_for(app):
    client = app.test_client()
    token = client.get('/api/config').json['data']['csrf_token']
    return client, {'X-CSRF-Token': token}


def upload(client, headers, filename='speech.wav', content=b'audio'):
    return client.post('/api/predict', headers=headers,
                       data={'audio': (io.BytesIO(content), filename)})


def wait_for_job(client, job_id):
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        response = client.get('/api/jobs/' + job_id)
        assert response.status_code == 200
        if response.json['data']['status'] in ('complete', 'failed'):
            return response.json['data']
        time.sleep(.01)
    pytest.fail('Job did not finish')


def test_upload_result_history_and_cleanup(application):
    client, headers = client_for(application)
    response = upload(client, headers, 'microphone.webm')
    assert response.status_code == 202
    result = wait_for_job(client, response.json['data']['job_id'])
    assert result['status'] == 'complete'
    assert result['result']['filename'] == 'microphone.webm'
    assert result['result']['timestamp'].endswith('+00:00')
    row = client.get('/api/history').json['data'][0]
    assert row['duration_seconds'] == 2.5
    assert row['model_used'] == 'test-model'
    assert row['model_revision'] == 'test-revision'
    assert client.get('/api/stats').json['data']['total'] == 1
    assert sum(x['count'] for x in client.get('/api/stats').json['data']['timeline']) == 1
    application.extensions['inference_executor'].shutdown(wait=True)
    from pathlib import Path
    assert list(Path(application.config['UPLOAD_DIR']).iterdir()) == []


def test_history_is_private_and_deletions_are_scoped(application):
    first, headers = client_for(application)
    job_id = upload(first, headers).json['data']['job_id']
    wait_for_job(first, job_id)
    second, other_headers = client_for(application)
    assert second.get('/api/history').json['data'] == []
    assert second.get('/api/stats').json['data']['total'] == 0
    assert second.get('/api/jobs/' + job_id).status_code == 404
    assert second.delete('/api/history/' + job_id, headers=other_headers).status_code == 404
    second.delete('/api/history/clear', headers=other_headers)
    assert len(first.get('/api/history').json['data']) == 1
    assert first.delete('/api/history/' + job_id, headers=headers).status_code == 200
    assert first.get('/api/jobs/' + job_id).status_code == 404


@pytest.mark.parametrize('payload', [None, [], 42, {}, {'audio_base64': '!!!!'},
    {'audio_base64': 'YQ==', 'ext': []}, {'audio_base64': 'YQ==', 'filename': 42},
    {'audio_base64': ''}, {'audio_base64': 'YQ==', 'filename': ''}])
def test_malformed_inputs_are_json_errors(application, payload):
    client, headers = client_for(application)
    response = client.post('/api/predict', data=json.dumps(payload),
                           content_type='application/json', headers=headers)
    assert response.status_code in (400, 415)
    assert response.json['success'] is False


def test_json_backwards_compatible_field_names(application):
    client, headers = client_for(application)
    response = client.post('/api/predict', json={'audio_b64': base64.b64encode(b'audio').decode(),
        'filename': 'legacy.wav', 'extension': '.wav'}, headers=headers)
    assert response.status_code == 202
    assert wait_for_job(client, response.json['data']['job_id'])['status'] == 'complete'


def test_empty_oversize_unsupported_and_csrf(application):
    client, headers = client_for(application)
    assert upload(client, headers, content=b'').status_code == 400
    application.config['MAX_AUDIO_BYTES'] = 4
    assert upload(client, headers, content=b'12345').status_code == 413
    assert upload(client, headers, filename='payload.txt').status_code == 415
    assert upload(client, {}).status_code == 403
    assert client.delete('/api/history/clear', headers={**headers, 'Origin': 'https://evil.example'}).status_code == 403


def test_busy_queue_and_health_remain_responsive(application):
    gate = threading.Event()
    def slow_detect(path, progress=None):
        gate.wait(timeout=5)
        return fake_detect(path, progress)
    application.config['DETECT_FUNCTION'] = slow_detect
    first, headers = client_for(application)
    second, headers2 = client_for(application)
    third, headers3 = client_for(application)
    try:
        assert upload(first, headers).status_code == 202
        assert upload(first, headers).status_code == 429
        assert upload(second, headers2).status_code == 202
        assert upload(third, headers3).status_code == 429
        assert first.get('/api/health').status_code == 200
    finally:
        gate.set()


@pytest.mark.parametrize('failure,code', [(AudioInputError('Invalid audio'), 422),
    (ModelUnavailable('Model offline'), 503), (RuntimeError('private internal details'), 500)])
def test_job_failures_are_clear_and_cleaned(application, failure, code):
    def fail(path, progress=None):
        raise failure
    application.config['DETECT_FUNCTION'] = fail
    client, headers = client_for(application)
    job_id = upload(client, headers).json['data']['job_id']
    job = wait_for_job(client, job_id)
    assert job['status'] == 'failed'
    assert job['error_code'] == code
    assert 'private internal details' not in job['error']
    assert client.get('/api/history').json['data'] == []


def test_pagination_and_full_timeline(application):
    client, _ = client_for(application)
    with client.session_transaction() as session:
        owner = session['owner_id']
    from app import utcnow
    with database(application.config['DB_PATH']) as db:
        db.executemany('''INSERT INTO history(id,timestamp,filename,prediction,confidence,risk_score,
            conf_level,owner_id) VALUES(?,?,?,?,?,?,?,?)''',
            [(str(i), utcnow(), 'sample.wav', 'Human', .9, .1, 'High', owner) for i in range(205)])
    first = client.get('/api/history?limit=500').json
    assert len(first['data']) == 200 and first['has_more']
    second = client.get('/api/history?offset=200').json
    assert len(second['data']) == 5 and not second['has_more']
    assert sum(x['count'] for x in client.get('/api/stats').json['data']['timeline']) == 205
    for query in ['limit=-1', 'limit=abc', 'offset=-1', 'limit=0', 'offset=no']:
        assert client.get('/api/history?' + query).status_code == 400


def test_health_detects_database_and_model_failure(application, monkeypatch):
    import app as module
    client, _ = client_for(application)
    monkeypatch.setattr(module, 'model_status', lambda: 'unavailable')
    assert client.get('/api/health').status_code == 503
    monkeypatch.setattr(module, 'model_status', lambda: 'ready')
    with database(application.config['DB_PATH']) as db:
        db.execute('DROP TABLE history')
    response = client.get('/api/health')
    assert response.status_code == 503 and response.json['data']['database'] == 'error'


def test_restart_and_legacy_database_migration(tmp_path):
    data = tmp_path / 'data'; data.mkdir()
    with sqlite3.connect(data / 'history.db') as db:
        db.execute('''CREATE TABLE history(id TEXT PRIMARY KEY, timestamp TEXT, filename TEXT,
            prediction TEXT, confidence REAL, risk_score REAL, conf_level TEXT,
            duration REAL, proc_ms REAL, indicators TEXT)''')
        db.execute("INSERT INTO history VALUES('legacy','2026-01-01','private.wav','Human',.9,.1,'High',1,1,'[]')")
    settings = {'TESTING': True, 'DATA_DIR': str(data), 'UPLOAD_DIR': str(tmp_path / 'uploads')}
    first = create_app(settings)
    with database(first.config['DB_PATH']) as db:
        db.execute("INSERT INTO jobs(id,owner_id,filename,status,created_at) VALUES('interrupted','owner','audio.wav','running','2026-01-01')")
    second = create_app(settings)
    assert first.secret_key == second.secret_key
    client, _ = client_for(second)
    assert client.get('/api/history').json['data'] == []
    with database(second.config['DB_PATH']) as db:
        assert db.execute('SELECT COUNT(*) FROM history').fetchone()[0] == 1
        assert db.execute("SELECT status FROM jobs WHERE id='interrupted'").fetchone()[0] == 'failed'
    first.extensions['inference_executor'].shutdown()
    second.extensions['inference_executor'].shutdown()
