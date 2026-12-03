"""Flask API with bounded background inference and browser-scoped history."""
import base64
import binascii
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import hmac
import io
import json
import logging
import os
from pathlib import Path
import secrets
import shutil
import sqlite3
import threading
import uuid
from urllib.parse import urlsplit

from flask import Flask, jsonify, render_template, request, session
from werkzeug.exceptions import BadRequest, HTTPException, RequestEntityTooLarge

from detect import AudioInputError, ModelUnavailable, detect, model_status, MAX_DURATION

logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(name)s] %(message)s')
logger = logging.getLogger('app')
BASE_DIR = Path(__file__).resolve().parent
SUPPORTED_EXTS = {'.wav', '.mp3', '.ogg', '.opus', '.flac', '.m4a', '.mp4', '.aac', '.webm'}
MAX_AUDIO_BYTES = 100 * 1024 * 1024


def utcnow():
    return datetime.now(timezone.utc).isoformat(timespec='milliseconds')


@contextmanager
def database(path):
    db = sqlite3.connect(path, timeout=15)
    db.row_factory = sqlite3.Row
    try:
        with db:
            yield db
    finally:
        db.close()


def init_database(path):
    with database(path) as db:
        db.execute('PRAGMA journal_mode=WAL')
        db.execute('''CREATE TABLE IF NOT EXISTS history (
            id TEXT PRIMARY KEY, timestamp TEXT NOT NULL, filename TEXT NOT NULL,
            prediction TEXT NOT NULL, confidence REAL NOT NULL, risk_score REAL NOT NULL,
            conf_level TEXT NOT NULL, duration REAL, proc_ms REAL, indicators TEXT,
            owner_id TEXT, model_used TEXT, metadata TEXT, model_revision TEXT)''')
        columns = {r['name'] for r in db.execute('PRAGMA table_info(history)')}
        for name in ['owner_id', 'model_used', 'metadata', 'model_revision']:
            if name not in columns:
                db.execute(f'ALTER TABLE history ADD COLUMN {name} TEXT')
        # Older shared history is preserved, but never assigned to a new visitor.
        db.execute('CREATE INDEX IF NOT EXISTS history_owner_time ON history(owner_id, timestamp DESC, id DESC)')
        db.execute('''CREATE TABLE IF NOT EXISTS jobs (
            id TEXT PRIMARY KEY, owner_id TEXT NOT NULL, filename TEXT NOT NULL,
            status TEXT NOT NULL, progress INTEGER NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL, result TEXT, error TEXT, error_code INTEGER)''')
        db.execute('CREATE INDEX IF NOT EXISTS jobs_owner ON jobs(owner_id, status)')
        db.execute("UPDATE jobs SET status='failed', error='The server restarted during analysis. Please upload the audio again.', error_code=503 WHERE status IN ('queued','running')")


def create_app(test_config=None):
    app = Flask(__name__)
    app.config.update(
        DATA_DIR=os.environ.get('DATA_DIR', str(BASE_DIR / 'data')),
        UPLOAD_DIR=os.environ.get('UPLOAD_DIR', str(BASE_DIR / 'uploads' / 'audio')),
        MAX_AUDIO_BYTES=MAX_AUDIO_BYTES,
        # Legacy JSON needs room for base64 expansion; actual audio is capped below.
        MAX_CONTENT_LENGTH=140 * 1024 * 1024,
        MAX_FORM_MEMORY_SIZE=1024 * 1024,
        MAX_FORM_PARTS=10,
        SESSION_COOKIE_HTTPONLY=True,
        SESSION_COOKIE_SAMESITE='Lax',
        SESSION_COOKIE_SECURE=os.environ.get('COOKIE_SECURE', 'true' if os.environ.get('RAILWAY_ENVIRONMENT_ID') else 'false').lower() == 'true',
        PERMANENT_SESSION_LIFETIME=timedelta(days=365),
        DETECT_FUNCTION=detect,
        SECRET_KEY=os.environ.get('SECRET_KEY'),
    )
    if test_config:
        app.config.update(test_config)
    data_dir = Path(app.config['DATA_DIR'])
    upload_dir = Path(app.config['UPLOAD_DIR'])
    data_dir.mkdir(parents=True, exist_ok=True)
    upload_dir.mkdir(parents=True, exist_ok=True)
    db_path = str(data_dir / 'history.db')
    app.config['DB_PATH'] = db_path
    if not app.config['SECRET_KEY']:
        secret_path = data_dir / '.session-secret'
        try:
            with secret_path.open('x') as f:
                os.chmod(secret_path, 0o600)
                f.write(secrets.token_hex(32))
        except FileExistsError:
            pass
        app.config['SECRET_KEY'] = secret_path.read_text().strip()
    init_database(db_path)
    # Single worker deployment: interrupted job files belong to this application.
    for path in upload_dir.glob('*'):
        if path.is_file() and path.suffix in SUPPORTED_EXTS:
            try:
                uuid.UUID(path.stem)
                path.unlink()
            except (ValueError, OSError):
                pass
    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='audio-inference')
    slots = threading.BoundedSemaphore(2)  # One active job and at most one waiting.
    admission_lock = threading.Lock()
    app.extensions['inference_executor'] = executor

    def error(message, status):
        return jsonify(success=False, error=message), status

    @app.before_request
    def browser_session():
        if request.path.startswith('/static/') or request.path == '/api/health':
            return None
        if 'owner_id' not in session:
            session['owner_id'] = secrets.token_hex(24)
            session['csrf_token'] = secrets.token_hex(24)
            session.permanent = True
        if request.method in {'POST', 'DELETE', 'PUT', 'PATCH'}:
            origin = request.headers.get('Origin')
            if origin and urlsplit(origin).netloc != request.host:
                return error('Cross-origin requests are not allowed.', 403)
            token = request.headers.get('X-CSRF-Token', '')
            if not hmac.compare_digest(token, session['csrf_token']):
                return error('Your session changed. Reload the page and try again.', 403)

    @app.after_request
    def response_headers(response):
        if not request.path.startswith('/static/'):
            response.headers['Cache-Control'] = 'no-store'
        response.headers['X-Content-Type-Options'] = 'nosniff'
        response.headers['Referrer-Policy'] = 'same-origin'
        response.headers['X-Frame-Options'] = 'SAMEORIGIN'
        return response

    @app.errorhandler(HTTPException)
    def http_error(exc):
        if isinstance(exc, RequestEntityTooLarge):
            return error('File too large. The maximum audio upload is 100 MiB.', 413)
        return error(exc.description, exc.code)

    @app.errorhandler(Exception)
    def unexpected_error(exc):
        logger.exception('Request failed')
        if isinstance(exc, sqlite3.Error):
            return error('History storage is unavailable. Please retry; check the server data volume if this persists.', 503)
        return error('The server could not complete this request. Please retry.', 500)

    @app.get('/')
    def index():
        return render_template('index.html', csrf_token=session['csrf_token'])

    @app.get('/api/config')
    def config():
        return jsonify(success=True, data={'csrf_token': session['csrf_token'],
            'max_audio_bytes': app.config['MAX_AUDIO_BYTES'], 'analysis_limit_seconds': MAX_DURATION})

    def update_job(job_id, **values):
        fields = ', '.join(f'{key}=?' for key in values)
        with database(db_path) as db:
            db.execute(f'UPDATE jobs SET {fields} WHERE id=?', [*values.values(), job_id])

    def analyze_job(job_id, owner, filename, path):
        try:
            update_job(job_id, status='running')
            result = app.config['DETECT_FUNCTION'](str(path), progress=lambda p: update_job(job_id, progress=p))
            timestamp = utcnow()
            result.update(request_id=job_id, timestamp=timestamp, filename=filename)
            with database(db_path) as db:
                db.execute('''INSERT INTO history
                    (id,timestamp,filename,prediction,confidence,risk_score,conf_level,duration,
                     proc_ms,indicators,owner_id,model_used,metadata,model_revision)
                    VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)''',
                    (job_id, timestamp, filename, result['prediction'], result['confidence'] or 0,
                     result['risk_score'] or 0, result['confidence_level'], result['metadata']['duration_seconds'],
                     result['processing_time_ms'], json.dumps(result['indicators']), owner,
                     result['model_used'], json.dumps(result['metadata']), result.get('model_revision')))
                db.execute("UPDATE jobs SET status='complete', progress=100, result=? WHERE id=?",
                           (json.dumps(result, allow_nan=False), job_id))
        except Exception as exc:
            logger.exception('Analysis job %s failed', job_id)
            status = 422 if isinstance(exc, AudioInputError) else 503 if isinstance(exc, ModelUnavailable) else 500
            message = str(exc) if isinstance(exc, (AudioInputError, ModelUnavailable)) else 'Analysis failed on the server. Please retry with a shorter clip. Reference: ' + job_id
            try:
                update_job(job_id, status='failed', error=message, error_code=status)
            except sqlite3.Error:
                logger.exception('Could not save job failure %s', job_id)
        finally:
            try:
                path.unlink(missing_ok=True)
            finally:
                slots.release()

    @app.post('/api/predict')
    def predict():
        # Admit before reading a potentially large request body.
        if not slots.acquire(blocking=False):
            return error('The analyzer is busy. Please retry in a moment.', 429)
        submitted = False
        path = None
        try:
            with admission_lock:
                with database(db_path) as db:
                    if db.execute("SELECT 1 FROM jobs WHERE owner_id=? AND status IN ('queued','running')", (session['owner_id'],)).fetchone():
                        return error('You already have an analysis in progress. Wait for it to finish.', 429)
                if request.mimetype == 'multipart/form-data':
                    upload = request.files.get('audio')
                    if upload is None:
                        raise BadRequest("Missing 'audio' file.")
                    filename = upload.filename
                    stream = upload.stream
                    ext = Path(filename or '').suffix.lower()
                elif request.is_json:
                    data = request.get_json()
                    if not isinstance(data, dict):
                        raise BadRequest('The JSON body must be an object.')
                    encoded = data.get('audio_base64', data.get('audio_b64'))
                    if not isinstance(encoded, str) or not encoded:
                        raise BadRequest("Missing or invalid 'audio_base64' field.")
                    if len(encoded) > 4 * ((app.config['MAX_AUDIO_BYTES'] + 2) // 3):
                        raise RequestEntityTooLarge()
                    try:
                        decoded = base64.b64decode(encoded, validate=True)
                    except (ValueError, binascii.Error) as exc:
                        raise BadRequest('Invalid base64 encoding.') from exc
                    filename = data.get('filename', 'upload.wav')
                    ext = data.get('ext', data.get('extension', Path(filename).suffix if isinstance(filename, str) else ''))
                    stream = io.BytesIO(decoded)
                else:
                    return error('Send multipart/form-data with an audio file, or JSON with audio_base64.', 415)
                if not isinstance(filename, str) or not filename.strip() or len(filename) > 255:
                    raise BadRequest('Provide a filename between 1 and 255 characters.')
                if not isinstance(ext, str) or ext.lower() not in SUPPORTED_EXTS:
                    return error('Unsupported audio format. Use WAV, MP3, M4A, MP4, OGG, Opus, FLAC, AAC or WebM.', 415)
                filename = filename.replace('\\', '/').split('/')[-1]
                job_id = str(uuid.uuid4())
                path = upload_dir / (job_id + ext.lower())
                size = 0
                with path.open('wb') as destination:
                    while chunk := stream.read(1024 * 1024):
                        size += len(chunk)
                        if size > app.config['MAX_AUDIO_BYTES']:
                            raise RequestEntityTooLarge()
                        destination.write(chunk)
                if size == 0:
                    raise BadRequest('The audio file is empty.')
                owner = session['owner_id']
                with database(db_path) as db:
                    cutoff = (datetime.now(timezone.utc) - timedelta(days=1)).isoformat()
                    db.execute("DELETE FROM jobs WHERE status IN ('complete','failed') AND created_at < ?", (cutoff,))
                    db.execute('INSERT INTO jobs(id,owner_id,filename,status,created_at) VALUES (?,?,?,?,?)',
                               (job_id, owner, filename, 'queued', utcnow()))
                try:
                    executor.submit(analyze_job, job_id, owner, filename, path)
                except Exception:
                    update_job(job_id, status='failed', error='The analyzer is shutting down. Please retry.', error_code=503)
                    raise
                submitted = True
                return jsonify(success=True, data={'job_id': job_id, 'status': 'queued'}), 202
        finally:
            if not submitted:
                if path:
                    path.unlink(missing_ok=True)
                slots.release()

    @app.get('/api/jobs/<job_id>')
    def job_status(job_id):
        with database(db_path) as db:
            row = db.execute('SELECT * FROM jobs WHERE id=? AND owner_id=?', (job_id, session['owner_id'])).fetchone()
        if row is None:
            return error('Analysis not found or expired. Please upload the audio again.', 404)
        return jsonify(success=True, data={'job_id': job_id, 'status': row['status'],
            'progress': row['progress'], 'result': json.loads(row['result']) if row['result'] else None,
            'error': row['error'], 'error_code': row['error_code']})

    @app.get('/api/history')
    def history():
        try:
            limit = int(request.args.get('limit', 50))
            offset = int(request.args.get('offset', 0))
            if limit < 1 or offset < 0:
                raise ValueError()
        except ValueError:
            raise BadRequest('limit must be a positive integer and offset must be a non-negative integer.')
        limit = min(limit, 200)
        with database(db_path) as db:
            rows = db.execute('SELECT * FROM history WHERE owner_id=? ORDER BY timestamp DESC, id DESC LIMIT ? OFFSET ?',
                              (session['owner_id'], limit + 1, offset)).fetchall()
        records = []
        for r in rows[:limit]:
            records.append({'id': r['id'], 'timestamp': r['timestamp'], 'filename': r['filename'],
                'prediction': r['prediction'], 'confidence': r['confidence'] if r['conf_level'] != 'N/A' else None,
                'risk_score': r['risk_score'] if r['conf_level'] != 'N/A' else None,
                'confidence_level': r['conf_level'], 'duration_seconds': r['duration'],
                'processing_time_ms': r['proc_ms'], 'indicators': json.loads(r['indicators'] or '[]'),
                'model_used': r['model_used'], 'metadata': json.loads(r['metadata'] or '{}'),
                'model_revision': r['model_revision']})
        return jsonify(success=True, data=records, has_more=len(rows) > limit, next_offset=offset + len(records))

    @app.delete('/api/history/clear')
    def clear_history():
        with database(db_path) as db:
            db.execute('DELETE FROM history WHERE owner_id=?', (session['owner_id'],))
            db.execute("DELETE FROM jobs WHERE owner_id=? AND status IN ('complete','failed')", (session['owner_id'],))
        return jsonify(success=True)

    @app.delete('/api/history/<record_id>')
    def delete_record(record_id):
        with database(db_path) as db:
            result = db.execute('DELETE FROM history WHERE id=? AND owner_id=?', (record_id, session['owner_id']))
            if result.rowcount == 0:
                return error('Record not found.', 404)
            db.execute('DELETE FROM jobs WHERE id=? AND owner_id=?', (record_id, session['owner_id']))
        return jsonify(success=True)

    @app.get('/api/stats')
    def stats():
        owner = session['owner_id']
        with database(db_path) as db:
            counts = {r['prediction']: r['n'] for r in db.execute('SELECT prediction, COUNT(*) n FROM history WHERE owner_id=? GROUP BY prediction', (owner,))}
            avg = db.execute('SELECT AVG(proc_ms) FROM history WHERE owner_id=? AND proc_ms>0', (owner,)).fetchone()[0]
            today = datetime.now(timezone.utc).date()
            days = [(today - timedelta(days=i)).isoformat() for i in range(13, -1, -1)]
            daily = {r['day']: r['n'] for r in db.execute('SELECT substr(timestamp,1,10) day, COUNT(*) n FROM history WHERE owner_id=? AND timestamp>=? GROUP BY day', (owner, days[0]))}
        total = sum(counts.values())
        ai, human, low, music = [counts.get(label, 0) for label in ['AI', 'Human', 'Low Confidence', 'Music / Beats Detected']]
        return jsonify(success=True, data={'total': total, 'ai': ai, 'human': human,
            'low_confidence': low, 'music': music, 'other': total - ai - human - low - music,
            'avg_processing_ms': round(avg) if avg else None,
            'timeline': [{'date': day, 'count': daily.get(day, 0)} for day in days]})

    @app.get('/api/health')
    def health():
        db_ok = True
        try:
            with database(db_path) as db:
                db.execute('SELECT id FROM history LIMIT 1')
        except sqlite3.Error:
            db_ok = False
        decoder_ok = shutil.which('ffmpeg') is not None
        state = model_status()
        ok = db_ok and decoder_ok and state != 'unavailable'
        return jsonify(success=ok, data={'status': 'ready' if ok else 'degraded',
            'service': 'AI Voice Detector', 'version': '2.1.0',
            'database': 'ok' if db_ok else 'error', 'decoder': 'ok' if decoder_ok else 'missing',
            'model': state}), 200 if ok else 503

    @app.get('/api/metrics')
    def metrics():
        with database(db_path) as db:
            count = db.execute('SELECT COUNT(*) FROM history WHERE owner_id=?', (session['owner_id'],)).fetchone()[0]
        return jsonify(success=True, data={'total_analyses': count, 'model': model_status()})

    return app


app = create_app()

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=int(os.environ.get('PORT', '5001')), threaded=True,
            debug=os.environ.get('DEBUG', 'false').lower() == 'true', use_reloader=False)
