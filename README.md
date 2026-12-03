---
title: AI Voice Detector
emoji: 🎙️
colorFrom: indigo
colorTo: purple
sdk: docker
app_port: 8000
short_description: Speech classification with Wav2Vec2
pinned: true
---

# AI Voice Detector

Upload or record speech, analyze it using Wav2Vec2, and view your browser's analysis history. This is an experimental classifier: model scores are not proof that a recording is human or synthetic. Music, noise, voice effects and unfamiliar speech generators can produce incorrect results.

## Run locally

Use **Python 3.11** (the Docker runtime) and install **FFmpeg** first:

- macOS: `brew install ffmpeg`
- Debian/Ubuntu: `sudo apt-get install ffmpeg`

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements_local.txt
# Optional: download the pinned model before starting the server.
HF_HOME="$PWD/models" python preload_model.py
HF_HOME="$PWD/models" PORT=5001 python app.py
```

Open http://localhost:5001. The first analysis loads the model into memory. If it is not cached, local mode downloads it from Hugging Face. Allow approximately 1.26 GB for the weights, plus dependencies and runtime memory. Microphone recording requires HTTPS or localhost.

## Deploy on Railway

1. Push this complete project to the GitHub repository connected to your Railway service, then deploy the new commit. This downloaded folder does not itself update the live service.
2. Use the included **Dockerfile**, with a single replica. Leave the custom Start Command empty so Docker starts Gunicorn using `gunicorn.conf.py`. Remove an old `python app.py` override if present.
3. Start with **at least 4 GiB RAM** for this model and inspect real memory usage under your workload. This is an operating recommendation, not an enforced platform minimum. The weights alone are about 1.26 GB, before Python, PyTorch and inference allocations. A low-memory process can be killed without returning a JSON error.
4. Add a Railway volume mounted at **`/app/data`** to retain history and the browser-session signing key across deployments. The upload directory is temporary and should not be mounted as persistent storage.
5. Set `COOKIE_SECURE=true`. Optionally set a stable, random `SECRET_KEY` (generate with `python -c 'import secrets; print(secrets.token_hex(32))'`). Without this variable, the app creates a private signing key in `/app/data/.session-secret`.
6. Railway supplies `PORT`; the server reads it automatically. The configured healthcheck is **`/api/health`**. The Docker build downloads the pinned model and sets `HF_HUB_OFFLINE=1` for runtime.
7. Open the deployed page, upload 3–30 seconds of speech, and click **Analyze Audio**. The upload returns immediately with a job ID; the page polls progress until the result is ready. Reloading resumes polling an accepted job in the same tab.

The model and bounded queue are held in **one process**. Do not increase Gunicorn workers or Railway replicas with this architecture. A shared job system and external database are needed before horizontal scaling.

If analysis fails, the UI displays the server's error. Check Railway deployment logs for `Analysis job ... failed`, decoder errors or model-load errors. A worker exit/SIGKILL accompanied by a memory spike indicates that the service needs more memory. The app cannot repair a platform memory limit from inside the process.

Railway references: [healthchecks and PORT](https://docs.railway.com/deployments/healthchecks), [network timeouts](https://docs.railway.com/networking/public-networking/specs-and-limits).

### Docker locally

```bash
docker build -t ai-voice-detector .
docker run --rm -p 8000:8000 -v voice-data:/app/data ai-voice-detector
```

Open http://localhost:8000. Docker is CPU-only. `render.yaml` is an alternative Render configuration using paid 4 GB compute and a persistent disk; it does not use Render's incompatible free 512 MB plan.

## Behavior and limits

- WAV, MP3, M4A, MP4, OGG, Opus, FLAC, AAC and WebM are decoded by FFmpeg.
- Uploads accept **100 MiB of audio**, transmitted as multipart binary rather than expanded base64 JSON.
- At least **one second** is required; 3–30 seconds of clear speech is preferable.
- **Only the first 30 seconds are analyzed.** Results explicitly flag longer uploads. Microphone recording stops at 30 seconds.
- Neural inference runs in sequential chunks of at most five seconds to limit attention memory.
- One job runs at a time, with at most one waiting job. A browser may have only one pending job. Busy submissions return HTTP 429 instead of starting parallel models.
- Silence is checked before normalization. Constant pitch does not force an AI classification.
- If the neural model fails, the job reports an error. No heuristic is presented as a substitute probability.
- Audio is deleted after each completed or failed job. After a process crash, leftover app-owned temporary files are cleaned on startup, and interrupted jobs report that the upload must be retried.
- Completed/failed job records expire on later submissions after 24 hours. History remains until deleted.

## Privacy and storage

Audio is sent to **the server hosting this app**. It stays on your device only when you run that server locally. Inference does not send audio to Hugging Face or any third-party inference API. The Docker image contains the model; local setup may download model artifacts.

History, job results and statistics are scoped to a signed browser-session cookie. Visitors cannot list or delete other browser sessions' history. CSRF tokens protect mutations. Clearing browser cookies loses access to that browser's history; this is anonymous session isolation, not an account/login system. Server administrators can still access the SQLite database.

Existing pre-upgrade shared history is preserved in SQLite with no owner and is deliberately not exposed to new visitors. Back up `data/history.db` before upgrading. No automatic reassignment of legacy history occurs.

Chart.js and Lucide are pinned and served locally, with license notices in `static/vendor/`. No external scripts or web fonts are required at runtime.

## API

All responses use `{ "success": true, "data": ... }` or `{ "success": false, "error": "..." }`.

First request `/api/config` and keep its session cookie. Send its `data.csrf_token` as `X-CSRF-Token` on POST and DELETE requests. The browser UI handles this automatically using the page's token.

| Method | Endpoint | Behavior |
| --- | --- | --- |
| POST | `/api/predict` | Multipart `audio` file; returns HTTP 202 with `job_id` |
| GET | `/api/jobs/<job_id>` | `queued`, `running`, `complete` with `result`, or `failed` with `error` |
| GET | `/api/history?limit=200&offset=0` | Session history with `has_more` and `next_offset` |
| DELETE | `/api/history/<id>` | Deletes one owned record and its cached job result |
| DELETE | `/api/history/clear` | Clears this browser's history and terminal job results |
| GET | `/api/stats` | Complete session counts and a 14-calendar-day UTC timeline |
| GET | `/api/health` | Database, FFmpeg and model state; HTTP 503 for known failures |
| GET | `/api/metrics` | Session analysis count and model state |

The model is lazy-loaded: health reports `model: not_loaded` before the first analysis, `loading` during loading, and `ready` or `unavailable` afterward. A successful startup healthcheck alone is not an inference accuracy test.

Legacy JSON uploads are also accepted with `audio_base64`, `filename`, and `ext` (`audio_b64` / `extension` aliases are supported). They use the same asynchronous 202/job polling flow and CSRF protection.

## Model and limitations

Model: [garystafford/wav2vec2-deepfake-voice-detector](https://huggingface.co/garystafford/wav2vec2-deepfake-voice-detector), pinned to revision `c5bffec702b5fc18b7b7523f1891036de198643a`.

The upstream model uses Wav2Vec2-XLSR with approximately 300 million parameters. Its model card describes a small fine-tuning dataset and limited generalization evidence. This project does not claim the model was trained on OpenAI TTS or Google TTS.

A duration-weighted mean of the non-silent chunk scores determines the result: AI at 0.65 or higher, Human at 0.35 or lower, otherwise Low Confidence. These thresholds and chunk aggregation have not been calibrated on a representative production dataset. A mixed human/synthetic recording can be obscured by averaging. Use results as a screening signal, not definitive attribution.

## Tests

```bash
python -m pip install -r requirements_dev.txt
python -m pytest -q
node --check static/js/api.js
node --check static/js/app.js
```

Tests cover the asynchronous API, session isolation, CSRF, input limits, history pagination, complete statistics, restart recovery, schema migration, decoder formats, silence, chunking and model-unavailable behavior. Neural unit tests use a controlled model double and do not download weights. Real-model smoke testing requires the cached model.

For optional full browser smoke testing, see `tests/browser-smoke.cjs`. It runs against a local instance with real inference and a generated synthetic speech WAV fixture, using Playwright and Chrome.

## Project structure

- `app.py`: Flask application factory, job queue, SQLite, upload validation and APIs
- `detect.py`: bounded decoding and neural inference
- `preload_model.py`: pinned artifact download
- `gunicorn.conf.py`, `Dockerfile`, `railway.toml`, `render.yaml`: deployment
- `templates/`, `static/`: dashboard, recording, charts and styles
- `tests/`: regression tests

MIT License — see `LICENSE`. Vendored dependencies retain their own licenses. Built by Pulind Gadhia.
