"""Bounded CPU inference for speech uploads. Scores are not proof of origin."""
import logging
import os
import shutil
import subprocess
import threading
import time

import numpy as np

logger = logging.getLogger('detector')
SAMPLE_RATE = 16_000
MAX_DURATION = 30
CHUNK_SECONDS = 5
PRIMARY_MODEL = 'garystafford/wav2vec2-deepfake-voice-detector'
MODEL_REVISION = 'c5bffec702b5fc18b7b7523f1891036de198643a'
HF_CACHE_DIR = os.environ.get('HF_HOME')
_hf_model = None
_hf_extractor = None
_model_lock = threading.Lock()
_model_state = 'not_loaded'
_last_failure = 0.0


class AudioInputError(ValueError):
    """An upload cannot be decoded or contains too little audio."""


class ModelUnavailable(RuntimeError):
    """Inference is unavailable; never substitute a made-up confidence score."""


def model_status():
    return _model_state


def load_audio(path):
    """Decode at most 30s + one sample. Preserve amplitude for silence detection.

    Explicit FFmpeg decoding handles browser WebM/Opus and Safari MP4. Restricted
    demuxers/protocols prevent uploaded playlists from fetching remote resources.
    """
    if not shutil.which('ffmpeg'):
        raise ModelUnavailable('Audio decoder unavailable. Install FFmpeg on the server.')
    try:
        result = subprocess.run(
            ['ffmpeg', '-nostdin', '-hide_banner', '-loglevel', 'error',
             '-threads', '1', '-protocol_whitelist', 'file,pipe',
             '-format_whitelist', 'wav,mp3,mov,ogg,flac,aac,matroska,webm',
             '-i', str(path), '-map', '0:a:0', '-vn', '-sn', '-dn',
             '-t', str(MAX_DURATION + 1 / SAMPLE_RATE),
             '-ac', '1', '-ar', str(SAMPLE_RATE), '-f', 'f32le', 'pipe:1'],
            capture_output=True, timeout=45, check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise AudioInputError('Audio decoding timed out. Try a shorter WAV or MP3 file.') from exc
    if result.returncode or not result.stdout:
        logger.warning('Audio decode failed: %s', result.stderr.decode(errors='replace')[:500])
        raise AudioInputError('Cannot read this audio. Upload a valid WAV, MP3, M4A, OGG, FLAC, AAC, WebM or MP4 file.')
    audio = np.frombuffer(result.stdout, dtype='<f4').copy()
    if not np.isfinite(audio).all():
        raise AudioInputError('Audio contains invalid samples. Export it again as WAV.')
    if len(audio) < SAMPLE_RATE:
        raise AudioInputError('Please provide at least one second of audio, preferably 3–30 seconds of speech.')
    truncated = len(audio) > MAX_DURATION * SAMPLE_RATE
    return audio[:MAX_DURATION * SAMPLE_RATE], truncated


def _load_hf_model():
    global _hf_model, _hf_extractor, _model_state, _last_failure
    with _model_lock:
        if _hf_model is not None:
            return True
        if _model_state == 'unavailable' and time.monotonic() - _last_failure < 60:
            return False
        _model_state = 'loading'
        try:
            import torch
            from transformers import AutoFeatureExtractor, AutoModelForAudioClassification
            torch.set_num_threads(max(1, int(os.environ.get('TORCH_NUM_THREADS', '2'))))
            options = {'revision': MODEL_REVISION, 'cache_dir': HF_CACHE_DIR,
                       'local_files_only': os.environ.get('HF_HUB_OFFLINE') == '1'}
            extractor = AutoFeatureExtractor.from_pretrained(PRIMARY_MODEL, **options)
            model = AutoModelForAudioClassification.from_pretrained(
                PRIMARY_MODEL, use_safetensors=True, **options)
            model.eval()
            _hf_extractor, _hf_model = extractor, model
            _model_state = 'ready'
            logger.info('Detection model loaded: %s@%s', PRIMARY_MODEL, MODEL_REVISION)
            return True
        except Exception:
            logger.exception('Detection model could not load')
            _model_state = 'unavailable'
            _last_failure = time.monotonic()
            return False


def _run_hf_inference(audio, progress=None):
    """Infer one short chunk at a time, keeping attention memory bounded."""
    if not _load_hf_model():
        raise ModelUnavailable('The detection model could not load. Please retry in a minute. The server logs contain the cause.')
    import torch
    labels = {int(k): str(v).lower() for k, v in _hf_model.config.id2label.items()}
    fake_ids = [k for k, label in labels.items() if label in {'fake', 'ai', 'synthetic', 'spoof'}]
    if len(fake_ids) != 1:
        raise ModelUnavailable('The model has an unsupported label configuration.')
    chunk_size = CHUNK_SECONDS * SAMPLE_RATE
    chunks = [audio[start:start + chunk_size] for start in range(0, len(audio), chunk_size)]
    scores, weights = [], []
    try:
        for index, chunk in enumerate(chunks):
            if np.sqrt(np.mean(chunk ** 2)) < 0.005:
                continue
            weight = len(chunk)
            if len(chunk) < SAMPLE_RATE:
                chunk = np.pad(chunk, (0, SAMPLE_RATE - len(chunk)))
            inputs = _hf_extractor(chunk, sampling_rate=SAMPLE_RATE, return_tensors='pt', padding=True)
            with torch.inference_mode():
                logits = _hf_model(**inputs).logits
                probability = torch.softmax(logits, dim=-1)[0, fake_ids[0]].item()
            if not np.isfinite(probability):
                raise ModelUnavailable('The model returned an invalid score. Try a different recording.')
            scores.append(probability)
            weights.append(weight)
            if progress:
                progress(round(15 + 80 * (index + 1) / len(chunks)))
        if not scores:
            raise AudioInputError('No audible speech segment was found. Try a louder recording.')
        return float(np.average(scores, weights=weights)), len(scores)
    except (AudioInputError, ModelUnavailable):
        raise
    except Exception as exc:
        logger.exception('Neural inference failed')
        raise ModelUnavailable('Audio analysis failed on the server. Retry with a shorter clip; check server memory and logs if it persists.') from exc


def detect(file_path, progress=None):
    started = time.monotonic()
    audio, truncated = load_audio(file_path)
    metadata = {'duration_seconds': round(len(audio) / SAMPLE_RATE, 2),
                'sample_rate': SAMPLE_RATE, 'channels': 1, 'truncated': truncated,
                'analysis_limit_seconds': MAX_DURATION}
    indicators = []
    if truncated:
        indicators.append('Only the first 30 seconds were analyzed. Trim a different section to analyze the rest.')
    rms = float(np.sqrt(np.mean(audio ** 2)))
    if rms < 0.005:
        return {'prediction': 'Insufficient Audio', 'confidence': None, 'risk_score': None,
                'confidence_level': 'N/A', 'model_used': 'N/A', 'metadata': metadata,
                'indicators': indicators + ['The recording is silent or too quiet. Please provide audible speech.'],
                'processing_time_ms': round((time.monotonic() - started) * 1000, 1)}
    if progress:
        progress(10)
    # The feature extractor handles normalization. Never force AI from pitch rules.
    ai_prob, chunks = _run_hf_inference(audio, progress)
    label = 'AI' if ai_prob >= 0.65 else 'Human' if ai_prob <= 0.35 else 'Low Confidence'
    confidence = max(ai_prob, 1 - ai_prob)
    metadata['chunks_analyzed'] = chunks
    indicators.extend([
        f'Neural model analyzed {chunks} audio segment(s).',
        'The percentage is a model score, not a verified probability or proof of origin.',
        'Use speech-only recordings. Music, noise and voice effects can make the result unreliable.',
    ])
    return {'prediction': label, 'confidence': round(confidence, 4), 'risk_score': round(ai_prob, 4),
            'confidence_level': 'High' if confidence >= .85 else 'Medium' if confidence >= .70 else 'Low',
            'model_used': PRIMARY_MODEL, 'model_revision': MODEL_REVISION,
            'indicators': indicators, 'metadata': metadata,
            'processing_time_ms': round((time.monotonic() - started) * 1000, 1)}
