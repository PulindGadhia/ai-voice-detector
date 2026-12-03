import subprocess
from pathlib import Path
from types import SimpleNamespace
import wave

import numpy as np
import pytest
import detect as detector


def wav_file(path, seconds=2, amplitude=.2):
    t = np.arange(int(seconds * 16000)) / 16000
    audio = amplitude * np.sin(2 * np.pi * 220 * t)
    with wave.open(str(path), 'wb') as out:
        out.setnchannels(1); out.setsampwidth(2); out.setframerate(16000)
        out.writeframes((audio * 32767).astype('<i2').tobytes())
    return path


@pytest.mark.parametrize('extension,codec', [('webm', 'libopus'), ('ogg', 'libopus'),
    ('mp4', 'aac'), ('m4a', 'aac'), ('mp3', 'libmp3lame'), ('flac', 'flac'), ('aac', 'aac')])
def test_actual_browser_and_upload_formats(tmp_path, extension, codec):
    source = wav_file(tmp_path / 'source.wav')
    target = tmp_path / ('audio.' + extension)
    subprocess.run(['ffmpeg', '-hide_banner', '-loglevel', 'error', '-y', '-i', str(source),
                    '-c:a', codec, str(target)], check=True)
    audio, truncated = detector.load_audio(target)
    assert 1.9 < len(audio) / 16000 < 2.2
    assert not truncated


def test_quiet_audio_is_not_amplified(tmp_path, monkeypatch):
    monkeypatch.setattr(detector, '_run_hf_inference', lambda *args: pytest.fail('Silence must not invoke model'))
    result = detector.detect(wav_file(tmp_path / 'quiet.wav', amplitude=.0001))
    assert result['prediction'] == 'Insufficient Audio'
    assert result['confidence'] is None


def test_empty_short_and_corrupt_audio(tmp_path):
    bad = tmp_path / 'bad.wav'; bad.write_bytes(b'not audio')
    for path in [bad, wav_file(tmp_path / 'short.wav', seconds=.1)]:
        with pytest.raises(detector.AudioInputError):
            detector.load_audio(path)


def test_truncation_is_explicit(tmp_path, monkeypatch):
    monkeypatch.setattr(detector, '_run_hf_inference', lambda *args: (.8, 6))
    result = detector.detect(wav_file(tmp_path / 'long.wav', seconds=31))
    assert result['metadata']['truncated'] is True
    assert result['metadata']['duration_seconds'] == 30
    assert any('first 30 seconds' in s for s in result['indicators'])


def test_robotic_tone_uses_model_not_fixed_score(tmp_path, monkeypatch):
    monkeypatch.setattr(detector, '_run_hf_inference', lambda *args: (.2, 1))
    result = detector.detect(wav_file(tmp_path / 'tone.wav'))
    assert result['prediction'] == 'Human'
    assert result['confidence'] == .8
    assert result['model_used'] == detector.PRIMARY_MODEL


def test_chunking_label_mapping_and_weighting(monkeypatch):
    import torch
    lengths = []
    class Extractor:
        def __call__(self, audio, **kwargs):
            lengths.append(len(audio))
            return {'input_values': torch.tensor(audio).unsqueeze(0)}
    class Model:
        config = SimpleNamespace(id2label={'0': 'fake', '1': 'real'})
        def __call__(self, **kwargs):
            return SimpleNamespace(logits=torch.tensor([[2., 0.]]))
    monkeypatch.setattr(detector, '_load_hf_model', lambda: True)
    monkeypatch.setattr(detector, '_hf_extractor', Extractor())
    monkeypatch.setattr(detector, '_hf_model', Model())
    score, chunks = detector._run_hf_inference(np.full(11 * 16000, .1, dtype=np.float32))
    assert lengths == [5 * 16000, 5 * 16000, 16000]
    assert chunks == 3 and .88 < score < .89


def test_unavailable_model_has_no_heuristic_fallback(monkeypatch):
    monkeypatch.setattr(detector, '_load_hf_model', lambda: False)
    with pytest.raises(detector.ModelUnavailable):
        detector._run_hf_inference(np.ones(16000, dtype=np.float32))
