"""Download pinned model artifacts without loading 1.26 GB of weights into RAM."""
from huggingface_hub import snapshot_download
from detect import HF_CACHE_DIR, MODEL_REVISION, PRIMARY_MODEL

if __name__ == '__main__':
    snapshot_download(
        PRIMARY_MODEL, revision=MODEL_REVISION, cache_dir=HF_CACHE_DIR,
        allow_patterns=['config.json', 'preprocessor_config.json', 'model.safetensors'],
    )
    print(f'Model cached: {PRIMARY_MODEL}@{MODEL_REVISION}')
