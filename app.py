"""Speaker diarization HTTP service (pyannote.audio on GPU).

A thin, single-purpose service meant to run on a GPU host and be reached by a
client over the network. Audio in, speaker turns out:

    POST /diarize   (multipart: file=<wav>, optional num/min/max_speakers)
        -> {"segments": [{"start","end","speaker"}, ...], "model": "..."}
    GET  /health    -> {"status","model","gpu","loaded"}

Design notes:
- Bearer-token auth on /diarize (constant-time compare). The endpoint is meant
  to be public, so the token is mandatory; TLS is terminated upstream at a
  reverse proxy.
- The model is lazy-loaded on first request and released after an idle period,
  so it does not permanently hold GPU memory that other workloads may need.
- A single in-flight lock serializes inference: one GPU does one diarization at
  a time; concurrent callers get 429 rather than an OOM.
"""

import gc
import hmac
import os
import tempfile
import threading
import time

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile

API_TOKEN = os.environ["DIARIZE_API_TOKEN"]
HF_TOKEN = os.environ.get("HF_TOKEN")
MODEL = os.environ.get("DIARIZE_MODEL", "pyannote/speaker-diarization-3.1")
IDLE_TTL = int(os.environ.get("DIARIZE_IDLE_TTL", "900"))         # idle-unload backstop
MAX_UPLOAD_MB = int(os.environ.get("DIARIZE_MAX_UPLOAD_MB", "200"))
# Release the model + GPU memory as soon as each job finishes, so the GPU is
# free for other workloads between diarizations. The model reloads (~seconds)
# on the next request. Set to 0 to keep it warm and rely on the idle timer.
UNLOAD_AFTER_JOB = os.environ.get("DIARIZE_UNLOAD_AFTER_JOB", "1").lower() in ("1", "true", "yes")

app = FastAPI(title="hotmic-diarize")

_pipeline = None
_device = None
_last_used = 0.0
_load_lock = threading.Lock()    # guards (un)loading the pipeline
_infer_lock = threading.Lock()   # single-flight: one diarization at a time


def _auth(authorization: str = Header(default="")):
    scheme, _, token = authorization.partition(" ")
    if scheme.lower() != "bearer" or not hmac.compare_digest(token, API_TOKEN):
        raise HTTPException(status_code=401, detail="unauthorized")


def _get_pipeline():
    global _pipeline, _device, _last_used
    with _load_lock:
        if _pipeline is None:
            import torch
            from pyannote.audio import Pipeline

            pipeline = Pipeline.from_pretrained(MODEL, use_auth_token=HF_TOKEN)
            if pipeline is None:
                # from_pretrained returns None when the token can't access the
                # gated repo — surface it instead of crashing later.
                raise RuntimeError(
                    f"Could not load {MODEL}: check HF_TOKEN and that the "
                    "gated model terms are accepted."
                )
            _device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            pipeline.to(_device)
            _pipeline = pipeline
        _last_used = time.monotonic()
        return _pipeline


def _unload_pipeline():
    """Drop the model and return its GPU memory to the driver.

    Frees the ~1.5 GB of model weights; a small CUDA context (a few hundred
    MB) stays until the process exits, which is fine — it leaves the bulk of
    the GPU free for other workloads. Safe to call when nothing is loaded.
    """
    global _pipeline
    with _load_lock:
        if _pipeline is None:
            return
        _pipeline = None
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
    except Exception:
        pass


def _idle_unloader():
    while True:
        time.sleep(60)
        if _pipeline is not None and time.monotonic() - _last_used > IDLE_TTL:
            _unload_pipeline()


threading.Thread(target=_idle_unloader, daemon=True).start()


@app.get("/health")
def health():
    gpu = False
    try:
        import torch
        gpu = torch.cuda.is_available()
    except Exception:
        pass
    return {"status": "ok", "model": MODEL, "gpu": gpu, "loaded": _pipeline is not None}


@app.post("/diarize", dependencies=[Depends(_auth)])
def diarize(
    file: UploadFile = File(...),
    num_speakers: int | None = Form(default=None),
    min_speakers: int | None = Form(default=None),
    max_speakers: int | None = Form(default=None),
):
    data = file.file.read()
    if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(status_code=413, detail=f"file exceeds {MAX_UPLOAD_MB} MB")
    if not data:
        raise HTTPException(status_code=400, detail="empty upload")

    # One GPU, one job. Reject overlapping work rather than risk an OOM.
    if not _infer_lock.acquire(blocking=False):
        raise HTTPException(status_code=429, detail="busy")
    try:
        pipeline = _get_pipeline()
        kwargs = {}
        if num_speakers:
            kwargs["num_speakers"] = num_speakers
        if min_speakers:
            kwargs["min_speakers"] = min_speakers
        if max_speakers:
            kwargs["max_speakers"] = max_speakers

        with tempfile.NamedTemporaryFile(suffix=".wav") as tmp:
            tmp.write(data)
            tmp.flush()
            annotation = pipeline(tmp.name, **kwargs)

        global _last_used
        _last_used = time.monotonic()
        segments = [
            {"start": float(turn.start), "end": float(turn.end), "speaker": str(label)}
            for turn, _, label in annotation.itertracks(yield_label=True)
        ]
        return {"segments": segments, "model": MODEL}
    finally:
        # Drop local refs to the pipeline/result so _unload_pipeline can
        # actually free the GPU memory (segments is plain data, no GPU refs).
        pipeline = None
        annotation = None
        if UNLOAD_AFTER_JOB:
            _unload_pipeline()
        _infer_lock.release()
