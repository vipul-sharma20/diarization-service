# diarization-service

A small GPU speaker-diarization HTTP service: audio in, speaker turns out.

Runs [pyannote.audio](https://github.com/pyannote/pyannote-audio) 3.1 in a
CUDA container, meant to live on a GPU host and be reached over the network.
Built as the diarization backend for [hotmic][hotmic], but the API is generic —
anything that can POST a WAV can use it.

## API

### `GET /health`

Liveness + readiness. No auth.

```jsonc
{ "status": "ok", "model": "pyannote/speaker-diarization-3.1", "gpu": true, "loaded": false }
```

`loaded` is `true` while the model is resident in GPU memory (it unloads
between jobs — see [Design](#design)).

### `POST /diarize`

Diarize an audio file and return speaker turns.

**Auth:** `Authorization: Bearer <DIARIZE_API_TOKEN>` (required).

**Request:** `multipart/form-data`

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `file` | file | yes | Audio to diarize (WAV recommended) |
| `num_speakers` | int | no | Exact speaker count, if known |
| `min_speakers` | int | no | Lower bound on speaker count |
| `max_speakers` | int | no | Upper bound on speaker count |

```bash
curl -s https://diarize.example.com/diarize \
  -H "Authorization: Bearer $DIARIZE_API_TOKEN" \
  -F "file=@meeting.wav"
```

**Response:** `200 OK` — segments are time-ordered, in seconds.

```jsonc
{
  "segments": [
    { "start": 0.03, "end": 4.23, "speaker": "SPEAKER_00" },
    { "start": 4.27, "end": 8.27, "speaker": "SPEAKER_01" }
  ],
  "model": "pyannote/speaker-diarization-3.1"
}
```

**Status codes**

| Code | Meaning |
|------|---------|
| `200` | Diarization succeeded |
| `400` | Empty upload |
| `401` | Missing or invalid bearer token |
| `413` | Upload exceeds `DIARIZE_MAX_UPLOAD_MB` |
| `429` | Another diarization is already in flight (single-flight) |

## Design

- **Bearer-token auth** (constant-time compare); the endpoint is meant to sit
  behind a public domain, so the token is mandatory and TLS is terminated at an
  upstream proxy.
- **Single-flight inference lock** — one job at a time; concurrent callers get
  `429` (a small GPU does one diarization at a time).
- **GPU released after each job** (`DIARIZE_UNLOAD_AFTER_JOB=1`) so the GPU is
  free for other workloads between diarizations; the model reloads in a few
  seconds on the next request. An idle-TTL unload is the backstop.
- **Upload size cap** (`DIARIZE_MAX_UPLOAD_MB`).

## Config (env)

| Var | Default | Purpose |
|-----|---------|---------|
| `DIARIZE_API_TOKEN` | *(required)* | Bearer token clients must send |
| `HF_TOKEN` | *(required)* | HF token with gated access to `pyannote/speaker-diarization-3.1` + `pyannote/segmentation-3.0` |
| `DIARIZE_MODEL` | `pyannote/speaker-diarization-3.1` | Pipeline to load |
| `DIARIZE_UNLOAD_AFTER_JOB` | `1` | Free GPU memory after each job |
| `DIARIZE_IDLE_TTL` | `900` | Idle-unload backstop (seconds) |
| `DIARIZE_MAX_UPLOAD_MB` | `200` | Reject larger uploads |

## Run

```bash
cp .env.example .env   # fill in DIARIZE_API_TOKEN + HF_TOKEN
docker compose up -d --build
curl -s localhost:8077/health
```

Coolify based deployment (DNS, Traefik reverse proxy, token generation) is in
[`DEPLOY.md`](DEPLOY.md).


[hotmic]: https://github.com/vipul-sharma20/hotmic
