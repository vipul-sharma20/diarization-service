# diarization-service

A small GPU speaker-diarization HTTP service: audio in, speaker turns out.

Runs [pyannote.audio](https://github.com/pyannote/pyannote-audio) 3.1 in a
CUDA container, meant to live on a GPU host and be reached over the network.
Built as the diarization backend for [hotmic][hotmic], but the API is generic —
anything that can POST a WAV can use it.

## API

```
GET  /health   -> {"status","model","gpu","loaded"}
POST /diarize  (multipart: file=<wav>, optional num_speakers/min_speakers/max_speakers)
               -> {"segments":[{"start","end","speaker"}, ...], "model": "..."}
```

`POST /diarize` requires `Authorization: Bearer <DIARIZE_API_TOKEN>`.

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
