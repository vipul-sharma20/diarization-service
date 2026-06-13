# Deploying the diarization service on Coolify

The service is a single container that runs on a GPU host and is reached over
the network. Expose it through a TLS-terminating reverse proxy on a domain of
your choice (e.g. `https://diarize.example.com`); do not expose the container
port to the public internet directly. The bearer token guards every request.

## Prerequisites (GPU host)

- Docker + the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)
  (`nvidia-ctk runtime configure --runtime=docker`) so containers can use the GPU.
- A Hugging Face token with gated access to `pyannote/speaker-diarization-3.1`
  and `pyannote/segmentation-3.0` (accept the terms on each model page, then
  create a Read token).

## 1. Configure

```bash
cp .env.example .env
```

Fill in `.env`:

```
DIARIZE_API_TOKEN=<openssl rand -hex 32>   # shared secret clients send as a bearer token
HF_TOKEN=<hf_… with gated pyannote access>
```

The same `DIARIZE_API_TOKEN` is what the client sends in `Authorization: Bearer`.

## 2. Build + run

```bash
docker compose up -d --build
docker compose logs -f          # first run downloads the pyannote models into ./hf-cache
```

Health and GPU checks:

```bash
curl -s localhost:8077/health
docker compose exec diarize python -c "import torch; print(torch.cuda.is_available())"
```

## 3. Put it behind a reverse proxy (TLS + public domain)

Point a DNS record for your hostname at your proxy and route it to the GPU
host's `:8077`, terminating TLS at the proxy. Any reverse proxy works (Traefik,
nginx, Caddy). Example Traefik dynamic config:

```yaml
http:
  routers:
    diarize:
      rule: "Host(`diarize.example.com`)"
      entryPoints: [https]
      service: diarize
      tls:
        certResolver: letsencrypt
  services:
    diarize:
      loadBalancer:
        servers:
          - url: "http://<gpu-host>:8077"
```

If a firewall is enabled on the GPU host, allow the proxy to reach `8077`.

## 4. Point a client at it

```bash
export DIARIZE_URL=https://diarize.example.com
export DIARIZE_TOKEN=<same as DIARIZE_API_TOKEN>
```

(For hotmic these are `HOTMIC_DIARIZE_URL` / `HOTMIC_DIARIZE_TOKEN`.)

## Verify end to end

```bash
curl -s -H "Authorization: Bearer $DIARIZE_TOKEN" \
  -F "file=@some_audio.wav" https://diarize.example.com/diarize | jq .
```

Expect `{"segments":[{"start":..,"end":..,"speaker":"SPEAKER_00"}, ...]}`.
A missing/wrong token returns 401; a second concurrent call returns 429.
