# AAGYA Vocal Intelligence — Backend v0.1

A self-hosted speech-to-text backend designed to connect to AAGYA Reel Studio.

## What it provides

- `GET /api/health` — quick service check.
- `POST /api/transcribe` — accepts multipart form fields `audio` and `language`.
- Languages: automatic detection, Nepali (`ne`), Hindi (`hi`) and English (`en`).
- Returns `language`, `duration`, flat `words`, and `segments` with word timestamps.

## Important architecture note

This starter uses the open-source Whisper model through `faster-whisper`, running on the AAGYA server. It does **not** call an external transcription API or use a third-party AI agent. Model weights are downloaded by the server the first time the model is loaded. This is a practical starting engine, not a newly trained AAGYA foundation model.

## Deploy

1. Put these files in a GitHub repository named `aagya-vocal-intelligence`.
2. Connect the repository to a Python hosting service that supports a persistent web process and enough RAM/disk for the selected model.
3. Set the start command to:
   `uvicorn app:app --host 0.0.0.0 --port $PORT`
4. Set environment variables:
   - `WHISPER_MODEL=small`
   - `WHISPER_DEVICE=cpu`
   - `WHISPER_COMPUTE_TYPE=int8`
   - `CORS_ORIGINS=*` for initial testing only.
5. After deployment, open `https://YOUR-SERVICE-DOMAIN/api/health`.

For better recognition, try `WHISPER_MODEL=medium` if the host has enough memory and compute. Larger models cost more and can be much slower on CPU.

## Connect Reel Studio

In the AAGYA Vocal Intelligence server field, enter the base URL only, for example:

`https://YOUR-SERVICE-DOMAIN`

Do not add `/api/health` or `/api/transcribe`; Reel Studio adds those paths itself.

## Security and production notes

- `CORS_ORIGINS=*` is convenient for first tests, but should be replaced with the exact Reel Studio origin for production.
- This starter does not include user authentication or rate limiting. Do not expose it publicly for unrestricted use with private or sensitive audio until those controls are added.
- Hosting providers may impose request-size, runtime, memory, or sleep limits. Choose a host that can handle audio uploads and the selected model.
- Never put secret keys in the HTML frontend.
