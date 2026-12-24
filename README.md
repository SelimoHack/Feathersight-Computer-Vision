# Feathersight

One recorded pipeline run, replayed stage by stage. Upload a single image; the server runs the whole
computer-vision pipeline once, writes every stage as a cached PNG, and the page lets you scrub through them.

## Run it

```bash
pip install -r requirements.txt
python server.py           # http://0.0.0.0:7860
```

Environment variables: `PORT` (default 7860), `MODELS_DIR` (default `./models`), `RUNS_DIR` (default `./runs`).

## Layout

```
server.py                 FastAPI app: POST /run, GET /, GET /runs/<id>/<file>, GET /healthz
static/index.html         the page
static/style.css          the design
static/app.js             upload, render, stage list, timeline scrub, play
models/                   the eight checkpoints (see models/README.txt)
fewshot_utils.py          supplied by the project, not included here
seg_utils.py              supplied by the project, not included here
runs/                     written at runtime: one folder per run with the stage PNGs and result.json
```

## Endpoints

- `POST /run` - multipart field `file`. Returns the stage list (name, detail, ms, image URL, caption,
  metrics), parent class and confidence, detection count and best confidence, mask pixel share kept,
  both branch results (species, cosine, threshold, runner-up and its score), the verdict and delta,
  the total ms, and the URL of every stage image. The run is also written to `runs/run-<id>/result.json`.
- `GET /` - the page. `GET /?run=0001` replays a recorded run from its JSON.
- `GET /runs/<id>/<file>` - a cached artifact.
- `GET /healthz` - readiness and any missing files.

Thresholds come from `models/threshold_crop_pred.json` and `models/threshold_seg.json` when present
(a bare number or `{"threshold": 0.55}`); otherwise 0.55 is used and the JSON says `"default"`.

Missing files never crash the page: `/healthz` lists them, and `/run` answers 503 with the exact list.
