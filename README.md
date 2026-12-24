# Feathersight

One recorded pipeline run, replayed stage by stage. Upload a single image; the server runs the whole
computer-vision pipeline once, writes every stage as a cached PNG, and the page lets you scrub through them.
The same server runs several images into one Excel sheet (`/batch`) and ranks images against one anchor
image (`/anchor`).

## Run it

```bash
pip install -r requirements.txt
python server.py           # http://0.0.0.0:7860
```

Environment variables: `PORT` (default 7860), `MODELS_DIR` (default `./models`), `RUNS_DIR` (default
`./runs`), `BATCHES_DIR` (default `./batches`).

## Layout

```
server.py                 FastAPI app: every route below, and the batch and anchor pages it serves itself
static/index.html         the page
static/style.css          the design
static/app.js             upload, render, stage list, timeline scrub, play
models/                   the eight checkpoints plus the two optional species files (see Models)
fewshot_utils.py          supplied by the project, not included here
seg_utils.py              supplied by the project, not included here
pipeline_test.py          standalone end-to-end test, imports server.py
anchor_test.py            standalone anchor test, imports server.py
runs/                     written at runtime: one folder per run with the stage PNGs, result.json and the .txt
batches/                  written at runtime: one folder per batch with predictions.xlsx and batch.json
pipeline_out/             written at runtime by pipeline_test.py: one .txt per image, plus -detect and -mask PNGs
```

## Endpoints

- `POST /run` - multipart field `file`. Returns the stage list (name, detail, ms, image URL, caption,
  metrics), parent class and confidence, detection count and best confidence, mask pixel share kept,
  both branch results (species, cosine, threshold, runner-up and its score), the verdict and delta,
  the total ms, and the URL of every stage image. The run is also written to `runs/run-<id>/result.json`,
  with the answer file `<image>.txt` beside it.
- `POST /run-batch` - multipart field `files`, any number of images. Each image goes through the same
  pipeline in its own run folder under `runs/`, and the batch folder gets one workbook: `predictions.xlsx`,
  one row per image (image, class, subclass, subclass from the segmented image, branch A confidence,
  whether the branches agree, status) plus an Info sheet with the batch id, the class counts, the branch A
  scorer and both thresholds. Returns the batch id, how many images ran and how many failed, the download
  URL of the workbook, and each image's own result. A broken image gets a row that says why and the rest
  keep going; missing checkpoints stop the batch with 503. The workbook needs `openpyxl`: without it this
  endpoint answers 500 with that message and the rest of the server still runs.
- `GET /batch` - the batch page: pick several images, run them, read the table, download the workbook.
  The page is built into `server.py`, so it does not depend on `static/`.
- `GET /batches/<id>/<file>` - a batch artifact; `predictions.xlsx` downloads as `feathersight_<id>.xlsx`.
- `POST /anchor-run` - multipart field `anchor` (one image) and `files` (the images to compare), plus the
  form fields `mode` (`crop` or `seg`, default `crop`) and `threshold` (0 to 1, default 0.60). Every image
  is embedded, ranked by cosine against the anchor, and marked MATCH or NO MATCH at the threshold. Returns
  the mode, the embedder file it used, the threshold, the anchor's size and time, the counts, the best
  match, the verdict, and one row per image (rank, cosine, pass, size, ms; a broken image carries its
  error and no rank). At most 60 comparison images are run and the rest are counted in `skipped`. Nothing
  is written to `runs/`.
- `GET /anchor` - the anchor page: the same test in the browser, with the crop/seg switch and the
  threshold box.
- `GET /runs/<id>/<file>` - a cached artifact: a stage PNG, `result.json`, or the `.txt`.
- `GET /api/runs` - the gallery feed: the newest recorded runs with their cached stages (`limit`, default
  40, at most 200).
- `GET /` - the page. `GET /?run=0001` replays a recorded run from its JSON.
- `GET /healthz` - readiness and any missing files, the models directory, and which branch A scorer loaded.
- `GET /static/<file>` - `static/` served as-is.

## The answer file

Every run writes a two-line answer file next to `result.json`, so `runs/run-0001/bird.txt` for an upload
called `bird.jpg` (the image's stem, with any character Windows does not allow replaced). Line 1 is the
class the parent classifier picked, `bird`, `cat` or `dog`. Line 2 is the subclass: the species for a bird,
the breed for a cat or dog, or `unknown` when the model did not name one. A batch writes one of these per
image, in that image's own run folder.

## Test scripts

Both scripts import `server.py`, so they need it in the same folder, with `models/` beside it. They call
the app's own functions, so their numbers are the page's numbers.

- `pipeline_test.py` - runs the whole pipeline on one image or a folder and prints one row per image:
  class, subclass, score, branch B, agree, ms. Each image's `.txt` is copied into `--out` (default
  `pipeline_out` beside the script) with `<image>-detect.png` and `<image>-mask.png`; cats and dogs get the
  mask only. A broken image prints an ERROR row and the run continues. Exit code 0 when every image ran,
  1 when any failed.

  ```bash
  python pipeline_test.py test_images\bird.jpg
  python pipeline_test.py --dir test_images
  python pipeline_test.py --dir test_images --out pipeline_out
  ```

- `anchor_test.py` - the anchor test from the terminal: rank every image in `--images` by cosine to
  `--anchor`, print MATCH or NO MATCH at `--threshold`, then the summary and the verdict. `--mode crop`
  embeds the image as given; `--mode seg` runs the parent class and the U-Net mask first and embeds the
  masked image. `--threshold` defaults to the page's 0.60, so a script run and a page run agree. The anchor
  itself is skipped if it sits in the folder being scanned.

  ```bash
  python anchor_test.py --anchor test_images\anchor.jpg --images test_images --mode crop
  python anchor_test.py --anchor test_images\anchor.jpg --images test_images --mode seg --threshold 0.65
  ```

## Models

The eight files `server.py` loads from `models/`:

```
best_parent_efficientnet_b0.pth    Part A parent classifier (bird / cat / dog)
best_multiclass_unet.pth           Part B segmentation model
best_bird_yolo.pt                  Part C YOLO detector
best_fewshot_crop_pred.pth         Part D1 few-shot embedder
prototypes_crop_pred.pt            Part D1 prototypes
best_fewshot_seg.pth               Part D2 few-shot embedder
prototypes_seg.pt                  Part D2 prototypes
best_catdog_seg.pth                Part E cat/dog classifier
```

Two more are optional and change branch A on birds: `species_finetuned.pt` (the fine-tuned backbone and
its linear classifier) is used when it loads, otherwise `species_head_crop.pt` (a linear head on frozen
features), otherwise the D1 prototypes. `/healthz` says which one is live.

Thresholds come from `models/threshold_crop_pred.json` (branch A) and `models/threshold_seg.json` (branch B)
when present (a bare number or `{"threshold": 0.55}`; `thr`, `value` and `best_threshold` work too);
otherwise 0.55 is used and the JSON says `"default"`. The anchor test reads no file: its threshold is the
`threshold` field of the request, 0.60 unless you send another.

Missing files never crash the page: the checkpoints load on the first run rather than at startup, `/healthz`
lists what is missing, and `/run`, `/run-batch` and `/anchor-run` answer 503 with the exact list.
