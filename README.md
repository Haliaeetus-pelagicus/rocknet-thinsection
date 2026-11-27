# RockNet thin-section identification

Knowledge-constrained multi-task learning for lithology and mineral identification in petrographic thin sections.

Public repository: https://github.com/Haliaeetus-pelagicus/rocknet-thinsection

This archive is the training and evaluation record of eight warm-started stages. It is not one compressed file. Every training command below is copied from the `run_config.json` written when that stage was run. Every best epoch is copied from that stage's `train_metrics.json`.

## License and requirements

The code and the released weights are under the MIT license in `LICENSE`.

- Python 3.10 or newer.
- A CUDA GPU is what produced the recorded runs. CPU inference of one 384 x 384 tile with eight views still runs; a full hold-out pass on CPU is slow.
- Disk space about 1.4 GB: labeled tiles and masks about 980 MB, hold-out tiles about 315 MB, and two split checkpoints about 230 MB.
- RAM about 8 GB for training at batch size 16 and 384 pixels. Inference needs about 2 GB.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

`requirements.txt` lists minimum versions, not a pinned build. Install a CUDA build of PyTorch if you retrain.

## What is in the repository

| Path | Role |
| --- | --- |
| `src/` | Training and label code used for the eight stages. |
| `configs/round_01.json` … `round_08.json` | Recorded command, best epoch, and internal-validation metrics. |
| `outputs/dataset_index.csv` | 17538 labeled tiles: path, lithology, minerals, and the internal train/val/test split. |
| `outputs/label_maps.json` | 3 groups, 108 lithology names, 70 minerals. |
| `outputs/masks/` | Weak pixel masks used by the segmentation head. They are not expert annotations. |
| `变质岩（占比74.07%）/`, `沉积岩（占比72.77%）/`, `火成岩（占比74.77%）/` | The 17538 labeled tiles named in the index. |
| `weights/baseline.pt.part*` | Checkpoint that stage 1 resumes. Internal validation selected epoch 12 of the initial 12-epoch run. |
| `weights/round03.pt.part*` | Stage-3 checkpoint. Internal validation selected epoch 3. The file stores image size 256. |
| `weights/model.pt.part*` | Stage-8 checkpoint. Internal validation selected epoch 2 of 12. |
| `data/holdout/` | 6168 tiles held out by original photograph. These files are not in the training index. |
| `rocknet/` | Inference and scoring for the published stage-8 protocol. |
| `examples/sample_tile.jpg` | One thumbnail for a smoke test. |

Geological names in the tables and file names are Chinese, because that is the teaching-collection vocabulary. They are data, not comments.

## User guide

### Identify one tile or one microscope field

From the repository root:

```bash
python -m rocknet examples/sample_tile.jpg --topk 3
python -m rocknet data/holdout/sedimentary --output sedimentary.json
```

A directory argument reads every image in that directory. The published defaults are image size 384, eight test-time views, mineral threshold 0.45, and confusing-pair reranking when the top-two gap is below 0.32.

Tiles from one field share a file-name prefix and end in `_row_column`, with row and column in `{1, 2, 3}`. If at least five of those tiles vote for the same lithology name, that name is written to `voted_lithology`. Fewer than five votes leaves each tile unchanged.

### Inputs

RGB photomicrographs, JPG, PNG, or TIFF. Training resized each 3 x 3 tile to 384 x 384 from stage 6 onward. Stages 1–5 used 256 x 256.

### Options

| Option | Default | Meaning |
| --- | --- | --- |
| `--topk` | 5 | Lithology names to return, highest probability first. |
| `--threshold` | 0.45 | Minerals below this probability are omitted. |
| `--tta-views` | 8 | Test-time views. Use 8 to match the published evaluation. |
| `--pair-gap` | 0.32 | Maximum top-two gap for confusing-pair reranking. |
| `--device` | auto | `cuda` or `cpu`. |
| `--output` | none | Also write the JSON report to this path. |

### Output

JSON on standard output:

- `checkpoint_epoch`: 2 for `weights/model.pt.part*`.
- `tiles`: one object per file, with `group`, `lithology`, `minerals`, and `area_fraction`.
- `photo_vote`: one object per field. `applied` is true only when the five-vote rule fires.

`area_fraction` is the spatial mean of the segmentation head. Class 0 is reported as `other/matrix`. It is not an expert map.

### Score the hold-out report

```bash
python -m rocknet.score data/holdout/manifest.csv holdout.json
```

The `lithology` column is the teaching-slide name taken from the file name. Before comparison, the scorer makes only two orthographic changes: the older sillimanite character is read as the character in `outputs/label_maps.json`, and the parenthetical gloss on bentonite is removed. No other alias table is applied.

### Expected behaviour of the smoke test

```bash
python -m rocknet examples/sample_tile.jpg --topk 3
```

The process exits 0 and prints JSON with `checkpoint_epoch` 2. The file is a thumbnail, so its top name is not a reported accuracy.

## Recorded hold-out result

These numbers are the stage-8 evaluation on `data/holdout`, with eight views, pair gap 0.32, and the nine-tile vote. They are not the internal-validation numbers stored in `configs/round_08.json`.

| Quantity | Value |
| --- | --- |
| Genetic group | 99.64% |
| Lithology, top 1 | 99.30% |
| Lithology, top 3 | 99.35% |
| Sedimentary / igneous / metamorphic lithology | 99.47% / 99.18% / 99.29% |

| Folder | Tiles |
| --- | --- |
| `data/holdout/sedimentary` | 1713 |
| `data/holdout/igneous` | 2187 |
| `data/holdout/metamorphic` | 2268 |

Re-running that evaluation:

```bash
python -m rocknet data/holdout/sedimentary data/holdout/igneous data/holdout/metamorphic --output holdout.json
python -m rocknet.score data/holdout/manifest.csv holdout.json
```

## Retraining

The stage commands, the directory they were launched from, and the epoch that was saved are in `docs/REPRODUCTION.md` and `configs/`. The stage-3 checkpoint is included, so stage 4 can be warm-started from it. Stages 1, 2, 4, and 5 still have to be run if those intermediate weights are needed; only the baseline, stage 3, and stage 8 files are in `weights/`.

Do not commit a joined `weights/model.pt`, `weights/baseline.pt`, or `weights/round03.pt`. Each is larger than 100 MB. GitHub rejects that push. The split parts are the files to commit. `.gitignore` excludes the joined files.

## Code availability statement

The training code, the stage-8 checkpoint, the baseline checkpoint used to start stage 1, the labeled tiles, the weak masks, and the 6168 hold-out tiles are released under the MIT license at https://github.com/Haliaeetus-pelagicus/rocknet-thinsection. Checkpoint files are stored as parts `weights/baseline.pt.part00`, `weights/round03.pt.part00`, and `weights/model.pt.part00` onward because GitHub rejects a single file larger than 100 MB.
