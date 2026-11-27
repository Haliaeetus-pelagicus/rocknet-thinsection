# Recorded training sequence

Each command is the string stored in that stage's `run_config.json`. The best epoch and the internal-validation lithology accuracy are the values stored in that stage's `train_metrics.json`. Internal validation is not the 6168-tile hold-out.

Run a stage only after the checkpoint named in `--resume` exists. The published stage-8 file is already in `weights/model.pt.part*`. The file that stage 1 resumes is in `weights/baseline.pt.part*`. Join either file, if you need it on disk, by concatenating its parts in order. `python -m rocknet` joins the stage-8 parts in memory and checks `weights/SHA256.txt`.

## Stage 0, the file stage 1 resumes

Twelve epochs were run. Internal validation kept epoch 12.

| Quantity | Value |
| --- | --- |
| Labeled tiles in the run | 12300 train, 2601 val, 2637 test |
| Lithology top-1 | 0.5186 |
| Lithology top-3 | 0.7040 |
| Genetic group | 0.8577 |

The separate command line for this initial run was not stored next to the later `run_config.json` files. The weight file itself is included, split as `weights/baseline.pt.part*`. Its digest is `weights/BASELINE_SHA256.txt`.

## Stage 1

Working directory: the parent of this repository's training tree, so that `训练集/outputs/checkpoints/best.pt` resolves. In this archive that weight is `weights/baseline.pt.part*`. Place the joined file at `outputs/checkpoints/baseline.pt` only if you repeat the command below with `--resume` pointed at that path.

Recorded command:

```text
python -m src.train --out-dir 第1次训练 --epochs 10 --lr 6e-5 --balanced --resume 训练集/outputs/checkpoints/best.pt
```

Best internal-validation epoch: 10. Lithology top-1 0.5529, top-3 0.7193, group 0.8666. Counts: 12300 train, 2601 val.

## Stage 2

Recorded command:

```text
python -m src.train --out-dir 第2次训练 --epochs 12 --lr 4e-5 --balanced --rebalance-rare --focus-hard --lambda-group 0.9 --lambda-hier 0.5 --lambda-top3 0.35 --lambda-gcons 0.35 --meta-group-w 2.2 --label-smoothing 0.04 --resume 第1次训练/checkpoints/best.pt
```

Best internal-validation epoch: 5. Lithology top-1 0.5628, top-3 0.7742, group 0.8833. Counts: 12516 train, 2493 val.

## Stage 3

The checkpoint is included as `weights/round03.pt.part*`. Its digest is `weights/ROUND03_SHA256.txt`. The file stores epoch 3 and image size 256. The metrics file does not store image size.

Recorded command:

```text
python -m src.train --out-dir 第3次训练 --epochs 12 --lr 2.5e-5 --balanced --rebalance-rare --focus-hard --lambda-group 0.85 --lambda-hier 0.45 --lambda-top3 0.25 --lambda-top1 0.45 --lambda-pair 0.4 --lambda-gcons 0.3 --meta-group-w 2.0 --label-smoothing 0.02 --resume 第2次训练/checkpoints/best.pt
```

Best internal-validation epoch: 3. Lithology top-1 0.5680, top-3 0.7830, group 0.8829. Counts: 12516 train, 2493 val, 2529 test. Image size stored in the checkpoint: 256.

Stage 4 resumes this file. Join `weights/round03.pt.part*` in order if you need `第3次训练/checkpoints/best.pt` on disk.

## Stage 4

Recorded command, including the absolute paths that were stored:

```text
python -m src.train --out-dir d:\大学\0科研\第4次训练 --epochs 12 --lr 2e-5 --balanced --rebalance-rare --focus-hard --focus-boost 3.8 --lambda-group 0.85 --lambda-hier 0.45 --lambda-top3 0.25 --lambda-top1 0.45 --lambda-pair 0.45 --lambda-gcons 0.3 --meta-group-w 1.4 --meta-sample-boost 1.1 --sed-group-w 1.5 --sed-lith-w 1.7 --sed-sample-boost 1.55 --sed-ckpt-w 0.5 --label-smoothing 0.02 --resume d:\大学\0科研\第3次训练\checkpoints\best.pt
```

Best internal-validation epoch: 11. Lithology top-1 0.5736, top-3 0.7750, group 0.8680. Counts: 12516 train, 2493 val.

## Stage 5

Recorded command:

```text
python -m src.train --out-dir 第5次训练 --epochs 16 --lr 1.5e-5 --balanced --rebalance-rare --focus-hard --focus-boost 4.5 --lambda-group 0.85 --lambda-hier 0.5 --lambda-top3 0.35 --lambda-top1 0.7 --lambda-pair 0.7 --lambda-gcons 0.35 --lambda-mlith 0.45 --lambda-mlith-decode 0.4 --pair-margin 0.7 --top1-margin 0.35 --focal-gamma 1.5 --sed-group-w 1.3 --sed-lith-w 1.45 --sed-sample-boost 1.35 --ign-lith-w 1.55 --ign-sample-boost 1.5 --meta-group-w 1.35 --meta-lith-w 1.55 --meta-sample-boost 1.35 --backbone-lr-mult 0.3 --label-smoothing 0.01 --resume 第4次训练/checkpoints/best.pt
```

Best internal-validation epoch: 15. Lithology top-1 0.5660, top-3 0.7657, group 0.8744. Counts: 12516 train, 2493 val.

## Stage 6

Recorded command:

```text
python -m src.train --out-dir 第6次训练 --epochs 16 --batch-size 16 --image-size 384 --lr 1.2e-5 --balanced --rebalance-rare --focus-hard --focus-boost 4.0 --use-all-labeled --val-frac 0.08 --use-arcface --arcface-s 16 --arcface-m 0.15 --lambda-pair-head 0.55 --pair-rerank-gap 0.18 --seg-size 160 --ema-decay 0.999 --use-checkpoint --lambda-group 0.8 --lambda-hier 0.45 --lambda-top3 0.45 --lambda-top1 0.75 --lambda-pair 0.65 --lambda-gcons 0.3 --lambda-mlith 0.35 --lambda-mlith-decode 0.3 --pair-margin 0.65 --top1-margin 0.3 --focal-gamma 1.0 --sed-group-w 1.2 --sed-lith-w 1.35 --sed-sample-boost 1.25 --ign-lith-w 1.45 --ign-sample-boost 1.4 --meta-group-w 1.25 --meta-lith-w 1.45 --meta-sample-boost 1.25 --backbone-lr-mult 0.25 --label-smoothing 0.0 --resume 第5次训练/checkpoints/best.pt
```

Best internal-validation epoch: 15. Image size 384. Lithology top-1 0.9787, top-3 0.9986, group 1.0. Counts: 16130 train, 1408 val. This stage turns on `--use-all-labeled`, so the internal split is rebuilt and is not the split column already stored in `outputs/dataset_index.csv`.

## Stage 7

Recorded command:

```text
python -m src.train --out-dir 第7次训练 --epochs 10 --batch-size 16 --image-size 384 --lr 8e-5 --balanced --rebalance-rare --focus-hard --focus-boost 5.0 --use-all-labeled --val-frac 0.08 --use-arcface --protect-other --align-informal --tune-group 变质岩 --resume 第6次训练/checkpoints/best.pt
```

Best internal-validation epoch: 3. Lithology top-1 0.9837, top-3 0.9986, group 1.0. Counts: 5960 train, 1408 val. Only the metamorphic subset is updated.

## Stage 8

The recorded command was launched from the training package directory, so the output path is `../第8次训练`.

```text
python -m src.train --out-dir ../第8次训练 --epochs 12 --batch-size 16 --image-size 384 --lr 6e-5 --balanced --rebalance-rare --focus-hard --focus-boost 6.0 --use-all-labeled --val-frac 0.08 --use-arcface --protect-hard --label-smoothing 0 --focal-gamma 1.2 --lambda-group 0 --lambda-seg 0 --lambda-content 0 --lambda-mineral 0 --lambda-hier 0.35 --lambda-top3 0.55 --lambda-top1 0.95 --lambda-pair 1.2 --lambda-pair-head 1.1 --pair-margin 0.9 --pair-rerank-gap 0.32 --use-checkpoint --seg-size 160 --ema-decay 0.999 --resume ../第7次训练/checkpoints/best.pt
```

Best internal-validation epoch: 2. Lithology top-1 0.9851, top-3 0.9972, group 1.0. Counts: 16130 train, 1408 val.

The hold-out numbers in `README.md` were measured afterwards with eight views, mineral prior, pair gap 0.32, and the nine-tile vote. They are not this internal-validation row.

## What a repeat cannot copy exactly

- Stages 1, 2, 4, and 5 do not record `image_size` in `train_metrics.json`. The stage-3 checkpoint stores 256. Stage 6 is the first stored command that sets `--image-size 384`.
- `--use-all-labeled` redraws the internal 8% validation split with the seed in `src/train.py`. A repeat of stage 6 or later selects its own best epoch on that redraw. The saved stage-8 parts are the weights that were kept, at epoch 2.
