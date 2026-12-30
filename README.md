# SonoLamp

Training, evaluation, and inference code for **SonoLamp** (*Ultrasound-free angle-closure assessment and iridotomy decision support from slit-lamp photographs via cross-modal deep learning*), a cross-modal knowledge distillation framework that estimates anterior chamber angle-closure risk and central anterior chamber depth (ACD) from a single frontal slit-lamp anterior-segment photograph (ASP).

## Environment

Tested on Ubuntu 20.04.4 LTS with Python 3.11.0, PyTorch 2.5.1 (CUDA 12.1), TorchVision 0.20.1, NumPy 1.26.4, scikit-learn 1.4.2, and Pillow 10.2.0. Models were trained on an NVIDIA A800 (80 GB) GPU; inference runs on either GPU or CPU.

Install dependencies (typically completes within a few minutes):

```bash
pip install -r requirements.txt
```

## Structure

- `sonolamp/` — model definitions, datasets, losses, calibration, and evaluation metrics
- `train_ubm_teacher.py` — 5-fold patient-grouped radial UBM quadrant teacher training and OOF logit assembly
- `train_angle.py` — angle-closure ResNet-50 student training with UBM logit distillation and auxiliary ACD supervision
- `test_angle.py` — ensemble evaluation and logistic calibration for the angle-closure branch
- `train_acd.py` — axial UBM teacher (`--stage teacher`) and cross-modal central ACD student (`--stage distill`) training
- `test_acd.py` — evaluation for the central ACD branch
- `infer.py` — single-image or CSV inference returning calibrated closure probability, risk category, and estimated central ACD

## Data Format

Split CSV files (`train`, `val`, `test`) expect relative image paths under `--img-root`:

- Angle branch: `case_id`, `eye_side_id`, `image_path`, `superior`, `inferior`, `nasal`, `temporal` (`open` / `narrow` / `close`), plus `depth` (mm) for auxiliary ACD supervision and `{quadrant}_ubm_path` when training UBM teachers.
- Central ACD branch: `case_id`, `eye_side_id`, `image_path`, `acd_img` (axial UBM scan, training only), `depth` (mm).

## Usage

### 1. Angle-closure branch

Train 5-fold UBM quadrant teachers and assemble out-of-fold logits (`ubm_oof.pt`):

```bash
python train_ubm_teacher.py \
  --train-csv data/train.csv \
  --val-csv data/val.csv \
  --img-root data/images \
  --output-dir outputs/ubm_teachers \
  --amp
```

Train three angle-closure student models with distinct seeds (e.g., `42`, `43`, `44`):

```bash
python train_angle.py \
  --train-csv data/train.csv \
  --val-csv data/val.csv \
  --img-root data/images \
  --teacher-table outputs/ubm_teachers/ubm_oof.pt \
  --output-dir outputs/angle_seed42 \
  --seed 42 \
  --amp
```

Evaluate the 3-model ensemble:

```bash
python test_angle.py \
  --checkpoints checkpoints/angle_1.pt checkpoints/angle_2.pt checkpoints/angle_3.pt \
  --val-csv data/val.csv \
  --test-csv data/test.csv \
  --img-root data/images \
  --output-dir outputs/eval_angle
```

### 2. Central ACD branch

Train the axial UBM teacher, then distil into the ASP student:

```bash
python train_acd.py \
  --stage teacher \
  --train-csv data/train.csv \
  --val-csv data/val.csv \
  --img-root data/images \
  --output-dir outputs/ubm_acd_teacher \
  --amp

python train_acd.py \
  --stage distill \
  --train-csv data/train.csv \
  --val-csv data/val.csv \
  --img-root data/images \
  --teacher-ckpt outputs/ubm_acd_teacher/best.pt \
  --output-dir outputs/acd_distill \
  --amp
```

Evaluate the central ACD model:

```bash
python test_acd.py \
  --checkpoint checkpoints/acd.pt \
  --test-csv data/test.csv \
  --img-root data/images \
  --output-dir outputs/eval_acd
```

### 3. Inference

Run inference on a single slit-lamp photograph (no UBM input required):

```bash
python infer.py \
  --image sample.jpg \
  --angle-ckpts checkpoints/angle_1.pt checkpoints/angle_2.pt checkpoints/angle_3.pt \
  --acd-ckpt checkpoints/acd.pt
```

Inference prints JSON output (and optionally saves it via `--output-json`) containing the calibrated multi-quadrant closure probability, risk category (`low`, `intermediate`, or `high`), and estimated central ACD in millimetres (<1 s per image on GPU).

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.
