# Deepfake Detection

Modular project for detecting synthetic media in images and videos. This scaffold includes configuration-driven training, inference, and evaluation pipelines for both spatial and temporal models.

## Structure
- `configs/`: YAML configs for detectors.
- `data/`: Raw and processed data layout with annotations.
- `src/`: Core packages for models, data processing, feature extraction, and utilities.
- `scripts/`: Entry points for training, inference, evaluation, and data prep.
- `experiments/`: Reproducible experiment configs and results.
- `checkpoints/`: Pretrained weights storage.
- `logs/`: Training and inference logs.
- `notebooks/`: Exploratory and analysis notebooks.
- `tests/`: Basic unit test skeletons.

## Getting Started
1) Create a virtual environment and install dependencies:
```
python -m venv .venv
.venv\\Scripts\\activate
pip install -r requirements.txt
```
2) Adjust a config in `configs/` and run a training script, e.g.:
```
python scripts/train/train_image_detector.py --config configs/image_detection.yaml
```
3) Track experiments under `experiments/` and sync checkpoints into `checkpoints/`.

## Notes
- Replace placeholder paths and hyperparameters as needed.
- This scaffold avoids heavy dependencies; extend `requirements.txt` when you add new components.
