# Usage

## Install
```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Quick end-to-end LOSO (fast_dev_run)
```bash
python main.py run --config config.yaml --outdir outputs
```

## Export TFLite int8
```bash
python main.py export_tflite --config config.yaml --model_dir outputs/fold_subject_*/trusttiny
```

## Profile TFLite
```bash
python main.py profile_tflite --tflite_path outputs/tflite/trusttiny_int8.tflite
```

Notes:
- WISDM and UCI HAR are downloaded automatically.
- PAMAP2 is large; place `PAMAP2_Dataset/` under `data/` or set `download_full=True` in `datasets/pamap2.py`.
