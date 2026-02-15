import argparse
import os
import yaml

from utils.seed import set_seed
from utils.logger import get_logger
from training.pipeline import run_loso_experiment
from scripts.export_tflite import export_tflite_cli
from scripts.profile_tflite import profile_tflite_cli


def load_cfg(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main():
    ap = argparse.ArgumentParser(description="TrustTiny-HAR reference implementation (TF/TFLite).")
    ap.add_argument("--config", type=str, default="config.yaml")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run", help="Run LOSO experiment (fast_dev_run by default).")
    p_run.add_argument("--outdir", type=str, default="outputs")

    p_exp = sub.add_parser("export_tflite", help="Export trained Keras model to fully-int8 TFLite.")
    p_exp.add_argument("--model_dir", type=str, required=True, help="Path to trained fold model dir.")
    p_exp.add_argument("--outdir", type=str, default=None)

    p_prof = sub.add_parser("profile_tflite", help="Profile a .tflite model with TFLite Interpreter.")
    p_prof.add_argument("--tflite_path", type=str, required=True)

    args = ap.parse_args()
    cfg = load_cfg(args.config)
    set_seed(int(cfg.get("seed", 42)))
    log = get_logger()

    if args.cmd == "run":
        os.makedirs(args.outdir, exist_ok=True)
        run_loso_experiment(cfg, args.outdir, log)
    elif args.cmd == "export_tflite":
        export_tflite_cli(cfg, args.model_dir, args.outdir)
    elif args.cmd == "profile_tflite":
        profile_tflite_cli(args.tflite_path)
    else:
        raise ValueError(f"Unknown cmd: {args.cmd}")


if __name__ == "__main__":
    main()
