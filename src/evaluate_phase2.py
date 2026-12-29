"""
Evaluate the Phase 2 checkpoint on the test set.
Reads from:  checkpoints/phase2_best.pth
Writes to:   results/phase2_test_metrics.json
             results/phase2_confusion_matrix.png
             results/phase2_sample_predictions.png

Run:
    python src/evaluate_phase2.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from config import cfg

# Temporarily point checkpoint and results paths to phase2 outputs
cfg.checkpoint_dir = cfg.checkpoint_dir   # same folder, different filename

PHASE2_CKPT    = cfg.checkpoint_dir / "phase2_best.pth"
PHASE2_METRICS = cfg.results_dir    / "phase2_test_metrics.json"
PHASE2_CM      = cfg.results_dir    / "phase2_confusion_matrix.png"
PHASE2_SAMPLES = cfg.results_dir    / "phase2_sample_predictions.png"

# Import evaluate and patch paths before running
import evaluate as ev

if __name__ == "__main__":
    if not PHASE2_CKPT.exists():
        print(f"ERROR: {PHASE2_CKPT} not found. Run train_phase2.py first.")
        sys.exit(1)

    metrics = ev.evaluate(checkpoint_path=PHASE2_CKPT)

    # Re-save to phase2-specific filenames (evaluate() already saved to default names)
    import json, shutil
    shutil.copy(cfg.results_dir / "test_metrics.json",        PHASE2_METRICS)
    shutil.copy(cfg.results_dir / "confusion_matrix.png",     PHASE2_CM)
    shutil.copy(cfg.results_dir / "sample_predictions.png",   PHASE2_SAMPLES)

    print(f"\nPhase 2 results saved:")
    print(f"  {PHASE2_METRICS}")
    print(f"  {PHASE2_CM}")
    print(f"  {PHASE2_SAMPLES}")
