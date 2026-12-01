"""
Evaluation Benchmark & Three-Engine Decoupling Tests.
"""

from pathlib import Path
from eval.run_evaluation import run_benchmark


def test_annotated_evaluation_benchmark(tmp_path: Path):
    ds_path = Path(__file__).resolve().parents[1] / "eval" / "annotated_eval_dataset.json"
    metrics = run_benchmark(ds_path, tmp_path / "eval_profiles")

    assert metrics["joint_angle_mae_deg"] <= 1.0
    assert metrics["temporal_alignment_mae_sec"] <= 0.25
    assert metrics["severity_macro_f1"] >= 0.95
    assert metrics["feedback_correctness_rate"] == 1.0
    assert metrics["occlusion_false_positive_rate"] == 0.0


def test_three_engines_decoupled():
    import app.engines.dance_intelligence as e1
    import app.engines.dance_criticism as e2
    import app.engines.visual_correction as e3

    s1 = Path(e1.__file__).read_text(encoding="utf-8")
    s2 = Path(e2.__file__).read_text(encoding="utf-8")
    s3 = Path(e3.__file__).read_text(encoding="utf-8")

    # Engine 1 (Intelligence) does not depend on Criticism or Video Rendering
    assert "comparison_video_renderer" not in s1
    assert "dance_feedback_engine" not in s1
    # Engine 2 (Criticism) does not depend on Video Rendering
    assert "comparison_video_renderer" not in s2
    # Engine 3 (Visual Correction) does not depend on Pose Extraction or DTW directly
    assert "pose_sequence_extractor" not in s3
    assert "dtw_aligner" not in s3
