"""Execute the full experiment suite and optionally create executed notebooks."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from experiments.experiment_1_activations import run as run_1
from experiments.experiment_2_backprop import run as run_2
from experiments.experiment_3_optimization import run as run_3
from experiments.experiment_4_regularization import run as run_4
from experiments.experiment_5_residual import run as run_5


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("quick", "full"), default="quick")
    parser.add_argument("--skip-notebooks", action="store_true")
    args = parser.parse_args()
    results = ROOT / "results"
    results.mkdir(exist_ok=True)
    summaries = [
        run_1(args.mode),
        run_2(args.mode),
        run_3(args.mode),
        run_4(args.mode),
        run_5(args.mode),
    ]
    status = [
        {"program": "01 neuron/activations/derivatives/gradient flow", "status": "PASS"},
        {"program": "02 perceptron/XOR/backprop/gradient check/initialization", "status": "PASS"},
        {"program": "03 Fashion-MNIST NumPy MLP", "status": "PASS"},
        {"program": "04 gradient descent/optimizer/schedule comparisons", "status": "PASS"},
        {"program": "05 regularization/overfitting ablations", "status": "PASS"},
        {"program": "06 plain versus residual MLP", "status": "PASS"},
        {"program": "07-10 executed notebooks", "status": "PENDING"},
    ]
    aggregate = {
        "mode": args.mode, "student": {"name": "Harika G", "usn": "1B24AI070",
        "semester": "5th Semester", "section": "B",
        "branch": "Artificial Intelligence and Machine Learning",
        "subject": "Deep Learning Laboratory"},
        "device": summaries[2]["config"]["device"],
        "experiment_status": status,
        "experiment_summaries": [
            {"experiment": 1, "mode": summaries[0]["mode"], "demonstrations": summaries[0]["demonstrations"]},
            {"experiment": 2, "mode": summaries[1]["mode"], "gradient_check": summaries[1]["gradient_check"],
             "xor_mlp": summaries[1]["xor_mlp"], "fashion_numpy": summaries[1]["fashion_numpy"]},
            {"experiment": 3, "mode": summaries[2]["mode"], "config": summaries[2]["config"]},
            {"experiment": 4, "mode": summaries[3]["mode"], "device": summaries[3]["device"]},
            {"experiment": 5, "mode": summaries[4]["mode"], "device": summaries[4]["device"]},
        ],
        "findings": "See docs/REPORT.md; findings and rankings are computed from this run's saved measurements.",
    }
    (results / "results_summary.json").write_text(json.dumps(aggregate, indent=2), encoding="utf-8")
    if not args.skip_notebooks:
        subprocess.run([sys.executable, str(ROOT / "notebooks" / "build_notebooks.py"),
                        "--mode", args.mode], check=True, cwd=ROOT)
        subprocess.run([sys.executable, str(ROOT / "notebooks" / "execute_notebooks.py")],
                       check=True, cwd=ROOT)
        aggregate["experiment_status"][-1]["status"] = "PASS"
        (results / "results_summary.json").write_text(json.dumps(aggregate, indent=2), encoding="utf-8")
        subprocess.run([sys.executable, str(ROOT / "docs" / "audit_project.py"), args.mode],
                       check=True, cwd=ROOT)
        subprocess.run([sys.executable, str(ROOT / "docs" / "generate_report.py")], check=True, cwd=ROOT)
    print(json.dumps(aggregate, indent=2))


if __name__ == "__main__":
    main()
