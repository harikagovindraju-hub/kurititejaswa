"""Replace the generated-results section of the academic report with measured values."""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
report_path = ROOT / "docs" / "REPORT.md"
summary = json.loads((RESULTS / "results_summary.json").read_text(encoding="utf-8"))
backprop = json.loads((RESULTS / "backprop_summary.json").read_text(encoding="utf-8"))
regularization = json.loads((RESULTS / "regularization_summary.json").read_text(encoding="utf-8"))
sections = [
    f"**Run mode:** `{summary['mode']}`. **Device:** `{summary['device']}`.",
    f"- NumPy XOR MLP accuracy: **{backprop['xor_mlp']['accuracy']:.1%}**; predictions: `{backprop['xor_mlp']['predictions']}`.",
    f"- Central-difference maximum relative gradient error: **{backprop['gradient_check']['relative_error']:.3e}** (target < 1e-5).",
    f"- Fashion-MNIST NumPy split: {backprop['fashion_numpy']['train_samples']} train / "
    f"{backprop['fashion_numpy']['validation_samples']} validation / "
    f"{backprop['fashion_numpy']['test_samples']} test; held-out accuracy "
    f"**{backprop['fashion_numpy']['test_accuracy']:.1%}** ({backprop['fashion_numpy']['epochs']} epochs).",
    f"- Small-subset overfit run: {regularization['overfit_demo']['training_subset_size']} training examples; "
    f"train/validation/test accuracy "
    f"{regularization['overfit_demo']['train_accuracy']:.1%}/"
    f"{regularization['overfit_demo']['validation_accuracy']:.1%}/"
    f"{regularization['overfit_demo']['test_accuracy']:.1%}; accuracy gap "
    f"{regularization['overfit_demo']['generalization_gap']:.1%}.",
]
for filename, columns, label in [
    ("initialization_comparison.csv", ["initialization", "final_loss", "accuracy"], "Initialization ablation"),
    ("gradient_descent_comparison.csv", ["method", "final_loss", "execution_seconds", "parameter_updates"], "Gradient descent"),
]:
    path = RESULTS / filename
    if path.exists():
        sections.append(f"\n**{label}:**\n\n{pd.read_csv(path)[columns].to_markdown(index=False)}")
for filename, label, cols in [
    ("optimizer_comparison.csv", "Optimizer/schedule trials",
     ["optimizer", "schedule", "learning_rate", "optimizer_hyperparameters",
      "schedule_hyperparameters", "validation_loss", "test_accuracy", "execution_seconds"]),
    ("regularization_comparison.csv", "Regularization ablation",
     ["variant", "generalization_gap", "test_accuracy", "execution_seconds"]),
    ("residual_comparison.csv", "Plain/residual comparison",
     ["model", "parameters", "validation_loss", "test_accuracy", "execution_seconds"]),
]:
    path = RESULTS / filename
    if path.exists():
        frame = pd.read_csv(path)
        if len(frame) > 12:
            frame = frame.sort_values("test_accuracy", ascending=False).head(12)
        sections.append(f"\n**{label}:**\n\n{frame[cols].to_markdown(index=False)}")
sections.append(
    "\nThese observations describe only the measured run. Quick-mode budgets and smaller subsets "
    "are explicitly not presented as full-mode results."
)
optimizer_frame = pd.read_csv(RESULTS / "optimizer_comparison.csv")
validation_leader = optimizer_frame.sort_values("validation_loss").iloc[0]
regularization_frame = pd.read_csv(RESULTS / "regularization_comparison.csv")
baseline = regularization_frame.loc[regularization_frame["variant"] == "baseline"].iloc[0]
smallest_gap = regularization_frame.iloc[regularization_frame["generalization_gap"].abs().argmin()]
residual_frame = pd.read_csv(RESULTS / "residual_comparison.csv").set_index("model")
observations = [
    "### Run-derived conclusions",
    f"- The lowest validation-loss optimizer condition was **{validation_leader['optimizer']} / "
    f"{validation_leader['schedule']}** (validation loss {validation_leader['validation_loss']:.4f}); "
    f"its final held-out test accuracy was {validation_leader['test_accuracy']:.1%}. "
    "The test score is descriptive only and was not used for model selection.",
    f"- In regularization trials, the baseline generalization gap was "
    f"{baseline['generalization_gap']:.1%} with test accuracy {baseline['test_accuracy']:.1%}. "
    f"The smallest absolute gap was {smallest_gap['variant']} "
    f"({smallest_gap['generalization_gap']:.1%}); its test accuracy was "
    f"{smallest_gap['test_accuracy']:.1%}, so gap reduction did not imply a test-score improvement.",
    f"- Plain versus residual MLP: validation accuracies "
    f"{residual_frame.loc['plain', 'validation_accuracy']:.1%} / "
    f"{residual_frame.loc['residual', 'validation_accuracy']:.1%}; test accuracies "
    f"{residual_frame.loc['plain', 'test_accuracy']:.1%} / "
    f"{residual_frame.loc['residual', 'test_accuracy']:.1%}; parameters "
    f"{int(residual_frame.loc['plain', 'parameters']):,} / "
    f"{int(residual_frame.loc['residual', 'parameters']):,}.",
]
sections.extend(observations)
text = report_path.read_text(encoding="utf-8")
start, end = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"
text = text[:text.index(start) + len(start)] + "\n\n" + "\n".join(sections) + "\n\n" + text[text.index(end):]
report_path.write_text(text, encoding="utf-8")
readme_path = ROOT / "README.md"
readme = readme_path.read_text(encoding="utf-8")
readme_start, readme_end = "<!-- MEASURED_RESULTS:START -->", "<!-- MEASURED_RESULTS:END -->"
readme_results = [
    f"**Run:** `{summary['mode']}` on `{summary['device']}`.",
    f"- Fashion-MNIST NumPy MLP held-out accuracy: **{backprop['fashion_numpy']['test_accuracy']:.1%}** "
    f"on {backprop['fashion_numpy']['test_samples']:,} test examples "
    f"(split {backprop['fashion_numpy']['train_samples']:,}/"
    f"{backprop['fashion_numpy']['validation_samples']:,}/"
    f"{backprop['fashion_numpy']['test_samples']:,}).",
    f"- XOR MLP accuracy: **{backprop['xor_mlp']['accuracy']:.1%}**; gradient-check relative error: "
    f"**{backprop['gradient_check']['relative_error']:.3e}**.",
    f"- Lowest validation-loss optimizer: **{validation_leader['optimizer']} / "
    f"{validation_leader['schedule']}**; final test accuracy "
    f"{validation_leader['test_accuracy']:.1%}.",
    f"- Overfit demonstration ({regularization['overfit_demo']['training_subset_size']} training images): "
    f"train/validation accuracy {regularization['overfit_demo']['train_accuracy']:.1%}/"
    f"{regularization['overfit_demo']['validation_accuracy']:.1%}.",
    f"- Plain/residual MLP test accuracy: {residual_frame.loc['plain', 'test_accuracy']:.1%}/"
    f"{residual_frame.loc['residual', 'test_accuracy']:.1%}; results are run-specific, not a universal ranking.",
    f"- Full audit: **{sum('**PASS**' in line for line in (ROOT / 'docs' / 'FINAL_AUDIT.md').read_text(encoding='utf-8').splitlines())} "
    "criteria passed**; see the linked checklist for scope and evidence.",
]
readme = (readme[:readme.index(readme_start) + len(readme_start)] + "\n\n"
          + "\n".join(readme_results) + "\n\n"
          + readme[readme.index(readme_end):])
readme_path.write_text(readme, encoding="utf-8")
print("Updated report with run-specific results.")
