"""Build ten GitHub-renderable notebooks from executed experiment artifacts."""
import argparse
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[1]
STUDENT = (
    "**Student:** Harika G · **USN:** 1B24AI070 · **Semester:** 5th Semester · **Section:** B  \n"
    "**Branch:** Artificial Intelligence and Machine Learning · **Subject:** Deep Learning Laboratory"
)

PROGRAMS = [
    ("01_neuron_and_activations.ipynb", "Program 01 — Artificial neuron and activation curves",
     "A neuron computes $a=f(w^T x+b)$. Inspect a configurable NumPy neuron and compare the six activation curves.",
     "Fashion-MNIST is not used in this program.", ["activation_summary.json", "activation_comparison.png"],
     "print(json.dumps(json.load(open(RESULTS / 'activation_summary.json')), indent=2))\ndisplay(Image(filename=str(RESULTS / 'activation_comparison.png')))"),
    ("02_activation_derivatives.ipynb", "Program 02 — Activation derivatives and saturation",
     "Compare analytical derivatives; verify sigmoid saturation and the ReLU zero subgradient at negative inputs.",
     "Fashion-MNIST is not used in this program.", ["activation_summary.json", "activations/sigmoid.png"],
     "print(pd.DataFrame(json.load(open(RESULTS / 'activation_summary.json'))['derivatives']).T)\ndisplay(Image(filename=str(RESULTS / 'activations' / 'sigmoid.png')))"),
    ("03_gradient_flow.ipynb", "Program 03 — Gradient flow through depth",
     "Repeated local Jacobians illustrate vanishing products, sigmoid saturation, and a dead ReLU. This is a fixed-point illustration, not a random-network simulation.",
     "Fashion-MNIST is not used in this program.", ["gradient_flow.csv", "gradient_flow.png"],
     "flow = pd.read_csv(RESULTS / 'gradient_flow.csv')\nprint(flow.groupby('activation').tail(1).to_string(index=False))\ndisplay(Image(filename=str(RESULTS / 'gradient_flow.png')))"),
    ("04_perceptron_logic.ipynb", "Program 04 — Single-layer perceptron and Boolean logic",
     "Train a threshold perceptron on AND, OR and XOR. XOR is not linearly separable; a single linear decision boundary cannot classify all four points.",
     "Synthetic truth-table dataset; four deterministic Boolean input pairs.", ["backprop_summary.json", "perceptron_boundaries.png"],
     "print(pd.DataFrame(json.load(open(RESULTS / 'backprop_summary.json'))['perceptron']).T)\ndisplay(Image(filename=str(RESULTS / 'perceptron_boundaries.png')))"),
    ("05_backprop_xor_gradient_check.ipynb", "Program 05 — NumPy backpropagation, XOR and gradient check",
     "A tanh hidden layer learns XOR. Central finite differences verify analytical gradients; the smooth check uses a two-layer tanh network.",
     "Synthetic XOR truth table; controlled seed=7 for gradient checking.", ["backprop_summary.json", "xor_mlp.png"],
     "summary = json.load(open(RESULTS / 'backprop_summary.json'))\nprint('Gradient check:', summary['gradient_check'])\nprint('XOR MLP:', summary['xor_mlp'])\ndisplay(Image(filename=str(RESULTS / 'xor_mlp.png')))"),
    ("06_initialization_ablation.ipynb", "Program 06 — Weight initialization ablation",
     "Compare zero, small random, Xavier and He initialization using the same XOR model, seed, optimizer and update budget. Zero initialization preserves hidden-unit symmetry.",
     "Synthetic XOR truth table; all four trials use the same examples and seed.", ["initialization_comparison.csv", "initialization_comparison.png", "initialization_convergence.png"],
     "frame = pd.read_csv(RESULTS / 'initialization_comparison.csv')\nprint(frame.to_string(index=False))\ndisplay(Image(filename=str(RESULTS / 'initialization_comparison.png')))\ndisplay(Image(filename=str(RESULTS / 'initialization_convergence.png')))"),
    ("07_fashion_mnist_numpy_mlp.ipynb", "Program 07 — Fashion-MNIST NumPy MLP",
     "Download Fashion-MNIST with torchvision, stratify disjoint train/validation/test subsets, flatten 28×28 grayscale images to 784 features, and train softmax cross-entropy NumPy MLP.",
     "Source: torchvision.datasets.FashionMNIST (Zalando Research Fashion-MNIST); normalized uint8 pixels divided by 255. In full mode the intended split is 10,000/2,000/2,000; quick mode uses reduced stratified subsets.",
     ["backprop_summary.json", "numpy_fashion_classification_report.csv", "numpy_fashion_curves.png"],
     "summary = json.load(open(RESULTS / 'backprop_summary.json'))\nprint('Run and split:', summary['mode'], summary['fashion_numpy'])\nprint(pd.read_csv(RESULTS / 'numpy_fashion_classification_report.csv').to_string(index=False))\ndisplay(Image(filename=str(RESULTS / 'numpy_fashion_curves.png')))"),
    ("08_gradient_descent_and_optimizers.ipynb", "Program 08 — Gradient descent, optimizers and schedules",
     "Compare batch, stochastic and mini-batch gradient descent; evaluate SGD, momentum, Nesterov, AdaGrad, RMSprop, Adam and AdamW, plus constant, StepLR and cosine schedules.",
     "Synthetic regression for descent variants. Fashion-MNIST via torchvision for PyTorch trials; identical stratified splits, model, seed and epoch budgets within each comparison.",
     ["optimization_summary.json", "gradient_descent_convergence.png", "optimization_trajectory.png", "optimizer_comparison.csv", "optimizer_comparison.png", "optimizer_convergence.png"],
     "summary = json.load(open(RESULTS / 'optimization_summary.json'))\nprint('Configuration:', summary['config'])\nprint(pd.read_csv(RESULTS / 'gradient_descent_comparison.csv').to_string(index=False))\nprint(pd.read_csv(RESULTS / 'optimizer_comparison.csv').to_string(index=False))\ndisplay(Image(filename=str(RESULTS / 'optimization_trajectory.png')))\ndisplay(Image(filename=str(RESULTS / 'gradient_descent_convergence.png')))\ndisplay(Image(filename=str(RESULTS / 'optimizer_comparison.png')))\ndisplay(Image(filename=str(RESULTS / 'optimizer_convergence.png')))"),
    ("09_regularization_ablation.ipynb", "Program 09 — Regularization and overfitting ablation",
     "First train an expressive unregularized MLP on a stratified 100-example training subset to expose overfitting. Then compare dropout p=.2/.5, L2 via AdamW weight decay, train-only affine augmentation, validation-based early stopping, and a combined condition.",
     "Fashion-MNIST via torchvision; disjoint stratified splits; affine rotation/translation is applied to training batches only.",
     ["regularization_summary.json", "overfit_demo.png", "regularization_comparison.csv", "regularization_comparison.png", "regularization_validation_curves.png", "regularization_curves.png"],
     "summary = json.load(open(RESULTS / 'regularization_summary.json'))\nprint('Run configuration:', {key: summary[key] for key in ('mode', 'train_count', 'validation_count', 'test_count', 'budget_epochs')})\nprint('Small-subset overfit evidence:', summary['overfit_demo'])\nframe = pd.read_csv(RESULTS / 'regularization_comparison.csv')\nprint(frame.to_string(index=False))\ndisplay(Image(filename=str(RESULTS / 'overfit_demo.png')))\ndisplay(Image(filename=str(RESULTS / 'regularization_comparison.png')))\ndisplay(Image(filename=str(RESULTS / 'regularization_validation_curves.png')))\ndisplay(Image(filename=str(RESULTS / 'regularization_curves.png')))"),
    ("10_plain_vs_residual_mlp.ipynb", "Program 10 — Plain versus residual MLP",
     "Compare six-layer plain MLP and a width-matched residual MLP; identity skips add tensors with matching dimensions. Report actual parameter counts, measured gradient norms, validation curves and held-out test performance.",
     "Fashion-MNIST via torchvision; same stratified split, seed, Adam learning rate and epoch budget for both architectures.",
     ["residual_summary.json", "residual_comparison.csv", "residual_gradient_norms.csv", "residual_gradient_norms.png", "mlp_architectures.png", "residual_comparison.png"],
     "summary = json.load(open(RESULTS / 'residual_summary.json'))\nprint('Run configuration:', {key: summary[key] for key in ('mode', 'device', 'train_count', 'validation_count', 'test_count', 'epochs')})\nprint(pd.read_csv(RESULTS / 'residual_comparison.csv').to_string(index=False))\nprint('Gradient norms (first layers):')\nprint(pd.read_csv(RESULTS / 'residual_gradient_norms.csv').groupby('model').head(4).to_string(index=False))\ndisplay(Image(filename=str(RESULTS / 'mlp_architectures.png')))\ndisplay(Image(filename=str(RESULTS / 'residual_gradient_norms.png')))\ndisplay(Image(filename=str(RESULTS / 'residual_comparison.png')))"),
]


def build(mode):
    output = ROOT / "notebooks"
    results = ROOT / "results"
    for filename, title, summary, dataset, required, code in PROGRAMS:
        nb = nbformat.v4.new_notebook()
        nb.metadata.update({
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3"},
            "lab_student": {"name": "Harika G", "usn": "1B24AI070",
                            "semester": "5th Semester", "section": "B",
                            "branch": "Artificial Intelligence and Machine Learning",
                            "subject": "Deep Learning Laboratory"},
            "lab_run_mode": mode,
        })
        nb.cells = [
            nbformat.v4.new_markdown_cell(
                f"# {title}\n\n{STUDENT}\n\n## Aim and method\n{summary}\n\n"
                f"**Dataset and provenance:** {dataset}\n\n"
                f"**Saved artifacts checked:** {', '.join(required)}\n\n"
                f"**Reproducibility:** seed 42 for experiments unless the gradient-check cell states seed 7. "
                f"Run the repository from its root using `python run_all.py --mode {mode}`. "
                "The cells below read artifacts produced by that executed experiment; they do not train models again."
            ),
            nbformat.v4.new_code_cell(
                "from pathlib import Path\nimport json\nimport pandas as pd\nfrom IPython.display import Image, display\nROOT = Path.cwd()\nRESULTS = ROOT / 'results'\n"
                + code
            ),
        ]
        nbformat.write(nb, output / filename)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("quick", "full"), default="quick")
    build(parser.parse_args().mode)
    print(f"Built {len(PROGRAMS)} student-labeled notebooks for {parser.parse_args().mode} mode.")
