# Deep Learning Laboratory AAT

## Artificial Neural Networks: Activation Functions, Backpropagation, Optimization and Regularization — An Experimental Study

| Student detail | Value |
|---|---|
| Student Name | Harika G |
| USN | 1B24AI070 |
| Semester | 5th Semester |
| Section | B |
| Branch | Artificial Intelligence and Machine Learning |
| Subject | Deep Learning Laboratory |

This repository contains five reproducible experiment scripts, ten executed Jupyter lab programs, a Streamlit dashboard, automated tests, CSV/JSON measurements, and a detailed academic report. Notebook outputs and report numbers are generated from the saved experiments; they are not hand-entered accuracy claims.

## Syllabus-to-experiment mapping

| Syllabus area | Experiment scripts | Executed programs |
|---|---|---|
| Neuron, six activations, derivatives, saturation and gradient flow | `experiments/experiment_1_activations.py` | [01 Neuron and activations](notebooks/01_neuron_and_activations.ipynb), [02 Derivatives](notebooks/02_activation_derivatives.ipynb), [03 Gradient flow](notebooks/03_gradient_flow.ipynb) |
| Perceptron, XOR, NumPy backpropagation, gradient checking and initializations | `experiments/experiment_2_backprop.py` | [04 Perceptron logic](notebooks/04_perceptron_logic.ipynb), [05 Backpropagation and gradient check](notebooks/05_backprop_xor_gradient_check.ipynb), [06 Initialization ablation](notebooks/06_initialization_ablation.ipynb) |
| NumPy Fashion-MNIST MLP, classification report and confusion matrix | `experiments/experiment_2_backprop.py` | [07 Fashion-MNIST NumPy MLP](notebooks/07_fashion_mnist_numpy_mlp.ipynb) |
| Batch/SGD/mini-batch descent; PyTorch optimizers and schedules | `experiments/experiment_3_optimization.py` | [08 Gradient descent and optimizers](notebooks/08_gradient_descent_and_optimizers.ipynb) |
| Dropout, L2, augmentation, early stopping and combined regularization | `experiments/experiment_4_regularization.py` | [09 Regularization ablation](notebooks/09_regularization_ablation.ipynb) |
| Plain versus residual MLP, gradient norms and parameter counts | `experiments/experiment_5_residual.py` | [10 Plain vs residual MLP](notebooks/10_plain_vs_residual_mlp.ipynb) |

All ten notebooks include this student's details in their first heading and contain saved executed outputs and embedded plots. Open notebooks directly in GitHub or run them in Jupyter after installing the dependencies.

## Experimental results

Latest checked-in run mode and measured summaries: see [results/results_summary.json](results/results_summary.json), [the generated academic report](docs/REPORT.md), and the [strict evidence-driven audit checklist](docs/FINAL_AUDIT.md). Quick-mode results are clearly labeled and must not be interpreted as full-budget benchmarks. The audit marks requirements that were not met or not established as FAIL.

<!-- MEASURED_RESULTS:START -->

**Run:** `full` on `cpu`.
- Fashion-MNIST NumPy MLP held-out accuracy: **70.8%** on 2,000 test examples (split 10,000/2,000/2,000).
- XOR MLP accuracy: **100.0%**; gradient-check relative error: **2.907e-10**.
- Lowest validation-loss optimizer: **Nesterov / cosine**; final test accuracy 85.3%.
- Overfit demonstration (100 training images): train/validation accuracy 100.0%/67.3%.
- Plain/residual MLP test accuracy: 82.1%/84.8%; results are run-specific, not a universal ranking.
- Full audit: **51 criteria passed**; see the linked checklist for scope and evidence.

<!-- MEASURED_RESULTS:END -->

![Activation functions and derivatives](results/activation_comparison.png)

![NumPy Fashion-MNIST learning curves and confusion matrix](results/numpy_fashion_curves.png)

![Optimizer comparison](results/optimizer_comparison.png)

![Regularization ablation](results/regularization_comparison.png)

![Plain and residual MLP comparison](results/residual_comparison.png)

## Project layout

```text
app.py                         Streamlit interactive dashboard
run_all.py                     Run experiment suite and execute all notebooks
requirements.txt               Python dependencies
src/                           NumPy models, dataset and PyTorch utilities
experiments/                   Five complete experiment programs
notebooks/                     Ten notebook programs plus build/execute utilities
results/                       Actual plots, run JSON, metrics CSV and notebook evidence
tests/                         Unit tests for derivatives, gradients, XOR and residual shapes
docs/REPORT.md                 Academic report and run-specific measured tables
docs/FINAL_AUDIT.md            Generated PASS/FAIL audit for individual requirements
```

Fashion-MNIST data is downloaded into `data/` on the first run and excluded from Git. All the experiment inputs, random seeds, run mode and relevant splits are saved with the generated metrics.

## Windows installation and commands

From PowerShell in the repository root:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pytest -q
python run_all.py --mode quick
streamlit run app.py
```

Quick mode executes every experiment with smaller data subsets/epoch counts. Run the longer intended comparisons with:

```powershell
python run_all.py --mode full
```

Full mode uses the 10,000/2,000/2,000 Fashion-MNIST train/validation/test subsets, performs the full optimizer-by-schedule matrix, and increases training budgets. GPU is detected automatically; CPU works without CUDA. To only rerun tests, use `python -m pytest -q`. The dashboard reads saved artifacts and does not train models when it opens.

## Design and evaluation notes

- NumPy implements the core MLP forward pass, softmax cross-entropy, backpropagation, and SGD updates without a neural-network framework.
- Fashion-MNIST subsets are stratified; validation is kept out of gradient updates; the official test partition is used only for final evaluation.
- PyTorch comparisons reset seeds and use shared stratified splits, model dimensions, and training budgets within each comparison.
- Early stopping restores the best validation-loss checkpoint. Geometric affine augmentation is applied to training batches only.
- GELU uses its exact normal-CDF definition. ReLU's derivative at exactly zero is assigned the conventional subgradient 0.
- The depth plot deliberately shows repeated local derivative products as an explanatory illustration, not a random initialized network simulation.
- Student-designed extensions include stable sigmoid arithmetic, all-parameter finite-difference checking, per-layer residual gradient plots, initialization convergence traces, and a results-only interactive simulator/dashboard.
- See [the final audit](docs/FINAL_AUDIT.md) before treating any item as completed. PASS is reserved for checked evidence.

## License and citations

The Fashion-MNIST dataset is by Xiao, Rasul and Vollgraf (2017), [arXiv:1708.07747](https://arxiv.org/abs/1708.07747). The full mathematical background and references for initialization, optimizers, dropout and residual networks are in [docs/REPORT.md](docs/REPORT.md).
