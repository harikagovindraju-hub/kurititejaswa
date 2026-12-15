# Strict final audit — syllabus and notebook checklist

**Student:** Harika G · **USN:** 1B24AI070 · **Semester:** 5th Semester · **Section:** B

**Branch:** Artificial Intelligence and Machine Learning · **Subject:** Deep Learning Laboratory
**Audited run:** `full` | **Notebooks:** 10

> PASS means this specific criterion is backed by the saved evidence below. FAIL means incomplete or not verified; it is not silently promoted to PASS.

| # | Requirement | Status | Evidence |
|---:|---|:---:|---|
| 1 | Artificial neuron configurable from inputs, weights, bias and activation | **PASS** | NumPy neuron result recorded in activation_summary.json |
| 2 | Sigmoid, tanh, ReLU, leaky ReLU, GELU, SiLU and derivatives | **PASS** | Six implementations and individual activation plots present |
| 3 | Derivative numerical validation | **PASS** | central-difference relative error=2.907e-10 |
| 4 | Individual and combined labeled activation plots | **PASS** | Combined and six two-panel activation/derivative PNGs are nonempty |
| 5 | Depth-wise gradient magnitude and saturation/dead-ReLU demonstrations | **PASS** | Six activations × 20 depths and labeled log-scale plot |
| 6 | Single-layer AND and OR solved; XOR not solved | **PASS** | {'AND': 1.0, 'OR': 1.0, 'XOR': 0.5} |
| 7 | Perceptron decision boundaries and XOR MLP boundary/loss | **PASS** | Both saved plots exist |
| 8 | NumPy MLP XOR predictions and convergence | **PASS** | accuracy=100.0%, predictions=[0, 1, 1, 0] |
| 9 | Four controlled weight initializations | **PASS** | Four saved rows with identical XOR architecture, seed and update budget |
| 10 | Initialization convergence, final loss/accuracy and initial gradient magnitudes | **PASS** | Per-epoch convergence and initial gradient norm artifacts exist |
| 11 | Fashion-MNIST source and separate normalized train/validation/test partitions | **PASS** | torchvision FashionMNIST, stratified split sizes 10000/2000/2000 |
| 12 | Intended Fashion-MNIST 10,000/2,000/2,000 subset sizes | **PASS** | PASS only for the full split; quick subset is not a substitute |
| 13 | Fashion-MNIST curves, confusion matrix, report, and predictions | **PASS** | Saved accuracy/loss plot, classification report, and sample predictions |
| 14 | Batch, stochastic and mini-batch GD loss/time/update comparisons | **PASS** | Three measured methods; trajectory plot and comparison CSV |
| 15 | Optimization trajectory in parameter space | **PASS** | Weight/bias trajectories over objective contours |
| 16 | Seven PyTorch optimizer trials with saved train/validation/test metrics | **PASS** | 21 trials in full mode |
| 17 | Optimizer hyperparameters and learning rates recorded | **PASS** | Learning rate, optimizer settings, and schedule settings are saved per trial |
| 18 | Optimizer convergence plot and metric histories | **PASS** | Per-epoch training/validation loss and accuracy table plus convergence chart |
| 19 | Constant, StepLR and cosine trials for every optimizer (full matrix) | **PASS** | PASS only when each of 7 optimizers has all 3 schedules |
| 20 | Baseline and six regularization ablations | **PASS** | Measured variants: baseline, dropout_0.2, dropout_0.5, l2_weight_decay, augmentation, early_stopping, combined |
| 21 | Evidence that overfitting was demonstrated and reduced | **PASS** | small-subset train accuracy=100.0%, gap=32.7%; at least one regularized result must reduce the measured baseline gap |
| 22 | Training and validation loss/accuracy curves for regularization | **PASS** | Four-panel train/validation loss and accuracy plot |
| 23 | Plain/residual comparison with parameters, gradients, runtime and held-out test metrics | **PASS** | Two measured models and architecture/gradient artifacts |
| 24 | Comparable parameter counts (within 20%) | **PASS** | {'plain': 71690, 'residual': 75850} |
| 25 | All 10 notebooks execute, save outputs and contain no cell errors | **PASS** | 10/10 notebooks contain executed outputs |
| 26 | Notebook plots render as embedded image outputs | **PASS** | Each notebook includes embedded PNG output |
| 27 | README links resolve to all ten notebooks | **PASS** | 10/10 linked notebooks |
| 28 | Student details present in README, report and all notebook headers | **PASS** | Identity fields checked in README, result summary and notebook headers |
| 29 | Practical activation use-cases and student-designed extensions documented | **PASS** | Report contains an activation-use table and enumerates implemented extensions |
| 30 | No TODO or placeholder marker in Python, Markdown, notebook sources | **PASS** | Source scan (audit generator excluded) |
| 31 | Quick/full run labels and exact run configuration recorded | **PASS** | All five experiment JSON summaries report mode=full |
| 32 | Each activation derivative independently agrees with central differences | **PASS** | {'Sigmoid': '5.99e-11', 'Tanh': '4.09e-11', 'ReLU': '8.23e-11', 'Leaky ReLU': '8.23e-11', 'GELU': '1.69e-10', 'SiLU': '1.75e-10'} |
| 33 | All six individual charts show both activation and derivative | **PASS** | Six nonempty two-panel PNGs |
| 34 | Gradient-flow demonstrations record saturation, dead ReLU and Leaky-ReLU slope | **PASS** | Measured derivatives at saturated and inactive operating points |
| 35 | Activation equations, practical use cases and limitations are explained | **PASS** | Mathematical formulas and activation-use table in report |
| 36 | Perceptron examples include all truth-table labels and XOR nonseparability | **PASS** | Truth-table runs and explicit geometric explanation |
| 37 | NumPy MLP implements forward propagation, softmax cross-entropy, backprop and SGD | **PASS** | Inspected NumPy-only core implementation |
| 38 | Fashion-MNIST is normalized and flattened to 784 features | **PASS** | Loader code converts grayscale pixels to float32 in [0,1] |
| 39 | Fashion-MNIST train/validation/test sources are disjoint | **PASS** | Stratified training-derived train/validation indices and separate official test object |
| 40 | Fashion-MNIST saved train and validation loss/accuracy curves | **PASS** | Epoch history CSV contains all four metrics |
| 41 | Fashion-MNIST confusion matrix, classification report and sample predictions are saved | **PASS** | Saved confusion-matrix plot, per-class report and prediction examples |
| 42 | Optimization schedule and optimizer comparisons use common seed, dataset and architecture | **PASS** | Source uses a shared full-mode split, seed, architecture and epoch budget |
| 43 | Training/validation loss, accuracy, execution time and test accuracy are recorded | **PASS** | All 21 full-matrix result rows contain finite comparison metrics |
| 44 | Dropout probabilities 0.2 and 0.5 are individually measured | **PASS** | Both dropout ablations in CSV |
| 45 | Data augmentation is limited to training batches | **PASS** | Augmentation call occurs inside the training-batch loop only |
| 46 | Early stopping restores validation-selected model weights | **PASS** | Best validation checkpoint is restored by shared trainer |
| 47 | Plain and residual models use same seed, data splits, optimizer, rate and budget | **PASS** | Same training loop, dataset objects, Adam hyperparameters and full-mode epoch budget |
| 48 | Residual block identity tensors have matching dimensions | **PASS** | Identity skip addition and passing dimension unit test |
| 49 | Academic report includes abstract, objectives, equations, algorithms, results, limitations and references | **PASS** | Required report sections present |
| 50 | Professional dashboard has all requested navigation sections and is results-only | **PASS** | All dashboard sections load stored results and do not retrain |
| 51 | Notebook result images and generated CSV/JSON artifacts are actual nonempty files | **PASS** | Saved result artifacts are nonempty across full run |

## Ten-program notebook audit

| Program | Notebook | Executed cells with outputs | Required experiment output |
|---|---|:---:|---|
| 01_neuron_and_activations | [`01_neuron_and_activations.ipynb`](../notebooks/01_neuron_and_activations.ipynb) | PASS | Stored cell output/error scan |
| 02_activation_derivatives | [`02_activation_derivatives.ipynb`](../notebooks/02_activation_derivatives.ipynb) | PASS | Stored cell output/error scan |
| 03_gradient_flow | [`03_gradient_flow.ipynb`](../notebooks/03_gradient_flow.ipynb) | PASS | Stored cell output/error scan |
| 04_perceptron_logic | [`04_perceptron_logic.ipynb`](../notebooks/04_perceptron_logic.ipynb) | PASS | Stored cell output/error scan |
| 05_backprop_xor_gradient_check | [`05_backprop_xor_gradient_check.ipynb`](../notebooks/05_backprop_xor_gradient_check.ipynb) | PASS | Stored cell output/error scan |
| 06_initialization_ablation | [`06_initialization_ablation.ipynb`](../notebooks/06_initialization_ablation.ipynb) | PASS | Stored cell output/error scan |
| 07_fashion_mnist_numpy_mlp | [`07_fashion_mnist_numpy_mlp.ipynb`](../notebooks/07_fashion_mnist_numpy_mlp.ipynb) | PASS | Stored cell output/error scan |
| 08_gradient_descent_and_optimizers | [`08_gradient_descent_and_optimizers.ipynb`](../notebooks/08_gradient_descent_and_optimizers.ipynb) | PASS | Stored cell output/error scan |
| 09_regularization_ablation | [`09_regularization_ablation.ipynb`](../notebooks/09_regularization_ablation.ipynb) | PASS | Stored cell output/error scan |
| 10_plain_vs_residual_mlp | [`10_plain_vs_residual_mlp.ipynb`](../notebooks/10_plain_vs_residual_mlp.ipynb) | PASS | Stored cell output/error scan |

## Syllabus requirements not established by this run

- No failures detected by these automated checks; review measured evidence and scope notes.

This generated audit covers repository evidence and reproducibility; it does not certify external teacher rubric items not specified in the project requirements.
