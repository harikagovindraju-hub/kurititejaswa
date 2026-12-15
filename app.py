"""Interactive, results-only Streamlit dashboard for the lab experiments."""
import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
st.set_page_config(page_title="Deep Learning Lab AAT", page_icon="🧠", layout="wide")
st.markdown(
    """<style>
    .stApp { background: #ffffff; }
    h1, h2, h3 { color: #17365d; }
    [data-testid="stMetric"] { background: #f1f7ff; padding: 14px; border-radius: 12px; }
    </style>""",
    unsafe_allow_html=True,
)

PAGES = [
    "Project overview", "Neuron simulator", "Activation functions", "Gradient flow",
    "Perceptron and XOR", "Numerical gradient checking", "Weight initialization",
    "Fashion-MNIST", "Gradient descent", "Optimizers and schedules",
    "Regularization and overfitting", "Plain vs residual MLP", "Final findings",
]
page = st.sidebar.radio("Navigate experiments", PAGES)
st.sidebar.caption("Harika G | 1B24AI070 | Semester 5 | Section B")


def json_result(name):
    path = RESULTS / name
    if not path.exists():
        st.info("Run `python run_all.py --mode quick` to generate the saved experiment results.")
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def saved_image(name, caption=None):
    path = RESULTS / name
    if path.exists():
        st.image(str(path), caption=caption, use_container_width=True)
    else:
        st.info(f"Run experiments to generate `{name}`.")


def chart_csv(name, x, y, color=None, title=None):
    path = RESULTS / name
    if not path.exists():
        st.info(f"Run experiments to generate `{name}`.")
        return
    frame = pd.read_csv(path)
    if x not in frame or y not in frame:
        st.warning(f"The saved result `{name}` does not contain the requested chart fields.")
        return
    fig = px.line(frame, x=x, y=y, color=color, markers=True, title=title)
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(frame, use_container_width=True)


st.title("Artificial Neural Networks: Experimental Study")
if page == "Project overview":
    st.subheader("Deep Learning Laboratory — Academic dashboard")
    st.markdown(
        "**Student:** Harika G · **USN:** 1B24AI070 · **Semester:** 5th · **Section:** B  \n"
        "**Branch:** Artificial Intelligence and Machine Learning · **Subject:** Deep Learning Laboratory"
    )
    st.write("Explore activation functions, backpropagation, optimization, regularization and residual networks.")
    summary = json_result("results_summary.json")
    if summary:
        st.caption(f"Saved run: {summary['mode']} mode | device: {summary.get('device', 'CPU/GPU per experiment')}")
        st.dataframe(pd.DataFrame(summary.get("experiment_status", [])), use_container_width=True)
    st.markdown("**Dataset:** Fashion-MNIST, loaded with `torchvision.datasets.FashionMNIST`; splits are stratified.")
elif page == "Neuron simulator":
    from src.activations import ACTIVATIONS
    from src.numpy_nn import Neuron
    st.subheader("Artificial neuron: y = f(w · x + b)")
    count = st.slider("Input dimension", 1, 8, 3)
    cols = st.columns(2)
    inputs = [cols[0].number_input(f"x{i + 1}", value=float(i + 1), key=f"x{i}") for i in range(count)]
    weights = [cols[1].number_input(f"w{i + 1}", value=1.0, key=f"w{i}") for i in range(count)]
    bias = st.number_input("Bias", value=0.0)
    activation = st.selectbox("Activation", list(ACTIVATIONS))
    st.metric("Neuron output", f"{Neuron(__import__('numpy').array(weights), bias, activation).forward(__import__('numpy').array(inputs)):.6f}")
elif page == "Activation functions":
    from src.activations import ACTIVATIONS
    st.subheader("Activation functions and derivatives")
    selected = st.multiselect("Functions", list(ACTIVATIONS), default=list(ACTIVATIONS))
    import numpy as np
    x = np.linspace(-6, 6, 401)
    fig = go.Figure()
    for name in selected:
        f, df = ACTIVATIONS[name]
        fig.add_trace(go.Scatter(x=x, y=f(x), name=f"{name}"))
        fig.add_trace(go.Scatter(x=x, y=df(x), name=f"{name} derivative", line={"dash": "dash"}))
    fig.update_layout(title="Activation and derivative", xaxis_title="x", yaxis_title="value")
    st.plotly_chart(fig, use_container_width=True)
    saved_image("activation_comparison.png", "Saved activation/derivative comparison")
elif page == "Gradient flow":
    chart_csv("gradient_flow.csv", "depth", "gradient_magnitude", "activation",
              "Repeated local derivative products (illustrative)")
    saved_image("gradient_flow.png")
elif page == "Perceptron and XOR":
    saved_image("perceptron_boundaries.png")
    saved_image("xor_mlp.png")
    data = json_result("backprop_summary.json")
    if data:
        st.json({"single_layer_perceptron": data["perceptron"], "xor_mlp": data["xor_mlp"]})
elif page == "Numerical gradient checking":
    data = json_result("backprop_summary.json")
    if data:
        st.metric("Maximum relative error", f"{data['gradient_check']['relative_error']:.3e}")
        st.json(data["gradient_check"])
elif page == "Weight initialization":
    saved_image("initialization_comparison.png")
    saved_image("initialization_convergence.png")
    path = RESULTS / "initialization_comparison.csv"
    if path.exists():
        st.dataframe(pd.read_csv(path), use_container_width=True)
elif page == "Fashion-MNIST":
    saved_image("numpy_fashion_curves.png")
    path = RESULTS / "numpy_fashion_classification_report.csv"
    if path.exists():
        st.dataframe(pd.read_csv(path), use_container_width=True)
    predictions = RESULTS / "fashion_sample_predictions.json"
    if predictions.exists():
        st.subheader("Sample predictions")
        st.dataframe(pd.read_json(predictions), use_container_width=True)
elif page == "Gradient descent":
    saved_image("gradient_descent_convergence.png")
    saved_image("optimization_trajectory.png")
    path = RESULTS / "gradient_descent_comparison.csv"
    if path.exists():
        st.dataframe(pd.read_csv(path), use_container_width=True)
elif page == "Optimizers and schedules":
    saved_image("optimizer_comparison.png")
    saved_image("optimizer_convergence.png")
    path = RESULTS / "optimizer_comparison.csv"
    if path.exists():
        st.dataframe(pd.read_csv(path), use_container_width=True)
        frame = pd.read_csv(path)
        fig = px.scatter(frame, x="execution_seconds", y="test_accuracy", color="optimizer",
                         symbol="schedule", hover_data=["validation_loss", "learning_rate"],
                         title="Measured runtime versus held-out accuracy")
        st.plotly_chart(fig, use_container_width=True)
elif page == "Regularization and overfitting":
    saved_image("overfit_demo.png", "Unregularized MLP trained on a stratified 100-example subset")
    saved_image("regularization_comparison.png")
    saved_image("regularization_validation_curves.png")
    saved_image("regularization_curves.png")
    path = RESULTS / "regularization_comparison.csv"
    if path.exists():
        st.dataframe(pd.read_csv(path), use_container_width=True)
    data = json_result("regularization_summary.json")
    if data:
        st.json(data["overfit_demo"])
elif page == "Plain vs residual MLP":
    saved_image("mlp_architectures.png")
    saved_image("residual_gradient_norms.png")
    saved_image("residual_comparison.png")
    path = RESULTS / "residual_comparison.csv"
    if path.exists():
        st.dataframe(pd.read_csv(path), use_container_width=True)
elif page == "Final findings":
    summary = json_result("results_summary.json")
    report = ROOT / "docs" / "REPORT.md"
    if summary:
        st.dataframe(pd.DataFrame(summary.get("experiment_status", [])), use_container_width=True)
        optimizer_path = RESULTS / "optimizer_comparison.csv"
        if optimizer_path.exists():
            optimizer_frame = pd.read_csv(optimizer_path)
            measured = optimizer_frame.sort_values("validation_loss").iloc[0]
            st.write(
                f"Lowest validation loss in this {summary['mode']} run: "
                f"{measured['optimizer']} / {measured['schedule']} "
                f"({measured['validation_loss']:.4f}); final test accuracy "
                f"{measured['test_accuracy']:.1%}. The test score is reported, not used for selection."
            )
        regularization = json_result("regularization_summary.json")
        if regularization:
            st.write(f"Small-subset overfit gap: {regularization['overfit_demo']['generalization_gap']:.1%} "
                     f"on {regularization['overfit_demo']['training_subset_size']} training samples.")
        residual_path = RESULTS / "residual_comparison.csv"
        if residual_path.exists():
            residual = pd.read_csv(residual_path).set_index("model")
            st.write(f"Plain/residual test accuracy: {residual.loc['plain', 'test_accuracy']:.1%} / "
                     f"{residual.loc['residual', 'test_accuracy']:.1%}; parameter counts: "
                     f"{int(residual.loc['plain', 'parameters']):,} / "
                     f"{int(residual.loc['residual', 'parameters']):,}.")
    if report.exists():
        st.markdown(report.read_text(encoding="utf-8"))
