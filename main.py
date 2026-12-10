"""Reproduce all Project 2 figures, metrics, and the Task 4 replay.

Run ``python main.py --completed`` after installing requirements.txt.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
from PIL import Image
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from tasks import (
    draw_frame,
    plot_boundary_3d,
    plot_probabilities,
    plot_probability_3d,
    plot_regions,
)


FIGURE_TITLES = {
    "logistic_regions": "Logistic regression: decision regions",
    "logistic_probabilities": "Logistic regression: class probabilities",
    "forest_regions": "Random forest: decision regions",
    "forest_probabilities": "Random forest: class probabilities",
    "boundary_3d": r"Binary decision boundary: $q=P(\mathrm{virginica})=0.5$",
    "probability_3d": "Probability throughout the three-feature space",
}


def _save_core_figures(jobs, output_dir: Path) -> int:
    """Run the six required plotting calls and return unfinished-call count."""
    unfinished = 0
    for name, draw, kind in jobs:
        if kind == "panels":
            fig, ax = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
            fig.suptitle(FIGURE_TITLES[name], fontsize=15)
        elif kind == "3d":
            fig = plt.figure(figsize=(9, 7), layout="constrained")
            ax = fig.add_subplot(projection="3d")
            ax.set_title(FIGURE_TITLES[name], pad=18)
        else:
            fig, ax = plt.subplots(figsize=(7, 5), layout="constrained")
            ax.set_title(FIGURE_TITLES[name])
        try:
            draw(ax)
            fig.savefig(output_dir / f"{name}.png", dpi=180, facecolor="white")
            print("SAVED", name)
        except NotImplementedError as exc:
            unfinished += 1
            print("TODO", exc)
        finally:
            plt.close(fig)
    return unfinished


def _state_at(states, history, scaler, epoch: int):
    return {
        "weights": states["weights"][epoch],
        "biases": states["biases"][epoch],
        "scaler": scaler,
    }


def _save_learning_replay(
    states, history, scaler, grid, shape, X, y, output_dir, animation: bool = True
):
    """Save four snapshots, an accuracy plot, and an optional 31-frame GIF."""
    snapshot_epochs = (0, 15, 100, 300)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    for ax, epoch in zip(axes.ravel(), snapshot_epochs):
        draw_frame(ax, _state_at(states, history, scaler, epoch), grid, shape, X, y)
        ax.set_title(
            f"Epoch {epoch} | train {history['train_accuracy'][epoch]:.1%} | "
            f"validation {history['val_accuracy'][epoch]:.1%}"
        )
    fig.suptitle("Task 4: replaying saved classifier states", fontsize=16)
    fig.savefig(output_dir / "learning_replay.png", dpi=180, facecolor="white")
    plt.close(fig)
    print("SAVED learning_replay")

    fig, ax = plt.subplots(figsize=(8, 4.8), layout="constrained")
    ax.plot(history["epoch"], history["train_accuracy"], label="Training (105 flowers)", lw=2)
    ax.plot(history["epoch"], history["val_accuracy"], label="Validation (45 flowers)", lw=2)
    for epoch in snapshot_epochs:
        ax.axvline(epoch, color="gray", alpha=0.18, lw=0.8)
    ax.scatter(
        snapshot_epochs, history["val_accuracy"][list(snapshot_epochs)],
        color="#D1495B", s=28, zorder=4, label="Snapshot epochs",
    )
    ax.set(
        title="Accuracy across saved states", xlabel="Epoch", ylabel="Accuracy",
        xlim=(0, 300), ylim=(0.2, 1.02),
    )
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.grid(alpha=0.22)
    ax.legend(loc="lower right")
    fig.savefig(output_dir / "learning_accuracy.png", dpi=180, facecolor="white")
    plt.close(fig)
    print("SAVED learning_accuracy")

    if not animation:
        return

    gif_epochs = list(range(0, 301, 10))
    frames = []
    fig, ax = plt.subplots(figsize=(6.4, 4.8), layout="constrained")
    for epoch in gif_epochs:
        ax.clear()
        draw_frame(ax, _state_at(states, history, scaler, epoch), grid, shape, X, y)
        ax.set_title(
            f"Learning replay — epoch {epoch}\n"
            f"train {history['train_accuracy'][epoch]:.1%}, "
            f"validation {history['val_accuracy'][epoch]:.1%}"
        )
        fig.canvas.draw()
        rgba = np.asarray(fig.canvas.buffer_rgba())
        frames.append(Image.fromarray(rgba[..., :3].copy()))
    plt.close(fig)
    frames[0].save(
        output_dir / "learning_replay.gif", save_all=True, append_images=frames[1:],
        duration=140, loop=0, optimize=True,
    )
    print("SAVED learning_replay.gif (31 frames)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("outputs"))
    parser.add_argument("--completed", action="store_true", help="Fail if a core TODO remains")
    parser.add_argument("--skip-animation", action="store_true", help="Skip only the Task 4 GIF")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)

    iris = load_iris()
    X, y = iris.data[:, 2:4], iris.target
    train, val = train_test_split(
        np.arange(len(y)), test_size=0.3, stratify=y, random_state=42
    )
    scaler = StandardScaler().fit(X[train])
    xx, yy = np.meshgrid(np.linspace(0.6, 7.3, 160), np.linspace(-0.1, 2.8, 120))
    grid = np.c_[xx.ravel(), yy.ravel()]

    jobs = []
    metrics = {
        "dataset": "Iris (150 flowers)",
        "features_2d": ["petal length x3 (cm)", "petal width x4 (cm)"],
        "split": {"random_state": 42, "test_size": 0.3, "stratified": True,
                  "training_rows": len(train), "validation_rows": len(val)},
        "classifiers": {},
    }

    classifiers = (
        ("logistic", LogisticRegression(max_iter=500)),
        ("forest", RandomForestClassifier(n_estimators=100, random_state=42)),
    )
    for name, model in classifiers:
        model.fit(scaler.transform(X[train]), y[train])
        probability = model.predict_proba(scaler.transform(grid))
        region = model.classes_[probability.argmax(axis=1)].reshape(xx.shape)
        val_probability = model.predict_proba(scaler.transform(X[val]))
        val_prediction = model.classes_[val_probability.argmax(axis=1)]
        correct = int((val_prediction == y[val]).sum())
        print(f"{name}: validation {correct}/{len(val)} = {correct / len(val):.1%}")

        errors = [
            {
                "iris_row": int(row), "petal_length_cm": float(X[row, 0]),
                "petal_width_cm": float(X[row, 1]),
                "actual": iris.target_names[int(y[row])],
                "predicted": iris.target_names[int(prediction)],
                "predicted_probability": float(probabilities[prediction]),
            }
            for row, prediction, probabilities in zip(val, val_prediction, val_probability)
            if prediction != y[row]
        ]
        metrics["classifiers"][name] = {
            "validation_correct": correct,
            "validation_total": len(val),
            "validation_accuracy": correct / len(val),
            "class_order": model.classes_.tolist(),
            "misclassified_validation_flowers": errors,
        }
        jobs.extend([
            (f"{name}_regions", lambda ax, r=region: plot_regions(ax, xx, yy, r, X, y), "2d"),
            (f"{name}_probabilities",
             lambda axes, p=probability: plot_probabilities(
                 axes, xx, yy, p.reshape(*xx.shape, -1), iris.target_names
             ), "panels"),
        ])

    mask = y > 0
    X3 = iris.data[mask][:, [1, 2, 3]]
    y3 = y[mask]
    model3 = LogisticRegression(max_iter=1000).fit(X3, y3)
    metrics["binary_3d_model"] = {
        "training_rows": len(y3), "class_order": model3.classes_.tolist(),
        "features": ["sepal width x2 (cm)", "petal length x3 (cm)", "petal width x4 (cm)"],
        "coefficients": model3.coef_[0].tolist(), "intercept": float(model3.intercept_[0]),
    }
    jobs.extend([
        ("boundary_3d", lambda ax: plot_boundary_3d(ax, model3, X3, y3), "3d"),
        ("probability_3d", lambda ax: plot_probability_3d(ax, model3, X3, y3), "3d"),
    ])

    unfinished = _save_core_figures(jobs, args.out)

    states = np.load("data/learning_states.npz")
    history = np.genfromtxt("data/learning_history.csv", delimiter=",", names=True)
    if len(history) != len(states["weights"]) or len(history) != len(states["biases"]):
        raise ValueError("Saved parameter states and history must have the same length")
    _save_learning_replay(
        states, history, scaler, grid, xx.shape, X, y, args.out,
        animation=not args.skip_animation,
    )
    if args.skip_animation:
        print("SAVED Task 4 static figures; GIF skipped")

    metrics["task_4"] = {
        "epochs": len(history),
        "snapshot_epochs": [0, 15, 100, 300],
        "initial": {key: float(history[key][0]) for key in ("train_accuracy", "val_accuracy")},
        "final": {key: float(history[key][-1]) for key in ("train_accuracy", "val_accuracy")},
        "best_validation_accuracy": float(history["val_accuracy"].max()),
        "best_validation_epoch": int(history["epoch"][history["val_accuracy"].argmax()]),
    }
    with (args.out / "metrics.json").open("w", encoding="utf-8") as file:
        json.dump(metrics, file, ensure_ascii=False, indent=2)
    print("Unfinished plotting calls:", unfinished)
    if args.completed and unfinished:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
