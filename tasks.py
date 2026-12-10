"""Matplotlib visualizations for Project 2.

The module deliberately contains plotting code only. Model fitting, the fixed
train/validation split, and data loading live in ``main.py``.
"""
from __future__ import annotations

import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.lines import Line2D


CLASS_NAMES = ("setosa", "versicolor", "virginica")
CLASS_COLORS = ("#4C78A8", "#F2A541", "#59A14F")
REGION_CMAP = ListedColormap(("#D9EAF7", "#FCE8C8", "#DDF0D5"))
REGION_NORM = BoundaryNorm(np.arange(-0.5, 3.0, 1.0), REGION_CMAP.N)
PROBABILITY_CMAP = "viridis"


def _label_2d_axes(ax) -> None:
    """Apply the shared coordinates required by the two-feature comparison."""
    ax.set(
        xlabel=r"Petal length $x_3$ (cm)",
        ylabel=r"Petal width $x_4$ (cm)",
        xlim=(0.6, 7.3),
        ylim=(-0.1, 2.8),
    )
    ax.grid(alpha=0.16, linewidth=0.6)


def _class_legend(ax, loc="best", **kwargs) -> None:
    handles = [
        Line2D(
            [], [], marker="o", linestyle="none", markerfacecolor=color,
            markeredgecolor="white", markeredgewidth=0.7, markersize=7,
            label=name,
        )
        for name, color in zip(CLASS_NAMES, CLASS_COLORS)
    ]
    ax.legend(handles=handles, loc=loc, framealpha=0.92, **kwargs)


def _label_3d_axes(ax) -> None:
    ax.set(
        xlabel=r"Sepal width $x_2$ (cm)",
        ylabel=r"Petal length $x_3$ (cm)",
        zlabel=r"Petal width $x_4$ (cm)",
    )
    ax.view_init(elev=23, azim=-128)
    ax.set_box_aspect((1.25, 1.25, 0.85))


def _scatter_observations_3d(ax, X, y) -> None:
    for class_id, name in ((1, "versicolor"), (2, "virginica")):
        mask = y == class_id
        ax.scatter(
            X[mask, 0], X[mask, 1], X[mask, 2],
            s=42, c=CLASS_COLORS[class_id], edgecolors="black",
            linewidths=0.55, depthshade=False, label=name, zorder=5,
        )


# Task #1: 2D decision regions
def plot_regions(ax, xx, yy, region, X, y):
    """Draw discrete predicted regions and overlay the measured Iris flowers.

    ``region`` contains class IDs on the grid defined by ``xx`` and ``yy``.
    The point coordinates and background grid both use raw centimetres.
    """
    if region.shape != xx.shape or xx.shape != yy.shape:
        raise ValueError("xx, yy and region must have identical shapes")

    ax.contourf(
        xx, yy, region, levels=np.arange(-0.5, 3.0, 1.0),
        cmap=REGION_CMAP, norm=REGION_NORM, alpha=0.92, antialiased=True,
    )
    ax.scatter(
        X[:, 0], X[:, 1], c=y, cmap=ListedColormap(CLASS_COLORS),
        norm=REGION_NORM, s=34, edgecolors="white", linewidths=0.65,
        alpha=0.95, zorder=3,
    )
    _label_2d_axes(ax)
    _class_legend(ax, loc="upper left")
    return ax


# Task #1: probability maps for each classifier
def plot_probabilities(axes, xx, yy, probabilities, class_names):
    """Draw one probability map per class with a shared fixed 0--1 scale."""
    axes = np.asarray(axes).ravel()
    if probabilities.shape != (*xx.shape, len(class_names)):
        raise ValueError("Probability array must be [grid rows, grid columns, classes]")
    if len(axes) != len(class_names):
        raise ValueError("One axis is required for each class")

    levels = np.linspace(0.0, 1.0, 21)
    for class_id, (ax, name) in enumerate(zip(axes, class_names)):
        probability = probabilities[..., class_id]
        image = ax.contourf(
            xx, yy, probability, levels=levels, cmap=PROBABILITY_CMAP,
            vmin=0.0, vmax=1.0,
        )
        if probability.min() < 0.5 < probability.max():
            ax.contour(
                xx, yy, probability, levels=[0.5], colors="white",
                linewidths=1.0, alpha=0.8,
            )
        ax.set_title(name.capitalize())
        _label_2d_axes(ax)
        if class_id:
            ax.set_ylabel("")
        colorbar = ax.figure.colorbar(image, ax=ax, fraction=0.047, pad=0.04)
        colorbar.set_label(rf"$P(\mathrm{{{name}}})$")
        colorbar.set_ticks(np.linspace(0.0, 1.0, 6))
    return axes


# Task #2: binary decision plane
def plot_boundary_3d(ax, model, X, y):
    """Plot observations and the plane where the binary class scores tie.

    For binary logistic regression, ``P(virginica)=0.5`` is equivalent to
    ``w2*x2 + w3*x3 + w4*x4 + b = 0``. The model uses raw centimetres.
    """
    w2, w3, w4 = np.asarray(model.coef_[0], dtype=float)
    bias = float(model.intercept_[0])
    if abs(w4) < 1e-12:
        raise ValueError("Cannot solve the decision plane for x4 when w4 is zero")

    x2_values = np.linspace(X[:, 0].min() - 0.15, X[:, 0].max() + 0.15, 32)
    x3_values = np.linspace(X[:, 1].min() - 0.15, X[:, 1].max() + 0.15, 32)
    x2_grid, x3_grid = np.meshgrid(x2_values, x3_values)
    x4_grid = -(w2 * x2_grid + w3 * x3_grid + bias) / w4

    ax.plot_surface(
        x2_grid, x3_grid, x4_grid, color="#8C8C8C", alpha=0.30,
        rstride=1, cstride=1, edgecolor="none", shade=False,
    )
    _scatter_observations_3d(ax, X, y)
    ax.set(
        xlim=(x2_values.min(), x2_values.max()),
        ylim=(x3_values.min(), x3_values.max()),
        zlim=(X[:, 2].min() - 0.15, X[:, 2].max() + 0.15),
    )
    _label_3d_axes(ax)
    ax.legend(loc="upper left", framealpha=0.9)
    ax.text2D(
        0.02, 0.02,
        rf"$q=0.5\;\Leftrightarrow\;{w2:.2f}x_2+{w3:.2f}x_3{w4:+.2f}x_4{bias:+.2f}=0$",
        transform=ax.transAxes, fontsize=9,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "alpha": 0.85},
    )
    return ax


# Task #3: probabilities in 3D
def plot_probability_3d(ax, model, X, y):
    """Color a three-feature probe grid by q = P(virginica), fixed to 0--1."""
    class_ids = list(model.classes_)
    if 2 not in class_ids:
        raise ValueError("The supplied binary model must contain class 2 (virginica)")
    virginica_column = class_ids.index(2)

    x2 = np.linspace(X[:, 0].min() - 0.15, X[:, 0].max() + 0.15, 11)
    x3 = np.linspace(X[:, 1].min() - 0.15, X[:, 1].max() + 0.15, 15)
    x4 = np.linspace(X[:, 2].min() - 0.15, X[:, 2].max() + 0.15, 11)
    gx2, gx3, gx4 = np.meshgrid(x2, x3, x4, indexing="ij")
    probes = np.column_stack((gx2.ravel(), gx3.ravel(), gx4.ravel()))
    q_virginica = model.predict_proba(probes)[:, virginica_column]

    probes_artist = ax.scatter(
        probes[:, 0], probes[:, 1], probes[:, 2], c=q_virginica,
        cmap=PROBABILITY_CMAP, vmin=0.0, vmax=1.0, s=12, alpha=0.28,
        depthshade=False,
    )
    _scatter_observations_3d(ax, X, y)
    ax.set(
        xlim=(x2.min(), x2.max()), ylim=(x3.min(), x3.max()),
        zlim=(x4.min(), x4.max()),
    )
    _label_3d_axes(ax)
    ax.legend(loc="upper left", framealpha=0.9)
    colorbar = ax.figure.colorbar(probes_artist, ax=ax, shrink=0.68, pad=0.10)
    colorbar.set_label(r"$q=P(\mathrm{virginica}\mid x_2,x_3,x_4)$")
    colorbar.set_ticks(np.linspace(0.0, 1.0, 6))
    return ax


# Task #4: replay saved classifier states without retraining
def draw_frame(ax, state, grid, shape, X, y):
    """Draw one saved linear-classifier state on the common two-feature grid.

    ``state`` is a mapping containing ``weights``, ``biases`` and the training
    split's fitted ``scaler``. Saved states use standardized [x3, x4] inputs;
    the displayed grid and measured flowers remain in raw centimetres.
    """
    weights = np.asarray(state["weights"], dtype=float)
    biases = np.asarray(state["biases"], dtype=float)
    scaled_grid = state["scaler"].transform(grid)
    region = (scaled_grid @ weights + biases).argmax(axis=1).reshape(shape)

    # ``shape`` describes the original meshgrid. Recover coordinate vectors
    # from the flattened grid without changing the required hook signature.
    x_values = np.unique(grid[:, 0])
    y_values = np.unique(grid[:, 1])
    if len(x_values) * len(y_values) != len(grid):
        raise ValueError("grid must contain a complete rectangular probe grid")
    xx, yy = np.meshgrid(x_values, y_values)
    if xx.shape != shape:
        raise ValueError("shape does not match the supplied probe grid")
    plot_regions(ax, xx, yy, region, X, y)
    return ax
