"""Regression checks for the numerical assumptions behind the figures."""
from __future__ import annotations

import unittest

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from tasks import draw_frame, plot_boundary_3d, plot_probabilities, plot_regions


class VisualizationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        iris = load_iris()
        cls.iris = iris
        cls.X, cls.y = iris.data[:, 2:4], iris.target
        cls.train, cls.val = train_test_split(
            np.arange(len(cls.y)), test_size=0.3, stratify=cls.y, random_state=42
        )
        cls.scaler = StandardScaler().fit(cls.X[cls.train])
        cls.xx, cls.yy = np.meshgrid(
            np.linspace(0.6, 7.3, 40), np.linspace(-0.1, 2.8, 30)
        )
        cls.grid = np.c_[cls.xx.ravel(), cls.yy.ravel()]

    def tearDown(self):
        plt.close("all")

    def test_regions_and_probability_panels(self):
        model = LogisticRegression(max_iter=500).fit(
            self.scaler.transform(self.X[self.train]), self.y[self.train]
        )
        probability = model.predict_proba(self.scaler.transform(self.grid))
        region = model.classes_[probability.argmax(axis=1)].reshape(self.xx.shape)

        fig, ax = plt.subplots()
        plot_regions(ax, self.xx, self.yy, region, self.X, self.y)
        self.assertEqual(ax.get_xlim(), (0.6, 7.3))
        self.assertEqual(len(ax.collections), 2)  # filled regions + measured flowers

        fig, axes = plt.subplots(1, 3)
        plot_probabilities(
            axes, self.xx, self.yy, probability.reshape(*self.xx.shape, -1),
            self.iris.target_names,
        )
        self.assertEqual(len(fig.axes), 6)  # three panels + three colorbars
        self.assertTrue(np.allclose(probability.sum(axis=1), 1.0))

    def test_binary_plane_satisfies_zero_score(self):
        mask = self.y > 0
        X3 = self.iris.data[mask][:, [1, 2, 3]]
        y3 = self.y[mask]
        model = LogisticRegression(max_iter=1000).fit(X3, y3)
        w2, w3, w4 = model.coef_[0]
        bias = model.intercept_[0]
        x4 = -(w2 * 3.0 + w3 * 5.0 + bias) / w4
        score = w2 * 3.0 + w3 * 5.0 + w4 * x4 + bias
        self.assertAlmostEqual(score, 0.0, places=10)
        self.assertAlmostEqual(model.predict_proba([[3.0, 5.0, x4]])[0, 1], 0.5, places=10)

        fig = plt.figure()
        ax = fig.add_subplot(projection="3d")
        plot_boundary_3d(ax, model, X3, y3)
        self.assertEqual(len(ax.collections), 3)  # one plane + two observed species

    def test_replay_final_state_matches_saved_history(self):
        states = np.load("data/learning_states.npz")
        history = np.genfromtxt("data/learning_history.csv", delimiter=",", names=True)
        state = {
            "weights": states["weights"][-1], "biases": states["biases"][-1],
            "scaler": self.scaler,
        }
        train_prediction = (
            self.scaler.transform(self.X[self.train]) @ state["weights"] + state["biases"]
        ).argmax(axis=1)
        val_prediction = (
            self.scaler.transform(self.X[self.val]) @ state["weights"] + state["biases"]
        ).argmax(axis=1)
        self.assertAlmostEqual(
            (train_prediction == self.y[self.train]).mean(), history["train_accuracy"][-1]
        )
        self.assertAlmostEqual(
            (val_prediction == self.y[self.val]).mean(), history["val_accuracy"][-1]
        )
        self.assertEqual((val_prediction == self.y[self.val]).sum(), 41)

        fig, ax = plt.subplots()
        draw_frame(ax, state, self.grid, self.xx.shape, self.X, self.y)
        self.assertEqual(len(ax.collections), 2)


if __name__ == "__main__":
    unittest.main()
