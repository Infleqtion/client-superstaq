# Copyright 2026 Infleqtion, Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D

import supermarq


def test_plot_benchmark() -> None:
    supermarq.plotting.plot_benchmark(
        "test title",
        ["b1", "b2", "b3"],
        [[0.1, 0.1, 0.1], [0.2, 0.2, 0.2], [0.3, 0.3, 0.3]],
        spoke_labels=["f1", "f2", "f3"],
        show=False,
    )

    supermarq.plotting.plot_benchmark(
        "test title",
        ["b1", "b2", "b3", "b4", "b5"],
        [[0.1] * 5, [0.2] * 5, [0.3] * 5, [0.4] * 5, [0.5] * 5],
        spoke_labels=None,
        show=False,
    )


def test_plot_volumetric_results() -> None:
    supermarq.plotting.plot_volumetric_results(
        [(12, 6, 0.5), (20, 20, 0.01)],
        ymax=100,
        xmax=50,
        rect_width=0.2,
        rect_height=0.2,
        title="test",
        show=False,
    )

    supermarq.plotting.plot_volumetric_results(
        [(12, 6, 0.5), (20, 20, 0.01)],
        ymax=100,
        xmax=50,
        rect_width=0.2,
        rect_height=0.2,
        title=None,
        show=False,
    )


def test_plot_results() -> None:
    supermarq.plotting.plot_results([0.1, 0.2], ["b1", "b2"], show=False)


def test_plot_correlations() -> None:
    features = {"ghz5": [0.4, 1.0, 0.8, 0.47, 0.0, 0], "hsim4": [0.5, 1.0, 0.285, 0.59, 0.0, 0.38]}
    scores = {"ghz5": 1.0, "hsim4": 0.1}

    # Test with a single device
    supermarq.plotting.plot_correlations(
        features,
        scores,
        ["PC", "CD", "Ent", "Liv", "Mea", "Par"],
        device_name="ibmq_sim",
        show=False,
    )

    # Test with multiple devices
    supermarq.plotting.plot_correlations(
        features,
        [scores, scores],
        ["PC", "CD", "Ent", "Liv", "Mea", "Par"],
        device_name=["ibmq_sim", "aws_sim"],
        show=False,
    )


def test_annotate_heatmap() -> None:
    data = np.array([[0, 5], [10, 20]])
    ax = plt.subplot()
    im = ax.imshow(data, norm=Normalize(vmin=0, vmax=20), cmap="viridis")
    supermarq.plotting.annotate_heatmap(
        im,
        data=data,
        valfmt="{x:.2f}",
        textcolors=("black", "white"),
        threshold=0.5,
    )

    supermarq.plotting.annotate_heatmap(
        im,
        data=data,
        valfmt=mpl.ticker.StrMethodFormatter("${x:.2f}"),
        textcolors=("black", "white"),
        threshold=0.5,
    )


def test_close_line() -> None:
    theta = np.linspace(0, 2 * np.pi, 500)
    r = 1 + np.cos(theta)
    fig, ax = plt.subplots(11, subplot_kw={"projection": "polar"})
    plt.plot(theta, r)
    assert fig.get_axes.__name__ == "axes"

    line = Line2D([0, 1, 2, 0], [0, 1, 0, 0], color="blue", linewidth=2, marker="o", markersize=8)
    supermarq.plotting.RadarAxesMeta._close_line(ax, line=line)
