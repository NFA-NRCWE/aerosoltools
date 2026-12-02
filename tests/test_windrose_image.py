"""Wind roses drawn over a map image (``img`` / ``img_scalar``)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

import aerosoltools as at  # noqa: E402

DEVLABS = Path(__file__).parent / "data" / "Devlabs"


@pytest.fixture(scope="module")
def weather():
    return at.load_devlabs_file(DEVLABS)


@pytest.fixture
def map_png(tmp_path):
    img = np.ones((40, 40, 3))
    img[18:22, :, 1:] = 0  # a red cross marking the station
    img[:, 18:22, 1:] = 0
    path = tmp_path / "site.png"
    plt.imsave(path, img)
    return str(path)


@pytest.mark.parametrize("rose", [at.wind_rose, at.wind_rose_inv])
def test_rose_sits_centred_on_the_map(weather, map_png, rose):
    fig, ax = rose(weather, weather, parameter="PM2.5", rebin_freq="5min", img=map_png)
    try:
        fig.canvas.draw()  # the colour bar must not have shrunk the rose
        image_axes = next(a for a in fig.axes if a.images)
        assert ax.name == "polar"
        np.testing.assert_allclose(
            ax.get_position().bounds, image_axes.get_position().bounds
        )
        colorbar = next(a for a in fig.axes if a not in (ax, image_axes))
        assert colorbar.get_position().x0 >= ax.get_position().x1
        assert colorbar.get_ylabel().startswith("PM2.5")
        mesh = next(c for c in ax.collections if hasattr(c, "get_array"))
        assert mesh.get_alpha() == pytest.approx(0.7)  # the map shows through
    finally:
        plt.close(fig)


def test_img_scalar_scales_and_shifts_the_map(weather, map_png):
    fig, ax = at.wind_rose(
        weather,
        weather,
        parameter="PM2.5",
        rebin_freq="5min",
        img=map_png,
        img_scalar=[2, 300, -600],
    )
    try:
        image = next(a for a in fig.axes if a.images).images[0]
        assert image.get_extent() == pytest.approx([-5700, 6300, -6600, 5400])
    finally:
        plt.close(fig)


def test_without_an_image_nothing_changes(weather):
    fig, ax = at.wind_rose(weather, weather, parameter="PM2.5", rebin_freq="5min")
    try:
        assert not any(a.images for a in fig.axes)
        mesh = next(c for c in ax.collections if hasattr(c, "get_array"))
        assert mesh.get_alpha() in (None, 1.0)
    finally:
        plt.close(fig)
