import numpy as np
import onnx
import pytest
import rasterio
import torch
from onnx import TensorProto, helper
from rasterio.transform import from_origin

from sat2city.infer import OVERLAP, TILE, predict_large, raster_gsd, window_starts
from sat2city.onnx_model import OnnxHeight


class GreenModel(torch.nn.Module):
    """Predicts the normalised green channel: a known, position-independent answer."""

    def forward(self, x):
        return x[:, 1]


def test_predict_large_blends_without_seams():
    rng = np.random.default_rng(0)
    rgb = rng.integers(0, 255, (TILE + 400, TILE + 300, 3), dtype=np.uint8)
    rgb[..., 1] = 120  # constant green -> constant prediction everywhere
    out = predict_large(GreenModel(), rgb, device="cpu")
    assert out.shape == rgb.shape[:2]
    assert np.allclose(out, out[0, 0], atol=1e-3)  # no seams from tiling/blending


def test_predict_large_single_tile_path():
    rgb = np.full((300, 200, 3), 50, np.uint8)
    out = predict_large(GreenModel(), rgb, device="cpu")
    assert out.shape == (300, 200)


@pytest.mark.parametrize("shape", [(500, 1500), (1500, 500)])
def test_predict_large_strip(shape):
    # wider than one window but shorter than it: used to crash on a negative window start
    out = predict_large(GreenModel(), np.full((*shape, 3), 120, np.uint8), device="cpu")
    assert out.shape == shape
    assert np.allclose(out, out[0, 0], atol=1e-3)


def test_window_starts_cover_the_image():
    assert window_starts(500, 518) == [0]
    starts = window_starts(1500, 518)
    assert starts[0] == 0 and starts[-1] + 518 == 1500
    assert all(b - a <= 518 - OVERLAP for a, b in zip(starts, starts[1:]))


def test_window_size():
    sizes = []

    def model(x):
        sizes.append(tuple(x.shape[-2:]))
        return x[:, 1]

    out = predict_large(model, np.full((1024, 1024, 3), 120, np.uint8), device="cpu", window=518)
    assert out.shape == (1024, 1024)
    assert sizes == [(518, 518)] * 9


@pytest.mark.parametrize("scale, seen", [(0.5, 154), (2.0, 602)])
def test_scale_resizes_the_input_only(scale, seen):
    sizes = []

    def model(x):
        sizes.append(x.shape[-1])
        return x[:, 1]

    out = predict_large(model, np.full((300, 300, 3), 120, np.uint8), device="cpu", scale=scale)
    assert out.shape == (300, 300)
    assert sizes == [seen]


@pytest.mark.parametrize("shape", [(100, 60), (70, 70), (300, 90)])
def test_fixed_size_onnx_model(tmp_path, shape):
    path = tmp_path / "green.onnx"
    inp = helper.make_tensor_value_info("pixel_values", TensorProto.FLOAT, [1, 3, 140, 140])
    out = helper.make_tensor_value_info("height", TensorProto.FLOAT, [1, 140, 140])
    channel = helper.make_tensor("channel", TensorProto.INT64, [], [1])
    graph = helper.make_graph([helper.make_node("Gather", ["pixel_values", "channel"], ["height"], axis=1)],
                              "green", [inp], [out], [channel])
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)], ir_version=10), path)
    model = OnnxHeight(path)
    assert model.input_size == 140
    height = predict_large(model, np.full((*shape, 3), 120, np.uint8), device="cpu")
    assert height.shape == shape
    assert np.allclose(height, height[0, 0], atol=1e-3)


def test_raster_gsd(tmp_path):
    def write(name, **georef):
        with rasterio.open(tmp_path / name, "w", driver="GTiff", width=10, height=10, count=1, dtype="uint8", **georef) as dst:
            dst.write(np.zeros((1, 10, 10), np.uint8))
        return tmp_path / name

    assert raster_gsd(write("plain.tif")) is None
    assert raster_gsd(write("utm.tif", crs="EPSG:32643", transform=from_origin(5e5, 3e6, 0.8, 0.8))) == pytest.approx(0.8)
    deg = 1 / 111_320
    assert raster_gsd(write("wgs.tif", crs="EPSG:4326", transform=from_origin(77, 0, deg, deg))) == pytest.approx(1.0, rel=1e-3)
