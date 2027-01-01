import importlib.util
from pathlib import Path

import torch

# Load the loss module directly so this test does not import optional model dependencies.
_spec = importlib.util.spec_from_file_location(
    "graph_weather_losses",
    Path(__file__).resolve().parents[1] / "graph_weather" / "models" / "losses.py",
)
_losses = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_losses)
NormalizedMSELoss = _losses.NormalizedMSELoss


def loss(coords, values):
    pred = torch.tensor(values, dtype=torch.float32).reshape(1, -1, 1)
    criterion = NormalizedMSELoss(feature_variance=[1.0], lat_lons=coords)
    return criterion(pred, torch.zeros_like(pred)).item()


def test_latitude_weights_follow_node_order():
    expected = float(torch.cos(torch.tensor(60.0 * torch.pi / 180.0)) / 2)
    assert abs(loss([(60, 0), (0, 0)], [1, 0]) - expected) < 1e-6
    assert abs(loss([(0, 0), (60, 0)], [0, 1]) - expected) < 1e-6


def test_unequal_nodes_per_latitude():
    # Two nodes at the equator and one at 60 degrees, error only at 60 degrees.
    expected = float(torch.cos(torch.tensor(60.0 * torch.pi / 180.0)) / 3)
    assert abs(loss([(0, 0), (0, 180), (60, 0)], [0, 0, 1]) - expected) < 1e-6
