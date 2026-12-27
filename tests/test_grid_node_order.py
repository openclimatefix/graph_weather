import numpy as np
import pytest
import torch

from graph_weather.models.fgn import FunctionalGenerativeNetwork
from graph_weather.models.gencast import Denoiser
from graph_weather.models.genda.model import GenDA

GRID_LON = np.arange(0, 360, 15.0)
GRID_LAT = np.arange(-82.5, 90, 15.0)
SHAPE = (1, len(GRID_LON), len(GRID_LAT))

DENOISER_INPUTS = {"corrupted_targets": 2, "prev_inputs": 4}
CASES = {
    "fgn": (FunctionalGenerativeNetwork, {"noise_dimension": 8}, {"previous_weather_state": 2}),
    "gencast": (Denoiser, {}, DENOISER_INPUTS),
    "genda": (
        GenDA,
        {"conditioning_dim": 2},
        {**DENOISER_INPUTS, "sensor_mask": 1, "sensor_values": 1},
    ),
}


def degrees_from(lon, lat):
    """Great-circle distance from one point to every grid point, shape (lon, lat)."""
    lon1, lat1, lon2, lat2 = map(np.deg2rad, (lon, lat, GRID_LON[:, None], GRID_LAT[None, :]))
    cos = np.sin(lat1) * np.sin(lat2) + np.cos(lat1) * np.cos(lat2) * np.cos(lon2 - lon1)
    return np.rad2deg(np.arccos(np.clip(cos, -1, 1)))


@pytest.mark.parametrize("name", CASES)
def test_one_point_only_changes_the_output_near_it(name):
    model_class, extra_kwargs, channels = CASES[name]
    torch.manual_seed(0)
    model = model_class(
        grid_lon=GRID_LON,
        grid_lat=GRID_LAT,
        input_features_dim=2,
        output_features_dim=2,
        hidden_dims=[8, 8],
        num_blocks=1,
        num_heads=1,
        splits=3,
        num_hops=1,
        **extra_kwargs,
    ).eval()
    inputs = {key: torch.randn(*SHAPE, dim) for key, dim in channels.items()}

    def run(inputs):
        torch.manual_seed(1)
        noise = {} if name == "fgn" else {"noise_levels": torch.ones(1, 1)}
        with torch.no_grad():
            out = model(**inputs, **noise)
        return out[:, 0] if name == "fgn" else out

    before = run(inputs)
    for key in inputs:
        for i, j in ((3, 2), (10, 5), (20, 9)):
            changed_input = inputs[key].clone()
            changed_input[0, i, j] += 5
            after = run({**inputs, key: changed_input})
            changed = (after != before).any(dim=-1)[0].numpy()
            distance = degrees_from(GRID_LON[i], GRID_LAT[j])[changed].max()
            assert changed[i, j]
            assert (
                distance < 45
            ), f"{key} at one point changed the output {distance:.0f} degrees away"
