"""Tests for converting model predictions into an ExtremeWeatherBench dataset."""

import datetime

import numpy as np
import pytest
import torch

from graph_weather.utils import to_ewb_dataset

INIT_TIMES = [datetime.datetime(2021, 6, 20), datetime.datetime(2021, 6, 21)]
LEAD_TIMES = [datetime.timedelta(hours=6), datetime.timedelta(hours=12)]
LATS = [-10.0, 0.0, 10.0]
LONS = [0.0, 90.0, 180.0, 270.0]
NAMES = ["t2m", "msl"]


def lat_major_grid(lons=LONS):
    return [(lat, lon) for lat in LATS for lon in lons]


def make_predictions(n_nodes):
    shape = (len(INIT_TIMES), len(LEAD_TIMES), n_nodes, len(NAMES))
    return np.arange(np.prod(shape), dtype=np.float32).reshape(shape)


def test_lat_major_grid():
    """Each node of a lat-major grid lands on its own latitude and longitude."""
    lat_lons = lat_major_grid()
    predictions = make_predictions(len(lat_lons))

    ds = to_ewb_dataset(predictions, lat_lons, INIT_TIMES, LEAD_TIMES, NAMES)

    assert dict(ds.sizes) == {"init_time": 2, "lead_time": 2, "latitude": 3, "longitude": 4}
    assert ds["init_time"].dtype == "datetime64[ns]"
    assert ds["lead_time"].dtype == "timedelta64[ns]"
    for node, (lat, lon) in enumerate(lat_lons):
        point = ds["msl"].isel(init_time=1, lead_time=0).sel(latitude=lat, longitude=lon)
        assert point.item() == predictions[1, 0, node, 1]


def test_node_order_does_not_matter():
    """Shuffled node order gives the same dataset."""
    lat_lons = lat_major_grid()
    predictions = make_predictions(len(lat_lons))
    order = np.random.default_rng(0).permutation(len(lat_lons))

    ds = to_ewb_dataset(predictions, lat_lons, INIT_TIMES, LEAD_TIMES, NAMES)
    shuffled = to_ewb_dataset(
        predictions[:, :, order], [lat_lons[i] for i in order], INIT_TIMES, LEAD_TIMES, NAMES
    )

    assert shuffled.identical(ds)


def test_longitudes_wrapped_to_0_360():
    """Longitudes in [-180, 180) are wrapped to [0, 360) and keep their values."""
    lat_lons = lat_major_grid(lons=[-90.0, 0.0, 90.0, 180.0])
    predictions = make_predictions(len(lat_lons))

    ds = to_ewb_dataset(predictions, lat_lons, INIT_TIMES, LEAD_TIMES, NAMES)

    np.testing.assert_array_equal(ds["longitude"], [0.0, 90.0, 180.0, 270.0])
    west = lat_lons.index((0.0, -90.0))
    point = ds["t2m"].isel(init_time=0, lead_time=0).sel(latitude=0.0, longitude=270.0)
    assert point.item() == predictions[0, 0, west, 0]


def test_scattered_points_raise():
    """Points that do not form a full grid raise a ValueError."""
    lat_lons = [(0.0, 0.0), (10.0, 90.0), (-10.0, 180.0)]

    with pytest.raises(ValueError, match="full regular grid"):
        to_ewb_dataset(make_predictions(3), lat_lons, INIT_TIMES, LEAD_TIMES, NAMES)


def test_duplicate_after_wrapping_raises():
    """-180 and 180 are the same longitude, so they raise a ValueError."""
    lat_lons = [(0.0, -180.0), (0.0, 180.0)]

    with pytest.raises(ValueError, match="full regular grid"):
        to_ewb_dataset(make_predictions(2), lat_lons, INIT_TIMES, LEAD_TIMES, NAMES)


def test_integer_lead_times_raise():
    """Numbers as lead times raise a TypeError."""
    lat_lons = lat_major_grid()

    with pytest.raises(TypeError, match="lead_times"):
        to_ewb_dataset(make_predictions(len(lat_lons)), lat_lons, INIT_TIMES, [6, 12], NAMES)


def test_shape_mismatch_raises():
    """A channel count that does not match variable_names raises a ValueError."""
    lat_lons = lat_major_grid()

    with pytest.raises(ValueError, match="does not match"):
        to_ewb_dataset(make_predictions(len(lat_lons)), lat_lons, INIT_TIMES, LEAD_TIMES, ["t2m"])


def test_denormalization():
    """Mean and std undo the normalization per channel."""
    lat_lons = lat_major_grid()
    predictions = make_predictions(len(lat_lons))

    raw = to_ewb_dataset(predictions, lat_lons, INIT_TIMES, LEAD_TIMES, NAMES)
    ds = to_ewb_dataset(
        predictions, lat_lons, INIT_TIMES, LEAD_TIMES, NAMES, mean=[280.0, 1e5], std=[10.0, 1e3]
    )

    np.testing.assert_allclose(ds["t2m"], raw["t2m"] * 10.0 + 280.0)
    np.testing.assert_allclose(ds["msl"], raw["msl"] * 1e3 + 1e5)


def test_mean_without_std_raises():
    """Giving mean without std raises a ValueError."""
    lat_lons = lat_major_grid()

    with pytest.raises(ValueError, match="together"):
        to_ewb_dataset(
            make_predictions(len(lat_lons)), lat_lons, INIT_TIMES, LEAD_TIMES, NAMES, mean=[0, 0]
        )


def test_torch_tensor_with_grad():
    """A tensor that requires grad gives the same dataset as a numpy array."""
    lat_lons = lat_major_grid()
    predictions = make_predictions(len(lat_lons))
    tensor = torch.tensor(predictions, requires_grad=True)

    ds = to_ewb_dataset(tensor, lat_lons, INIT_TIMES, LEAD_TIMES, NAMES)

    assert ds.identical(to_ewb_dataset(predictions, lat_lons, INIT_TIMES, LEAD_TIMES, NAMES))
