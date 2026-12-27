"""Tests for the autoregressive rollout."""

import datetime

import pytest
import torch

from graph_weather import GraphWeatherForecaster
from graph_weather.utils import rollout, to_ewb_dataset

LAT_LONS = [(lat, lon) for lat in (40.0, 45.0, 50.0) for lon in (230.0, 235.0, 240.0, 245.0)]
N_INIT, N_STEPS, N_CHANNELS, N_AUX = 2, 3, 2, 1


def make_model():
    torch.manual_seed(0)
    return GraphWeatherForecaster(
        LAT_LONS,
        resolution=0,
        feature_dim=N_CHANNELS,
        aux_dim=N_AUX,
        node_dim=8,
        edge_dim=8,
        num_blocks=1,
        hidden_dim_processor_node=8,
        hidden_dim_processor_edge=8,
        hidden_dim_decoder=8,
    ).eval()


def make_inputs():
    states = torch.randn(N_INIT, len(LAT_LONS), N_CHANNELS)
    aux = torch.randn(N_INIT, N_STEPS, len(LAT_LONS), N_AUX)
    return states, aux


def test_each_step_starts_from_the_previous_output():
    """The first prediction is one step ahead and later ones build on it."""
    states, _ = make_inputs()

    predictions = rollout(lambda x: 2 * x, states, N_STEPS)

    assert predictions.shape == (N_INIT, N_STEPS, len(LAT_LONS), N_CHANNELS)
    for step in range(N_STEPS):
        torch.testing.assert_close(predictions[:, step], states * 2 ** (step + 1))


def test_aux_follows_init_time_and_step():
    """Each step gets the aux of its own init time and step."""
    states, aux = make_inputs()

    predictions = rollout(lambda x: x[..., :N_CHANNELS] + x[..., N_CHANNELS:], states, N_STEPS, aux)

    torch.testing.assert_close(predictions, states[:, None] + aux.cumsum(dim=1))


def test_matches_manual_forecaster_loop():
    """Several init times give the same result as running the model on each one alone."""
    model = make_model()
    states, aux = make_inputs()

    predictions = rollout(model, states, N_STEPS, aux)

    for init in range(N_INIT):
        state = states[init : init + 1]
        for step in range(N_STEPS):
            with torch.no_grad():
                state = model(torch.cat([state, aux[init : init + 1, step]], dim=-1))
            torch.testing.assert_close(predictions[init, step], state[0])


def test_no_gradients_are_tracked():
    """Predictions carry no graph and the caller's grad mode is unchanged."""
    states, aux = make_inputs()

    predictions = rollout(make_model(), states, N_STEPS, aux)

    assert not predictions.requires_grad
    assert torch.is_grad_enabled()


def test_output_goes_into_to_ewb_dataset():
    """Predictions fit to_ewb_dataset without reshaping."""
    states, aux = make_inputs()
    init_times = [datetime.datetime(2021, 6, 20), datetime.datetime(2021, 6, 21)]
    lead_times = [datetime.timedelta(hours=6 * (step + 1)) for step in range(N_STEPS)]

    predictions = rollout(make_model(), states, N_STEPS, aux)
    ds = to_ewb_dataset(predictions, LAT_LONS, init_times, lead_times, ["t2m", "msl"])

    assert dict(ds.sizes) == {"init_time": 2, "lead_time": 3, "latitude": 3, "longitude": 4}


def test_step_output_shape_mismatch_raises():
    """A step function that drops a channel raises a ValueError."""
    states, _ = make_inputs()

    with pytest.raises(ValueError, match=r"step_fn returned shape \(1, 12, 1\)"):
        rollout(lambda x: x[..., :1], states, N_STEPS)


def test_aux_shape_mismatch_raises():
    """Aux with too few steps raises a ValueError."""
    states, aux = make_inputs()

    with pytest.raises(ValueError, match=r"got \(2, 2, 12, 1\)"):
        rollout(make_model(), states, N_STEPS, aux[:, :-1])


def test_state_without_init_time_raises():
    """Initial states without an init_time dimension raise a ValueError."""
    states, _ = make_inputs()

    with pytest.raises(ValueError, match=r"got \(12, 2\)"):
        rollout(lambda x: x, states[0], N_STEPS)


def test_zero_steps_raises():
    """Zero steps raise a ValueError."""
    states, _ = make_inputs()

    with pytest.raises(ValueError, match="got 0"):
        rollout(lambda x: x, states, 0)
