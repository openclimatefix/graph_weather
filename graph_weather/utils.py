"""Shared utility functions for graph weather models."""

from typing import Callable, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import xarray as xr


def validate_lat_lons(lat_lons: Sequence[Tuple[float, float]]) -> None:
    """Validate a non-empty sequence of latitude and longitude pairs."""
    if not lat_lons:
        raise ValueError("lat_lons must not be empty.")
    for index, (lat, _lon) in enumerate(lat_lons):
        if not (-90.0 <= lat <= 90.0):
            raise ValueError(f"Coordinate {index}: latitude {lat} is outside [-90, 90].")


@torch.no_grad()
def rollout(
    step_fn: Callable[[torch.Tensor], torch.Tensor],
    initial_states: torch.Tensor,
    num_steps: int,
    aux: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Run a model autoregressively from each initial state.

    Args:
        step_fn: Maps features with shape (1, node, channel + aux_channel) to the next state with
            shape (1, node, channel). A model should be in eval mode.
        initial_states: States to start from, with shape (init_time, node, channel).
        num_steps: Number of model steps to run.
        aux: Inputs the model does not predict, such as solar radiation, with shape
            (init_time, step, node, aux_channel). Step 0 is valid at the init time.

    Returns:
        Predictions on the CPU with shape (init_time, lead_time, node, channel). The first lead
        time is one model step, the initial states are not included.

    Raises:
        ValueError: If the shapes do not match or num_steps is less than 1.
    """
    if num_steps < 1:
        raise ValueError(f"num_steps must be at least 1, got {num_steps}.")
    if initial_states.ndim != 3:
        raise ValueError(
            f"initial_states must have shape (init_time, node, channel), "
            f"got {tuple(initial_states.shape)}."
        )
    n_init, n_nodes, n_channels = initial_states.shape
    if aux is not None and (aux.ndim != 4 or aux.shape[:3] != (n_init, num_steps, n_nodes)):
        raise ValueError(
            f"aux must have shape (init_time, step, node, aux_channel) starting with "
            f"{(n_init, num_steps, n_nodes)}, got {tuple(aux.shape)}."
        )

    predictions = torch.empty((n_init, num_steps, n_nodes, n_channels), dtype=initial_states.dtype)
    # One init time per forward pass, batching them can change the result (#253)
    for init in range(n_init):
        state = initial_states[init : init + 1]
        for step in range(num_steps):
            features = state
            if aux is not None:
                features = torch.cat([state, aux[init : init + 1, step].to(state.device)], dim=-1)
            next_state = step_fn(features)
            if next_state.shape != state.shape:
                raise ValueError(
                    f"step_fn returned shape {tuple(next_state.shape)}, "
                    f"expected the state shape {tuple(state.shape)}."
                )
            state = next_state
            predictions[init, step] = state[0]
    return predictions


def to_ewb_dataset(
    predictions: Union[np.ndarray, torch.Tensor],
    lat_lons: Sequence[Tuple[float, float]],
    init_times: Sequence,
    lead_times: Sequence,
    variable_names: Sequence[str],
    mean: Optional[Sequence[float]] = None,
    std: Optional[Sequence[float]] = None,
) -> xr.Dataset:
    """Convert gridded model predictions into an ExtremeWeatherBench forecast dataset.

    Args:
        predictions: Predictions with shape (init_time, lead_time, node, channel).
        lat_lons: Latitude and longitude of each node. They must form a full regular grid,
            in any order.
        init_times: Initialization time of each forecast.
        lead_times: Lead times as timedeltas, not numbers.
        variable_names: Variable name for each channel.
        mean: Per-channel mean used to undo normalization, given together with std.
        std: Per-channel standard deviation used to undo normalization, given together with mean.

    Returns:
        Dataset with dims (init_time, lead_time, latitude, longitude) and longitudes in [0, 360).

    Raises:
        TypeError: If lead_times are numbers.
        ValueError: If the shapes do not match, only one of mean and std is given, or lat_lons
            is not a full regular grid.
    """
    validate_lat_lons(lat_lons)
    if isinstance(predictions, torch.Tensor):
        predictions = predictions.detach().cpu().numpy()
    if np.asarray(lead_times).dtype.kind in "biuf":
        raise TypeError(f"lead_times must be timedeltas, not numbers: {list(lead_times)}.")
    lead = np.asarray(lead_times, dtype="timedelta64[ns]")
    init = np.asarray(init_times, dtype="datetime64[ns]")

    expected = (len(init), len(lead), len(lat_lons), len(variable_names))
    if predictions.shape != expected:
        raise ValueError(
            f"predictions shape {predictions.shape} does not match "
            f"(init_time, lead_time, node, channel) = {expected}."
        )
    if (mean is None) != (std is None):
        raise ValueError("mean and std must be given together.")
    if mean is not None:
        predictions = predictions * np.asarray(std) + np.asarray(mean)

    lats = np.array([lat for lat, _ in lat_lons], dtype=float)
    lons = np.mod([lon for _, lon in lat_lons], 360.0)
    grid_lats, rows = np.unique(lats, return_inverse=True)
    grid_lons, cols = np.unique(lons, return_inverse=True)
    n_cells = len(np.unique(rows * len(grid_lons) + cols))
    if n_cells != len(lat_lons) or n_cells != len(grid_lats) * len(grid_lons):
        raise ValueError(
            f"lat_lons must be a full regular grid without duplicates, got {len(lat_lons)} "
            f"points on {len(grid_lats)} latitudes x {len(grid_lons)} longitudes."
        )

    grid = np.empty(
        (len(init), len(lead), len(grid_lats), len(grid_lons), len(variable_names)),
        dtype=predictions.dtype,
    )
    grid[:, :, rows, cols] = predictions
    dims = ("init_time", "lead_time", "latitude", "longitude")
    return xr.Dataset(
        {name: (dims, grid[..., i]) for i, name in enumerate(variable_names)},
        coords={
            "init_time": init,
            "lead_time": lead,
            "latitude": grid_lats,
            "longitude": grid_lons,
        },
    )
