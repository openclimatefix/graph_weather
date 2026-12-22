"""Regression tests for batching observation-to-H3 graphs."""

import pytest
import torch

from graph_weather.models import AssimilatorEncoder, Encoder


@pytest.mark.parametrize("encoder_type", [Encoder, AssimilatorEncoder])
def test_sparse_encoder_batch_matches_single_samples(encoder_type):
    """Unobserved H3 cells still occupy rows in each sample's node tensor."""
    torch.manual_seed(7)
    lat_lons = [(51.5, -0.1), (52.0, 0.5), (53.0, -1.0)]
    features = torch.randn(2, len(lat_lons), 2)
    kwargs = dict(
        resolution=0,
        input_dim=2,
        output_dim=8,
        output_edge_dim=8,
        hidden_dim_processor_node=8,
        hidden_dim_processor_edge=8,
    )
    if encoder_type is Encoder:
        encoder = Encoder(lat_lons, **kwargs)
        args = ()
        graph = encoder.graph
    else:
        encoder = AssimilatorEncoder(**kwargs)
        coords = torch.tensor([(lat, lon, 0.0) for lat, lon in lat_lons])
        args = (coords,)
        graph = encoder.create_input_graph(features, coords)

    assert graph.edge_index.max().item() + 1 < len(lat_lons) + len(encoder.base_h3_grid)
    encoder.eval()
    with torch.no_grad():
        batched = encoder(features, *args)[0]
        separate = torch.cat([encoder(sample.unsqueeze(0), *args)[0] for sample in features])

    torch.testing.assert_close(batched, separate)
