import numpy as np
import pytest
import torch

from gendynamics._noise import _elliptical_mixture_transforms, _unbalanced_highdim_mixture_structure, sample_elliptical_alpha_stable_mixture
from gendynamics.datasets import fetch_synthetic_data


@pytest.mark.parametrize("dim", (10, 100, 200))
def test_component_axes_have_fixed_ratio_and_scatter_trace(dim):
    transforms = _elliptical_mixture_transforms(dim, 3, 10.0, 0, torch.device("cpu"), torch.float64)
    scales = torch.linalg.svdvals(transforms)
    torch.testing.assert_close(scales[:, 0] / scales[:, -1], torch.full((3,), 10.0, dtype=torch.float64))
    torch.testing.assert_close(scales.square().sum(dim=1), torch.full((3,), float(dim), dtype=torch.float64))
    scatter = transforms @ transforms.transpose(1, 2)
    assert not torch.allclose(scatter[0], scatter[1])


@pytest.mark.parametrize("alpha", (1.2, 1.8, 2.0))
def test_samples_match_the_elliptical_stable_mixture_characteristic_function(alpha):
    np.random.seed(10)
    torch.manual_seed(10)
    n, dim, n_modes = 40_000, 3, 4
    params = {"dim": dim, "n_modes": n_modes, "rank": 2, "structure_seed": 7,
              "mean_scale": 2.0, "base_scale": 0.55, "axis_ratio": 10.0, "imbalance_tau": 1.2}
    samples = sample_elliptical_alpha_stable_mixture(n, alpha=alpha, dtype=torch.float64, **params)
    centers, _, _ = _unbalanced_highdim_mixture_structure(
        n_samples=1, dim=dim, n_modes=n_modes, rank=2, imbalance_tau=1.2, mean_scale=2.0,
        structure_seed=7, device=torch.device("cpu"), dtype=torch.float64,
    )
    transforms = _elliptical_mixture_transforms(dim, n_modes, 10.0, 7, torch.device("cpu"), torch.float64)
    frequencies = torch.tensor([[0.2, -0.1, 0.4], [0.5, 0.3, -0.2], [1.0, -0.2, 0.3]], dtype=torch.float64)
    weights = torch.arange(1, n_modes + 1, dtype=torch.float64).pow(-1.2)
    weights /= weights.sum()
    projected_scales = (0.55 * (frequencies @ transforms).norm(dim=-1)).pow(alpha)
    expected = (weights[:, None] * torch.exp(-projected_scales + 1j * (centers @ frequencies.T))).sum(dim=0)
    observed = torch.exp(1j * (samples @ frequencies.T)).mean(dim=0)
    torch.testing.assert_close(observed, expected, atol=0.015, rtol=0)


def test_dataset_loader_and_sampler_are_reproducible():
    kwargs = {"n_samples": 40, "dim": 10, "alpha": 1.2, "axis_ratio": 10.0,
              "val_size": 0.2, "test_size": 0.2, "random_state": 4, "dtype": torch.float64}
    np.random.seed(4)
    torch.manual_seed(4)
    first = fetch_synthetic_data("elliptical_alpha_stable_mixture", **kwargs)
    np.random.seed(4)
    torch.manual_seed(4)
    second = fetch_synthetic_data("elliptical_alpha_stable_mixture", **kwargs)
    assert [tuple(x.shape) for x in first] == [(24, 10), (8, 10), (8, 10)]
    for a, b in zip(first, second, strict=True):
        assert a.dtype == torch.float64 and torch.isfinite(a).all()
        torch.testing.assert_close(a, b, atol=0, rtol=0)


@pytest.mark.parametrize("options", ({"axis_ratio": 0.5}, {"axis_ratio": float("inf")}, {"alpha": 0},
                                     {"alpha": 2.1}, {"n_modes": 1}, {"base_scale": 0}, {"imbalance_tau": -1}))
def test_invalid_mixture_parameters(options):
    with pytest.raises(ValueError):
        sample_elliptical_alpha_stable_mixture(8, dim=3, rank=2, **options)
