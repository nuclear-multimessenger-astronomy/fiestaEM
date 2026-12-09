"""Tests for fiesta.filters.Filter."""

import pickle

import numpy as np
import pytest
import jax.numpy as jnp

from fiesta.filters import Filter


@pytest.mark.parametrize("name", ["bessellr", "radio-3GHz", "X-ray-0.3-10keV"])  # bandpass, monochromatic, integrated
def test_filter_is_picklable(name):
    """Filters (and with them models and likelihoods) must survive pickling, e.g. for multiprocessing with spawn/forkserver."""
    filt = Filter(name)
    restored = pickle.loads(pickle.dumps(filt))

    nus = jnp.geomspace(1e8, 1e19, 500)
    decline = jnp.array([1.0, 0.5, 0.1])  # three time points
    Fnu = 1e-3 * (nus[:, None] / 1e14) ** -0.7 * decline[None, :]  # mJy, shape (n_nus, n_times)
    mags = filt.get_mag(Fnu, nus)
    assert restored.filt_type == filt.filt_type
    assert mags.shape == (3,) and np.all(np.isfinite(mags))
    assert np.allclose(restored.get_mag(Fnu, nus), mags)
    assert np.allclose(restored.get_mags(Fnu[None], nus), filt.get_mags(Fnu[None], nus))
