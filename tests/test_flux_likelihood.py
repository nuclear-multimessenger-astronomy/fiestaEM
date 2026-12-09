"""Tests for FluxLikelihood and for plotting results obtained with it."""

import numpy as np
import pytest
import jax.numpy as jnp

from fiesta.models.analytical_models import MetzgerModel
from fiesta.inference import EMLikelihood, FluxLikelihood
from fiesta.inference.plot import LightcurvePlotter

FILTERS = ["bessellb", "bessellr"]
TRIGGER_TIME = 60000.0
ZERO_POINT = 16.4
ERROR_BUDGET = 0.05  # mJy for FluxLikelihood

PARAMS = dict(log10_mej=-1.5, log10_vej=-0.7, beta=3.0, log10_kappa_r=0.5)
FIXED_PARAMS = dict(luminosity_distance=40.0, redshift=0.0)


def _make_model():
    return MetzgerModel(filters=FILTERS, times=jnp.geomspace(0.1, 20.0, 200))


def _make_data():
    """Noise-free magnitudes of the model at a few times, plus one upper limit per filter."""
    times, mags = _make_model().predict({**PARAMS, **FIXED_PARAMS})
    t_obs = np.array([0.5, 1.0, 2.0, 4.0])
    data = {}
    for i, filt in enumerate(FILTERS):
        mag = np.interp(t_obs, np.asarray(times), np.asarray(mags[filt]))
        err = np.array([0.05, 0.1, 0.1, 0.2]) * (1 + i)
        det = np.stack([TRIGGER_TIME + t_obs, mag, err]).T
        upper_limit = np.array([[TRIGGER_TIME + 10.0, 21.5, np.inf]])
        data[filt] = np.concatenate([det, upper_limit])
    return data


def _make_flux_likelihood(data):
    return FluxLikelihood(_make_model(), data, trigger_time=TRIGGER_TIME,
                          error_budget=ERROR_BUDGET, fixed_params=FIXED_PARAMS, zero_point_mag=ZERO_POINT)


def test_flux_likelihood_data_conversion():
    """Magnitudes are converted to mJy fluxes, errors with linear error propagation, for detections and upper limits."""
    data = _make_data()
    likelihood = _make_flux_likelihood(data)

    for filt in FILTERS:
        det = data[filt][np.isfinite(data[filt][:, 2])]
        ul = data[filt][~np.isfinite(data[filt][:, 2])]
        expected_flux = 10 ** (-0.4 * (det[:, 1] - ZERO_POINT))
        expected_err = 0.4 * np.log(10) * expected_flux * det[:, 2]

        assert np.allclose(likelihood.datapoints_det[filt], expected_flux, rtol=1e-5)
        assert np.allclose(likelihood.datapoints_err[filt], expected_err, rtol=1e-5)
        assert np.allclose(likelihood.datapoints_nondet[filt], 10 ** (-0.4 * (ul[:, 1] - ZERO_POINT)), rtol=1e-5)
        # the default systematic uncertainty is set up in flux units, after the conversion
        assert np.allclose(likelihood.get_sigma({})[filt], np.sqrt(expected_err ** 2 + ERROR_BUDGET ** 2), rtol=1e-5)


def test_flux_likelihood_value():
    """The log-likelihood equals the Gaussian in flux space plus the upper-limit survival terms, computed independently."""
    from scipy.stats import norm

    data = _make_data()
    likelihood = _make_flux_likelihood(data)

    theta = {**PARAMS, "log10_mej": -1.6}
    times, mags = _make_model().predict({**theta, **FIXED_PARAMS})
    expected = 0.0
    for filt in FILTERS:
        det = data[filt][np.isfinite(data[filt][:, 2])]
        ul = data[filt][~np.isfinite(data[filt][:, 2])]
        flux_model = 10 ** (-0.4 * (np.interp(det[:, 0] - TRIGGER_TIME, np.asarray(times), np.asarray(mags[filt])) - ZERO_POINT))
        flux_data = 10 ** (-0.4 * (det[:, 1] - ZERO_POINT))
        sigma = np.sqrt((0.4 * np.log(10) * flux_data * det[:, 2]) ** 2 + ERROR_BUDGET ** 2)
        expected += np.sum(norm.logpdf(flux_data, loc=flux_model, scale=sigma))

        flux_model_ul = 10 ** (-0.4 * (np.interp(ul[:, 0] - TRIGGER_TIME, np.asarray(times), np.asarray(mags[filt])) - ZERO_POINT))
        flux_ul = 10 ** (-0.4 * (ul[:, 1] - ZERO_POINT))
        expected += np.sum(norm.logsf(flux_ul, loc=flux_model_ul, scale=ERROR_BUDGET))

    assert float(likelihood(theta)) == pytest.approx(expected, rel=1e-4)
    # noise-free data: the injected parameters fit better than perturbed ones
    assert likelihood(PARAMS) > likelihood(theta)


def test_lightcurve_plotter_with_flux_likelihood():
    """LightcurvePlotter converts the flux data of a FluxLikelihood back to the original magnitudes and errors."""
    data = _make_data()
    likelihood = _make_flux_likelihood(data)
    posterior = {**{k: np.array([v]) for k, v in PARAMS.items()}, "log_likelihood": np.array([0.0])}
    plotter = LightcurvePlotter(posterior, likelihood)

    for filt in FILTERS:
        det = data[filt][np.isfinite(data[filt][:, 2])]
        ul = data[filt][~np.isfinite(data[filt][:, 2])]
        assert np.allclose(plotter.mag_det[filt], det[:, 1], atol=1e-4)
        assert np.allclose(plotter.mag_err[filt], det[:, 2], rtol=1e-4)
        assert np.allclose(plotter.mag_nondet[filt], ul[:, 1], atol=1e-4)


def test_em_and_flux_likelihood_agree_on_best_fit():
    """On noise-free data, EMLikelihood and FluxLikelihood both prefer the injected mass over nearby values."""
    data = _make_data()
    em = EMLikelihood(_make_model(), data, trigger_time=TRIGGER_TIME, fixed_params=FIXED_PARAMS)
    flux = _make_flux_likelihood(data)
    grid = np.linspace(-1.7, -1.3, 41)
    best_em = grid[np.argmax([float(em({**PARAMS, "log10_mej": m})) for m in grid])]
    best_flux = grid[np.argmax([float(flux({**PARAMS, "log10_mej": m})) for m in grid])]
    assert best_em == pytest.approx(PARAMS["log10_mej"], abs=0.011)
    assert best_flux == pytest.approx(PARAMS["log10_mej"], abs=0.011)
