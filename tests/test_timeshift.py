"""Tests for the ``timeshift`` parameter, applied in the likelihood, and the model time consistency check."""

import numpy as np
import pytest
import jax
import jax.numpy as jnp

from fiesta.models.analytical_models import MetzgerModel
from fiesta.inference import EMLikelihood, Fiesta
from fiesta.inference.likelihood import apply_timeshift
from fiesta.inference.injection import InjectionSurrogate
from fiesta.inference.plot import LightcurvePlotter
from fiesta.inference.prior import Uniform, ConstrainedPrior

FILTERS = ["bessellb", "bessellr"]
TRIGGER_TIME = 60000.0
MODEL_TIMES = jnp.geomspace(0.1, 20.0, 100)  # source frame, days

INJECTION = dict(log10_mej=-1.5,
                 log10_vej=-0.7,
                 beta=3.0,
                 log10_kappa_r=0.5,
                 luminosity_distance=40.0,
                 redshift=0.0,
                 timeshift=-1.0)

FIXED_PARAMS = dict(luminosity_distance=40.0, redshift=0.0)


def _make_model():
    return MetzgerModel(filters=FILTERS, times=MODEL_TIMES)


def _make_data(seed: int = 0):
    """Mock observations of a timeshifted KN, plus upper limits before the onset."""
    np.random.seed(seed)
    injection = InjectionSurrogate(model=_make_model(),
                                   filters=FILTERS,
                                   trigger_time=TRIGGER_TIME,
                                   tmin=1.2,
                                   tmax=8.0,
                                   N_datapoints=16,
                                   error_budget=0.1)
    injection.create_injection(dict(INJECTION))
    data = injection.data

    # Pre-onset upper limits, taken before the trigger: the model starts at 0.1 - 1.0 = -0.9 days,
    # so the source is dark at -1.5 days.
    for filt in FILTERS:
        upper_limit = np.array([[TRIGGER_TIME - 1.5, 21.0, np.inf]])
        data[filt] = np.concatenate([upper_limit, data[filt]])
    return data


def _make_likelihood(data, trigger_time=TRIGGER_TIME, likelihood_cls=EMLikelihood):
    return likelihood_cls(_make_model(),
                          data,
                          trigger_time=trigger_time,
                          data_tmax=20.0,
                          fixed_params=FIXED_PARAMS)


def _make_prior(timeshift_range=(-2.0, 0.0)):
    return ConstrainedPrior([
        Uniform(xmin=-3.0, xmax=-1.0, naming=["log10_mej"]),
        Uniform(xmin=-1.5, xmax=-0.3, naming=["log10_vej"]),
        Uniform(xmin=1.0, xmax=5.0, naming=["beta"]),
        Uniform(xmin=-1.0, xmax=2.0, naming=["log10_kappa_r"]),
        Uniform(xmin=timeshift_range[0], xmax=timeshift_range[1], naming=["timeshift"]),
    ])


def test_apply_timeshift():
    times = jnp.linspace(0.0, 1.0, 5)
    assert jnp.allclose(apply_timeshift(times, {}), times)
    assert jnp.allclose(apply_timeshift(times, {"timeshift": 0.5}), times + 0.5)

    # batched, as returned by vpredict
    batch_times = jnp.tile(times, (3, 1))
    shifts = jnp.array([0.0, 1.0, 2.0])
    assert jnp.allclose(apply_timeshift(batch_times, {"timeshift": shifts}), batch_times + shifts[:, None])


def test_timeshift_equivalent_to_trigger_shift(likelihood_cls=EMLikelihood):
    """Sampling a timeshift dt must give the same likelihood as moving the trigger time by dt."""
    data = _make_data()
    params = {k: v for k, v in INJECTION.items() if k not in FIXED_PARAMS}

    dt = params.pop("timeshift")
    likelihood_shifted = _make_likelihood(data, likelihood_cls=likelihood_cls)
    likelihood_trigger = _make_likelihood(data, trigger_time=TRIGGER_TIME + dt, likelihood_cls=likelihood_cls)

    logl_shifted = likelihood_shifted({**params, "timeshift": dt})
    logl_trigger = likelihood_trigger(params)

    assert jnp.isfinite(logl_shifted)
    assert jnp.allclose(logl_shifted, logl_trigger, rtol=1e-5)


def test_pre_trigger_data_kept_by_default():
    """By default (data_tmin < 0), upper limits before the trigger time are kept for the inference."""
    likelihood = _make_likelihood(_make_data())
    for filt in FILTERS:
        assert jnp.any(likelihood.times_nondet[filt] < 0.0)
    assert likelihood.tmin == pytest.approx(-1.5)


def test_timeshift_likelihood_gradient():
    """Gradients wrt the timeshift stay finite, also with upper limits outside the model time range."""
    likelihood = _make_likelihood(_make_data())
    params = {k: jnp.asarray(v) for k, v in INJECTION.items() if k not in FIXED_PARAMS}

    grad = jax.grad(lambda p: likelihood(p))(params)
    assert all(jnp.isfinite(g) for g in grad.values())

    # pre-trigger upper limits penalize an early onset (with timeshift=-2 the model is bright at -1.5 days)
    logl_true = likelihood(params)
    logl_early = likelihood({**params, "timeshift": jnp.asarray(-2.0)})
    assert logl_early < logl_true


def test_model_time_consistency_check(tmp_path):
    pytest.importorskip("flowMC", reason="flowMC is an optional dependency")
    likelihood = _make_likelihood(_make_data())

    # model can start as late as 0.1 + 2.0 days, after the first detection at >= 1.2 days
    with pytest.raises(ValueError, match="First detection"):
        Fiesta(likelihood, _make_prior(timeshift_range=(0.0, 2.0)), outdir=str(tmp_path), sampler="flowmc")

    # model can end as early as 20 - 15 days, before the last detection at <= 8 days
    with pytest.raises(ValueError, match="Last detection"):
        Fiesta(likelihood, _make_prior(timeshift_range=(-15.0, 0.5)), outdir=str(tmp_path), sampler="flowmc")

    # a fixed timeshift is also taken into account
    likelihood_fixed = _make_likelihood(_make_data())
    likelihood_fixed.fixed_params = {**FIXED_PARAMS, "timeshift": 2.0}
    prior_no_timeshift = ConstrainedPrior([p for p in _make_prior().priors if p.naming != ["timeshift"]])
    with pytest.raises(ValueError, match="First detection"):
        Fiesta(likelihood_fixed, prior_no_timeshift, outdir=str(tmp_path), sampler="flowmc")


def test_timeshift_inference(tmp_path):
    """Small mock Bayesian inference run sampling the timeshift."""
    pytest.importorskip("flowMC", reason="flowMC is an optional dependency")

    likelihood = _make_likelihood(_make_data())
    prior = _make_prior()

    fiesta = Fiesta(likelihood,
                    prior,
                    outdir=str(tmp_path),
                    sampler="flowmc",
                    error_budget=0.1,
                    n_chains=10,
                    n_local_steps=5,
                    n_global_steps=5,
                    n_training_loops=2,
                    n_production_loops=2,
                    n_epochs=2,
                    n_max_examples=50)
    fiesta.sample(jax.random.key(0))

    samples = fiesta.posterior_samples
    assert "timeshift" in samples
    assert jnp.all(jnp.isfinite(samples["timeshift"]))
    assert jnp.all((samples["timeshift"] >= -2.0) & (samples["timeshift"] <= 0.0))
    assert jnp.any(jnp.isfinite(samples["log_likelihood"]))

    # best fit light curve is shifted consistently with the likelihood
    plotter = LightcurvePlotter(samples, fiesta.likelihood)
    plotter._get_best_fit_lc()
    t0 = plotter.best_fit_params["timeshift"]
    expected_times = np.asarray(MODEL_TIMES) + t0
    expected_times = expected_times[(expected_times >= plotter.tmin) & (expected_times <= plotter.tmax)]
    assert np.allclose(plotter.t_best_fit, expected_times, rtol=1e-5)
