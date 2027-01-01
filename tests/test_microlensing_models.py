"""Tests for the PSPL microlensing models, including agreement with BAGLE."""

import itertools
import os
import sys
import tempfile
import types

import numpy as np
import jax
import jax.numpy as jnp
import pytest
from astropy import units as u
from astropy.coordinates import get_body_barycentric_posvel, solar_system_ephemeris
from astropy.time import Time

from fiesta.inference.likelihood import EMLikelihood
from fiesta.models.analytical_models import PSPL_Phot_noPar_Param1, PSPL_Phot_Par_Param1
from fiesta.models.analytical_models.microlensing_models import parallax_in_direction, pspl_times

FILTERS = ["F146", "F087"]
BULGE = (268.5, -29.5)


@pytest.fixture(autouse=True)
def x64():
    enable_x64 = jax.enable_x64 if hasattr(jax, "enable_x64") else jax.experimental.enable_x64
    with enable_x64(True):
        yield


def _params(rng, u0_sign, piE_signs, with_parallax=True):
    x = {
        "t0": rng.uniform(60000.0, 61500.0),
        "u0_amp": u0_sign * rng.uniform(0.01, 1.2),
        "tE": 10 ** rng.uniform(0.0, 2.5),
    }
    if with_parallax:
        x["piE_E"] = piE_signs[0] * rng.uniform(0.02, 0.6)
        x["piE_N"] = piE_signs[1] * rng.uniform(0.02, 0.6)
    for f in FILTERS:
        x[f"b_sff_{f}"] = rng.uniform(0.1, 1.0)
        x[f"mag_src_{f}"] = rng.uniform(16.0, 23.0)
    return x


def _epochs(rng, x):
    t0, tE = x["t0"], x["tE"]
    return np.sort(np.concatenate([
        np.linspace(t0 - 3 * tE, t0 + 3 * tE, 400),
        rng.uniform(t0 - 400.0, t0 + 400.0, 200),
    ]))


def _data(model, x, t_ref, sigma=0.01, seed=0):
    rng = np.random.default_rng(seed)
    _, mags = model.predict(x)
    return {
        f: np.column_stack([t_ref + model.times, np.asarray(m) + sigma * rng.normal(size=m.size),
                            np.full(m.size, sigma)])
        for f, m in mags.items()
    }


# ---------------------------------------------------------------------------
# Agreement with BAGLE (needs BAGLE installed)
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def bagle():
    # BAGLE caches parallax vectors on disk at import; keep that out of the package.
    os.environ.setdefault("PARALLAX_CACHE_DIR", tempfile.mkdtemp(prefix="bagle_parallax_"))
    model = pytest.importorskip("bagle.model")
    parallax = pytest.importorskip("bagle.parallax")
    # BAGLE sets its ephemeris at import: DE440s in 2.x, DE430 in 1.x.
    return model, parallax, solar_system_ephemeris.get()


@pytest.mark.parametrize("radec", [BULGE, (80.9, -69.8), (12.3, 41.2)])
def test_parallax_matches_bagle(bagle, radec):
    _, bagle_parallax, ephemeris = bagle
    mjd = np.linspace(60000.0, 61000.0, 257)
    expected = bagle_parallax.parallax_in_direction(*radec, mjd)
    np.testing.assert_allclose(parallax_in_direction(*radec, mjd, ephemeris=ephemeris), expected, rtol=0, atol=1e-12)


@pytest.mark.parametrize("u0_sign,piE_signs", list(itertools.product((1, -1), itertools.product((1, -1), repeat=2))))
def test_par_model_matches_bagle(bagle, u0_sign, piE_signs):
    bagle_model, _, ephemeris = bagle
    rng = np.random.default_rng(abs(hash((u0_sign, piE_signs))) % 2**32)
    for _ in range(3):
        x = _params(rng, u0_sign, piE_signs)
        t_mjd = _epochs(rng, x)
        t_ref = float(t_mjd[0]) - 1.0
        model = PSPL_Phot_Par_Param1(FILTERS, *BULGE, times=t_mjd - t_ref, t_ref=t_ref,
                                     ephemeris=ephemeris)
        _, mags = model.predict(x)

        ref = bagle_model.PSPL_Phot_Par_Param1(
            x["t0"], x["u0_amp"], x["tE"], x["piE_E"], x["piE_N"],
            np.array([x[f"b_sff_{f}"] for f in FILTERS]),
            np.array([x[f"mag_src_{f}"] for f in FILTERS]),
            raL=BULGE[0], decL=BULGE[1],
        )
        for i, f in enumerate(FILTERS):
            np.testing.assert_allclose(np.asarray(mags[f]), ref.get_photometry(t_mjd, filt_idx=i), rtol=0, atol=1e-6)


def test_nopar_model_matches_bagle(bagle):
    bagle_model, _, _ = bagle
    rng = np.random.default_rng(1)
    for u0_sign in (1, -1, 1, -1, 1):
        x = _params(rng, u0_sign, (1, 1), with_parallax=False)
        t_mjd = _epochs(rng, x)
        t_ref = float(rng.uniform(59000.0, 62000.0))
        model = PSPL_Phot_noPar_Param1(FILTERS, times=t_mjd - t_ref, t_ref=t_ref)
        _, mags = model.predict(x)

        # piE only orients the (irrelevant) trajectory without parallax.
        ref = bagle_model.PSPL_Phot_noPar_Param1(
            x["t0"], x["u0_amp"], x["tE"], rng.normal(), rng.normal(),
            np.array([x[f"b_sff_{f}"] for f in FILTERS]),
            np.array([x[f"mag_src_{f}"] for f in FILTERS]),
        )
        for i, f in enumerate(FILTERS):
            np.testing.assert_allclose(np.asarray(mags[f]), ref.get_photometry(t_mjd, filt_idx=i), rtol=0, atol=1e-6)


# ---------------------------------------------------------------------------
# Model behaviour (no BAGLE needed)
# ---------------------------------------------------------------------------

def test_parameter_names():
    assert PSPL_Phot_noPar_Param1(["F146"]).parameter_names == ["t0", "u0_amp", "tE", "b_sff_F146", "mag_src_F146"]
    par = PSPL_Phot_Par_Param1(FILTERS, *BULGE, t_ref=60000.0, ephemeris="builtin")
    assert par.parameter_names == ["t0", "u0_amp", "tE", "piE_E", "piE_N",
                                   "b_sff_F146", "mag_src_F146", "b_sff_F087", "mag_src_F087"]


def test_baseline_and_peak():
    x = {"t0": 60100.0, "u0_amp": 0.1, "tE": 20.0, "b_sff_F146": 0.5, "mag_src_F146": 20.0}
    model = PSPL_Phot_noPar_Param1(["F146"], times=np.array([-5000.0, 100.0]), t_ref=60000.0)
    _, mags = model.predict(x)
    mag_base = 20.0 + 2.5 * np.log10(0.5)
    amp_peak = (0.1**2 + 2) / (0.1 * np.sqrt(0.1**2 + 4))
    np.testing.assert_allclose(mags["F146"], [mag_base, 20.0 - 2.5 * np.log10(amp_peak + 1.0)], atol=1e-9)


def test_u0_sign_only_matters_with_parallax():
    rng = np.random.default_rng(2)
    x = _params(rng, 1, (1, -1))
    t_ref = x["t0"] - 200.0
    times = np.linspace(0.0, 400.0, 801)
    x_neg = {**x, "u0_amp": -x["u0_amp"]}

    nopar = PSPL_Phot_noPar_Param1(FILTERS, times=times, t_ref=t_ref)
    np.testing.assert_allclose(nopar.predict(x)[1]["F146"], nopar.predict(x_neg)[1]["F146"], atol=1e-12)

    par = PSPL_Phot_Par_Param1(FILTERS, *BULGE, times=times, t_ref=t_ref, ephemeris="builtin")
    assert np.max(np.abs(par.predict(x)[1]["F146"] - par.predict(x_neg)[1]["F146"])) > 1e-3


def test_setting_times_updates_parallax():
    par = PSPL_Phot_Par_Param1(FILTERS, *BULGE, times=np.array([0.0, 10.0]), t_ref=60000.0, ephemeris="builtin")
    par.times = np.array([0.0, 50.0, 100.0])
    assert par.parallax_vec.shape == (3, 2)
    np.testing.assert_allclose(
        par.parallax_vec, parallax_in_direction(*BULGE, 60000.0 + par.times, ephemeris="builtin"))


def test_spacecraft_position_accurate_for_sparse_epochs(monkeypatch):
    """Widely spaced epochs must not degrade the interpolated observer position."""
    class EarthAsSpacecraft:
        def __init__(self, id, location, epochs):
            start, stop = Time(epochs["start"], scale="tdb"), Time(epochs["stop"], scale="tdb")
            step = float(epochs["step"].rstrip("d"))
            self.times = Time(np.arange(start.jd, stop.jd + step / 2, step), format="jd", scale="tdb")

        def vectors(self, refplane):
            assert refplane == "earth"
            with solar_system_ephemeris.set("builtin"):
                pos, vel = get_body_barycentric_posvel("earth", self.times)
            table = {"datetime_jd": self.times.jd}
            for c in "xyz":
                table[c] = getattr(pos, c).to(u.au)
                table[f"v{c}"] = getattr(vel, c).to(u.au / u.day)
            return table

    monkeypatch.setitem(sys.modules, "astroquery.jplhorizons", types.SimpleNamespace(Horizons=EarthAsSpacecraft))
    mjd = np.sort(np.random.default_rng(4).uniform(61000.0, 61365.0, 12))
    expected = parallax_in_direction(*BULGE, mjd, "earth", ephemeris="builtin")
    np.testing.assert_allclose(
        parallax_in_direction(*BULGE, mjd, "spacecraft", ephemeris="builtin"), expected, rtol=0, atol=1e-7)


def test_likelihood_exact_at_data_epochs():
    rng = np.random.default_rng(3)
    x = _params(rng, -1, (1, 1))
    t_ref = x["t0"] - 3 * x["tE"]
    sim = PSPL_Phot_Par_Param1(FILTERS, *BULGE, times=np.sort(rng.uniform(0.0, 6 * x["tE"], 150)),
                               t_ref=t_ref, ephemeris="builtin")
    data = _data(sim, x, t_ref)

    # A model on data epochs plus a plotting grid reproduces the epochs exactly.
    model = PSPL_Phot_Par_Param1(FILTERS, *BULGE, times=pspl_times(data, t_ref, dt=0.37),
                                 t_ref=t_ref, ephemeris="builtin")
    likelihood = EMLikelihood(model, data, trigger_time=t_ref, data_tmin=-1.0, data_tmax=1e4,
                              error_budget=0.0, fixed_params={"redshift": 0.0})
    _, mags = sim.predict(x)
    expected = sum(
        -0.5 * np.sum((data[f][:, 1] - mags[f]) ** 2 / 0.01**2) - 0.5 * mags[f].size * np.log(2 * np.pi * 0.01**2)
        for f in FILTERS
    )
    np.testing.assert_allclose(float(likelihood.evaluate(x)), expected, rtol=1e-10)

    grad = jax.grad(lambda p: likelihood.evaluate(p))({k: jnp.asarray(v) for k, v in x.items()})
    assert all(np.isfinite(float(g)) for g in grad.values())


def test_zero_parallax_matches_nopar():
    rng = np.random.default_rng(4)
    x = {**_params(rng, -1, (1, 1)), "piE_E": 0.0, "piE_N": 0.0}
    t_ref = x["t0"] - 100.0
    times = np.linspace(0.0, 200.0, 401)
    par = PSPL_Phot_Par_Param1(FILTERS, *BULGE, times=times, t_ref=t_ref, ephemeris="builtin")
    nopar = PSPL_Phot_noPar_Param1(FILTERS, times=times, t_ref=t_ref)
    for f in FILTERS:
        np.testing.assert_allclose(par.predict(x)[1][f], nopar.predict(x)[1][f], rtol=0, atol=1e-12)

    grad = jax.grad(lambda p: jnp.sum(par.predict(p)[1]["F146"]))({k: jnp.asarray(v) for k, v in x.items()})
    assert all(np.isfinite(float(g)) for g in grad.values())
