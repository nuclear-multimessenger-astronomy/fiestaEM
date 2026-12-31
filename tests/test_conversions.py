"""Tests for magnitude conversion dtype safety across jax_enable_x64 contexts."""

import jax
import jax.numpy as jnp
import numpy as np

from fiesta.conversions import (
    apply_redshift,
    bandpass_AB_mag,
    integrated_AB_mag,
    mag_app_from_mag_abs,
    monochromatic_AB_mag,
)
from fiesta.filters import Filter

_enable_x64 = jax.enable_x64 if hasattr(jax, "enable_x64") else jax.experimental.enable_x64


def test_ab_mag_conversions_match_flux_dtype_when_x64_disabled():
    """Filter arrays created under x64=True must trace cleanly under enable_x64(False)."""
    with _enable_x64(True):
        nus_sed = jnp.geomspace(1e14, 1e15, 64, dtype=jnp.float64)
        times_sed = jnp.linspace(0.5, 5.0, 12, dtype=jnp.float64)
        nus_filt = jnp.linspace(4.0e14, 6.0e14, 32, dtype=jnp.float64)
        trans_filt = jnp.exp(-0.5 * ((nus_filt - 5.0e14) / 0.4e14) ** 2)
        filt = Filter(name="synthetic_band", nus=nus_filt, trans=trans_filt)
        flux_64 = (
            1e-2
            * (nus_sed[:, None] / 5e14) ** (-1.2)
            * jnp.exp(-times_sed[None, :] / 2.0)
        )
        t64, nu64, f64 = apply_redshift(flux_64, times_sed, nus_sed, jnp.float64(0.01))
        ref_bp = np.asarray(filt.get_mag(f64, nu64))
        ref_int = np.asarray(integrated_AB_mag(f64, nu64, filt.nus, filt.trans))
        nu_mono_64 = jnp.array([5.0e14], dtype=jnp.float64)
        tr_mono_64 = jnp.array([1.0], dtype=jnp.float64)
        d_l_64 = jnp.float64(40.0)
        ref_mono = np.asarray(monochromatic_AB_mag(f64, nu64, nu_mono_64, tr_mono_64, 3631000.0))
        ref_app = np.asarray(mag_app_from_mag_abs(jnp.asarray(ref_bp), d_l_64))

    with _enable_x64(False):
        flux_32 = jnp.asarray(np.asarray(flux_64), dtype=jnp.float32)

        @jax.jit
        def eval_all(fl):
            t32, nu32, f32 = apply_redshift(fl, times_sed, nus_sed, jnp.float32(0.01))
            m_bp = filt.get_mag(f32, nu32)
            m_int = integrated_AB_mag(f32, nu32, filt.nus, filt.trans)
            m_mono = monochromatic_AB_mag(f32, nu32, nu_mono_64, tr_mono_64, 3631000.0)
            m_app = mag_app_from_mag_abs(m_bp, d_l_64)
            return t32, m_bp, m_int, m_mono, m_app

        t32, m_bp, m_int, m_mono, m_app = eval_all(flux_32)
        assert t32.dtype == jnp.float32
        assert m_bp.dtype == jnp.float32
        assert m_int.dtype == jnp.float32
        assert m_mono.dtype == jnp.float32
        assert m_app.dtype == jnp.float32

    np.testing.assert_allclose(np.asarray(m_bp), ref_bp, atol=1e-4)
    np.testing.assert_allclose(np.asarray(m_int), ref_int, atol=1e-4)
    np.testing.assert_allclose(np.asarray(m_mono), ref_mono, atol=1e-4)
    np.testing.assert_allclose(np.asarray(m_app), ref_app, atol=1e-4)


def test_conversions_promote_integer_inputs_to_float():
    """Integer flux/magnitude inputs must promote to float rather than truncating fractional args."""
    mag_app = mag_app_from_mag_abs(jnp.array([-19], dtype=jnp.int32), 0.5)
    assert jnp.issubdtype(mag_app.dtype, jnp.floating)
    np.testing.assert_allclose(np.asarray(mag_app), np.array([-19.0 + 5.0 * np.log10(0.5e5)]), atol=1e-4)

    nus = jnp.geomspace(1e14, 1e15, 16)
    times = jnp.linspace(1.0, 5.0, 4)
    flux_int = jnp.ones((16, 4), dtype=jnp.int32)
    t_obs, nu_obs, f_obs = apply_redshift(flux_int, times, nus, 0.01)
    assert jnp.issubdtype(f_obs.dtype, jnp.floating)
    np.testing.assert_allclose(np.asarray(t_obs), np.asarray(times) * 1.01, rtol=1e-5)

    nus_filt = jnp.linspace(4e14, 6e14, 16)
    trans_filt = jnp.exp(-0.5 * ((nus_filt - 5e14) / 0.4e14) ** 2)
    filt = Filter(name="int_test_band", nus=nus_filt, trans=trans_filt)
    m_bp = filt.get_mag(f_obs, nu_obs)
    assert jnp.all(jnp.isfinite(m_bp))
