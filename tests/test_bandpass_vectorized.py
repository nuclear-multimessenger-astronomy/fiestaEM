"""Accuracy and gradient tests for vectorized AB magnitude conversions."""

import jax
import jax.numpy as jnp
import numpy as np

from fiesta.constants import h_erg_s
from fiesta.conversions import bandpass_AB_mag, integrated_AB_mag, mJys_to_mag_jnp, monochromatic_AB_mag

_enable_x64 = jax.enable_x64 if hasattr(jax, "enable_x64") else jax.experimental.enable_x64


def _ref_bandpass_AB_mag(flux, nus, nus_filt, trans_filt, ref_flux):
    mJys = jax.vmap(lambda col: jnp.interp(nus_filt, nus, col), in_axes=1, out_axes=1)(flux)
    integrand = mJys * trans_filt[:, None] / (h_erg_s * nus_filt[:, None])
    band_flux = jax.vmap(lambda col: jnp.trapezoid(y=col, x=nus_filt), in_axes=1)(integrand)
    return -2.5 * jnp.log10(band_flux) + 2.5 * jnp.log10(ref_flux)


def _ref_integrated_AB_mag(flux, nus, nus_filt, trans_filt):
    mJys = jax.vmap(lambda col: jnp.interp(nus_filt, nus, col), in_axes=1, out_axes=1)(flux)
    integrand = mJys * trans_filt[:, None]
    band_flux = jax.vmap(lambda col: jnp.trapezoid(y=col, x=nus_filt), in_axes=1)(integrand)
    return mJys_to_mag_jnp(band_flux / (nus_filt[-1] - nus_filt[0]))


def test_vectorized_ab_mag_matches_reference_values_and_grads():
    with _enable_x64(True):
        nus = jnp.geomspace(1e14, 1e15, 128, dtype=jnp.float64)
        times = jnp.linspace(0.2, 10.0, 24, dtype=jnp.float64)
        nus_filt = jnp.linspace(3.5e14, 6.5e14, 50, dtype=jnp.float64)
        trans_filt = jnp.exp(-0.5 * ((nus_filt - 5.0e14) / 0.5e14) ** 2)
        trans_filt = trans_filt.at[0].set(0.0).at[-1].set(0.0)
        ref_flux = float(3631000.0 * jnp.trapezoid(trans_filt / (h_erg_s * nus_filt), x=nus_filt))
        flux = 1e-2 * (nus[:, None] / 5e14) ** (-1.3) * jnp.exp(-times[None, :] / 3.0)

        m_bp = bandpass_AB_mag(flux, nus, nus_filt, trans_filt, ref_flux)
        m_bp_ref = _ref_bandpass_AB_mag(flux, nus, nus_filt, trans_filt, ref_flux)
        np.testing.assert_allclose(np.asarray(m_bp), np.asarray(m_bp_ref), atol=1e-12)

        m_int = integrated_AB_mag(flux, nus, nus_filt, trans_filt)
        m_int_ref = _ref_integrated_AB_mag(flux, nus, nus_filt, trans_filt)
        np.testing.assert_allclose(np.asarray(m_int), np.asarray(m_int_ref), atol=1e-12)

        nu_m = jnp.array([4.8e14], dtype=jnp.float64)
        tr_m = jnp.array([0.85], dtype=jnp.float64)
        m_mono = monochromatic_AB_mag(flux, nus, nu_m, tr_m, 3631000.0)
        m_mono_ref = mJys_to_mag_jnp(
            jax.vmap(lambda col: jnp.interp(nu_m, nus, col), in_axes=1, out_axes=1)(flux) * tr_m[:, None]
        )[0]
        np.testing.assert_allclose(np.asarray(m_mono), np.asarray(m_mono_ref), atol=1e-12)

        # Gradients wrt flux and redshift must be finite and match reference (including trans_filt==0 edges)
        g_bp = jax.grad(lambda f: jnp.sum(bandpass_AB_mag(f, nus, nus_filt, trans_filt, ref_flux)))(flux)
        g_bp_ref = jax.grad(lambda f: jnp.sum(_ref_bandpass_AB_mag(f, nus, nus_filt, trans_filt, ref_flux)))(flux)
        assert jnp.all(jnp.isfinite(g_bp))
        np.testing.assert_allclose(np.asarray(g_bp), np.asarray(g_bp_ref), rtol=1e-11, atol=1e-12)

        g_z = jax.grad(lambda z: jnp.sum(bandpass_AB_mag(flux * (1 + z), nus / (1 + z), nus_filt, trans_filt, ref_flux)))(
            jnp.float64(0.05)
        )
        g_z_ref = jax.grad(
            lambda z: jnp.sum(_ref_bandpass_AB_mag(flux * (1 + z), nus / (1 + z), nus_filt, trans_filt, ref_flux))
        )(jnp.float64(0.05))
        assert jnp.isfinite(g_z)
        np.testing.assert_allclose(float(g_z), float(g_z_ref), rtol=1e-10)
