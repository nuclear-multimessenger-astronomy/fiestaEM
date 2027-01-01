"""Point-source point-lens (PSPL) microlensing photometry models.

JAX ports of BAGLE's ``PSPL_Phot_noPar_Param1`` and ``PSPL_Phot_Par_Param1``
(Lu et al. 2025, https://github.com/MovingUniverseLab/BAGLE_Microlensing),
with the same parameters, sign conventions and Solar System barycentric frame,
so a posterior from fiestaEM can be compared with, or seeded from, a BAGLE fit.

Parameters (in ``x``):
    t0       -- MJD of closest lens-source approach seen from the Solar System
                barycenter.
    u0_amp   -- impact parameter in units of thetaE. Its sign is the sign of
                u0_E (Gould 2004); it only matters when parallax is on.
    tE       -- Einstein crossing time in days.
    piE_E    -- microlensing parallax, East component (parallax model only).
    piE_N    -- microlensing parallax, North component (parallax model only).
    b_sff_{filter}   -- source flux fraction f_S / (f_S + f_L + f_N).
    mag_src_{filter} -- unmagnified source magnitude.

``times`` are days relative to ``t_ref`` (MJD), the same convention as the
likelihood's ``trigger_time``, so pass ``t_ref=trigger_time``. EMLikelihood
interpolates the model onto the data epochs; passing the data epochs as
``times`` (see :func:`pspl_times`) makes that interpolation exact.

``t0`` is an absolute MJD, so under JAX's default float32 it is resolved to
~0.004 d. Enable ``jax_enable_x64`` for short events or precise comparisons.
"""

import numpy as np
import jax.numpy as jnp
from jaxtyping import Array

from fiesta.models.analytical_models.phenomenological_models import PhenomenologicalModel


def parallax_in_direction(
    raL: float,
    decL: float,
    mjd: np.ndarray,
    obsLocation: str = "earth",
    ephemeris: str = "de440s",
) -> np.ndarray:
    """Observer offset for parallax, shape ``(len(mjd), 2)`` as (East, North) in AU.

    Same as BAGLE's ``parallax.parallax_in_direction``: the negated barycentric
    observer position projected onto the East/North directions at (raL, decL).
    MJD is read on the TDB scale. ``obsLocation`` is a body known to astropy's
    ephemeris (e.g. "earth") or a JPL Horizons target id (e.g. a spacecraft),
    which needs astroquery (``pip install fiestaEM[microlensing]``). Runs in
    numpy/astropy, outside the jitted likelihood.
    """
    from astropy import units as u
    from astropy.coordinates import SkyCoord, get_body_barycentric, solar_system_ephemeris
    from astropy.time import Time

    mjd = np.atleast_1d(np.asarray(mjd, dtype=float))
    times = Time(mjd + 2400000.5, format="jd", scale="tdb")
    direction = SkyCoord(raL, decL, unit=(u.deg, u.deg)).cartesian.xyz.value

    north = np.array([0.0, 0.0, 1.0])
    east_proj = np.cross(north, direction)
    east_proj /= np.linalg.norm(east_proj)
    north_proj = np.cross(direction, east_proj)
    north_proj /= np.linalg.norm(north_proj)

    with solar_system_ephemeris.set(ephemeris):
        if obsLocation in solar_system_ephemeris.bodies:
            obs_pos = get_body_barycentric(obsLocation, times).xyz.to(u.au).value.T
        else:
            obs_pos = _horizons_barycentric_au(obsLocation, times)

    pos = -obs_pos
    return np.stack([pos @ east_proj, pos @ north_proj], axis=1)


def _horizons_barycentric_au(body: str, times) -> np.ndarray:
    """Barycentric ICRS position (AU) of a Horizons target at ``times``, from
    daily positions and velocities joined by a cubic Hermite spline."""
    from astropy import units as u
    from astroquery.jplhorizons import Horizons
    from scipy.interpolate import CubicHermiteSpline

    start = (times.min() - 1 * u.day).iso.split()[0]
    stop = (times.max() + 1 * u.day).iso.split()[0]
    # Equatorial plane, to match the ICRS East/North basis (Horizons defaults to ecliptic).
    vec = Horizons(
        id=body, location="@0", epochs={"start": start, "stop": stop, "step": "1d"}
    ).vectors(refplane="earth")
    pos = np.stack([vec[c].to(u.au).value for c in ("x", "y", "z")], axis=1)
    vel = np.stack([vec[c].to(u.au / u.day).value for c in ("vx", "vy", "vz")], axis=1)
    return CubicHermiteSpline(np.asarray(vec["datetime_jd"]), pos, vel)(times.jd)


def pspl_times(data: dict[str, np.ndarray], t_ref: float, dt: float | None = None) -> np.ndarray:
    """Model time grid relative to ``t_ref``: every data epoch, plus an optional
    regular grid of spacing ``dt`` days spanning the data (for plotting)."""
    epochs = np.concatenate([np.asarray(d)[:, 0] for d in data.values()]) - t_ref
    if dt is not None:
        epochs = np.concatenate([epochs, np.arange(epochs.min(), epochs.max() + dt, dt)])
    return np.unique(epochs)


def _magnification(u: Array) -> Array:
    return (u**2 + 2.0) / (u * jnp.sqrt(u**2 + 4.0))


class PSPL_Phot_noPar_Param1(PhenomenologicalModel):
    """PSPL photometry without parallax (BAGLE ``PSPL_Phot_noPar_Param1``).

    Without parallax the light curve depends only on |u0_amp|, and piE does not
    enter, so it is not a parameter here.

    Filters are free-form band labels: the model is achromatic, so no bandpass
    is needed and survey names such as "F146" or "ogle_I" work.
    """

    shape_parameter_names = ["t0", "u0_amp", "tE"]

    def __init__(self, filters, times=None, t_ref: float = 0.0, name: str | None = None):
        self.t_ref = float(t_ref)
        super().__init__(filters, None, name=name)
        self.times = np.linspace(0.0, 365.25, 3653) if times is None else times

    # Kept in float64 numpy so the absolute MJD (t_ref + times) used for parallax
    # is exact; predict() hands JAX a copy at the active precision.
    @property
    def times(self):
        return self._times

    @times.setter
    def times(self, value):
        self._times = None if value is None else np.asarray(value, dtype=float)
        if self._times is not None:
            self._on_times_changed()

    def _on_times_changed(self) -> None:
        """Hook for precomputing time-dependent inputs."""

    def add_filters(self, filters):
        if isinstance(filters, str):
            filters = [filters]
        for filt in filters:
            name = filt if isinstance(filt, str) else filt.name
            if name not in self.filters:
                self.filters.append(name)
        self._on_filters_changed()

    def _on_filters_changed(self):
        names = list(self.shape_parameter_names)
        for fname in self.filters:
            names += [f"b_sff_{fname}", f"mag_src_{fname}"]
        self.parameter_names = names

    def _tau(self, x: dict[str, Array], t_days: Array) -> Array:
        return (t_days - (x["t0"] - self.t_ref)) / x["tE"]

    def compute_u(self, x: dict[str, Array], t_days: Array) -> Array:
        """Lens-source separation in units of thetaE."""
        return jnp.sqrt(x["u0_amp"] ** 2 + self._tau(x, t_days) ** 2)

    def compute_shape(self, x: dict[str, Array], t_days: Array) -> Array:
        return _magnification(self.compute_u(x, t_days))

    # Not jitted on self: reassigning ``times`` must not reuse a stale trace.
    # The likelihood that calls this is jitted by the sampler.
    def predict(self, x: dict[str, Array]) -> tuple[Array, dict[str, Array]]:
        t_days = jnp.asarray(self._times)
        amp = self.compute_shape(x, t_days)
        mag_app = {}
        for fname in self.filters:
            b_sff = x[f"b_sff_{fname}"]
            # BAGLE: f = f_S * A + f_S * (1 - b_sff) / b_sff
            mag_app[fname] = x[f"mag_src_{fname}"] - 2.5 * jnp.log10(amp + (1.0 - b_sff) / b_sff)
        return t_days, mag_app


class PSPL_Phot_Par_Param1(PSPL_Phot_noPar_Param1):
    """PSPL photometry with annual parallax (BAGLE ``PSPL_Phot_Par_Param1``).

    The observer offset at ``t_ref + times`` is computed once with
    :func:`parallax_in_direction` whenever ``times`` is set, and enters the
    jitted likelihood as a constant.

    Args:
        raL, decL: lens position in degrees (J2000).
        obsLocation: observer, as in :func:`parallax_in_direction`.
        ephemeris: astropy solar-system ephemeris; "de440s" matches BAGLE 2.
    """

    shape_parameter_names = ["t0", "u0_amp", "tE", "piE_E", "piE_N"]

    def __init__(
        self,
        filters,
        raL: float,
        decL: float,
        times=None,
        t_ref: float = 0.0,
        obsLocation: str = "earth",
        ephemeris: str = "de440s",
        name: str | None = None,
    ):
        self.raL = float(raL)
        self.decL = float(decL)
        self.obsLocation = obsLocation
        self.ephemeris = ephemeris
        super().__init__(filters, times=times, t_ref=t_ref, name=name)

    def _on_times_changed(self) -> None:
        self.parallax_vec = parallax_in_direction(
            self.raL, self.decL, self.t_ref + self._times, self.obsLocation, self.ephemeris
        )

    def compute_u(self, x: dict[str, Array], t_days: Array) -> Array:
        tau = self._tau(x, t_days)
        piE = jnp.stack([x["piE_E"], x["piE_N"]])
        piE_sq = jnp.sum(piE**2)
        has_parallax = piE_sq > 0
        # At piE = 0 any direction gives the no-parallax curve; the inner where
        # keeps gradients finite there.
        piE_amp = jnp.sqrt(jnp.where(has_parallax, piE_sq, 1.0))
        thetaE_hat = jnp.where(has_parallax, piE / piE_amp, jnp.array([0.0, 1.0]))
        piE_amp = jnp.where(has_parallax, piE_amp, 0.0)

        # u0_hat is perpendicular to thetaE_hat, with u0_amp > 0 <=> u0_E > 0
        # (BAGLE's u0_hat_from_thetaE_hat).
        abs_E, abs_N = jnp.abs(thetaE_hat[0]), jnp.abs(thetaE_hat[1])
        same_sign = jnp.sign(thetaE_hat[0]) * jnp.sign(thetaE_hat[1]) > 0
        positive = x["u0_amp"] > 0
        u0_hat_E = jnp.where(positive, abs_N, -abs_N)
        u0_hat_N = jnp.where(positive == same_sign, -abs_E, abs_E)
        u0 = jnp.abs(x["u0_amp"]) * jnp.stack([u0_hat_E, u0_hat_N])

        u = u0[None, :] + tau[:, None] * thetaE_hat[None, :] - piE_amp * jnp.asarray(self.parallax_vec)
        return jnp.linalg.norm(u, axis=1)
