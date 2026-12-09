import copy
import json
import os
import pickle
import time

import numpy as np
import matplotlib.pyplot as plt
import jax
import jax.numpy as jnp
from jaxtyping import Float, Array, PRNGKeyArray

from fiesta.conversions import mag_app_from_mag_abs
from fiesta.inference.prior import Prior
from fiesta.inference.likelihood import EMLikelihood
from fiesta.logging import logger
from fiesta.inference.plot import corner_plot, LightcurvePlotter
from fiesta.inference.systematic import setup_systematics_basic, setup_systematic_from_file


def get_parameter_range(prior: Prior,
                        fixed_params: dict[str, Float],
                        name: str,
                        default: float | None = None) -> tuple[float, float]:
    """
    Range of a parameter that is either sampled or fixed.

    For a sampled parameter with a bounded 1D prior (``xmin``/``xmax``, e.g. ``Uniform``), the exact prior bounds are used,
    as in ``nmma.em.utils.check_model_time_consistency``. For other priors (e.g. ``Normal``), the range is taken from 10,000 prior draws.
    A fixed parameter gives ``(value, value)``. Otherwise, ``(default, default)`` is returned if a default is given.

    Raises:
        ValueError: If the parameter is neither sampled nor fixed and no default is given.
    """
    if name in prior.naming:
        for sub_prior in getattr(prior, "priors", [prior]):
            if list(sub_prior.naming) == [name] and hasattr(sub_prior, "xmin") and hasattr(sub_prior, "xmax"):
                return float(sub_prior.xmin), float(sub_prior.xmax)
        prior_samples = prior.sample(jax.random.key(42), 10_000)
        return float(np.min(prior_samples[name])), float(np.max(prior_samples[name]))
    elif name in fixed_params:
        value = float(fixed_params[name])
        return value, value
    elif default is not None:
        return default, default
    raise ValueError(f"Parameter {name} not specified in prior or as fixed parameter.")


class Fiesta(object):
    """
    Master inference class for interfacing with the sampler.

    Args:
        "likelihood": "(EMLikelihood) likelihood object used for the inference",
        "prior": "(Prior) prior object used for the inference. It has to contain the parameters needed to evaluate likelihood.evaluate().",
        "outdir": (str) directory to which the output should be saved.
        "sampler": "(str) The sampler to use. Can be 'flowmc', 'blackjax-smc', or 'numpyro-svi'. Defaults to 'flowmc'.
        "error_budget": "(float) fixed systematic error to use in the inference in mag. Defaults to 0.3 but is ignored when systematics file is provided.",
        "systematics_file": "(str) path to the .yaml file that provides the setup for the systematic uncertainty parameters. Will overwrite error_budget.",
        "seed": "(int) Value of the random seed used.",
        **kwargs: Additional sampling parameters that are passed to the sampler.
    """
    
    likelihood: EMLikelihood
    prior: Prior

    def __init__(self, 
                 likelihood: EMLikelihood, 
                 prior: Prior,
                 outdir: str = "./outdir/",
                 sampler: str = 'flowmc',
                 error_budget: float = 0.3,
                 systematics_file: str | None = None,
                 seed: int = 42,
                 **kwargs):
               
        self.outdir = outdir
        os.makedirs(self.outdir, exist_ok=True)
      
        rng_key = jax.random.PRNGKey(seed)

        logger.info("Initializing Fast Inference of Electromagnetic Transients with JAX...")

        # setup the systematic uncertainty
        if systematics_file is not None:
            self.likelihood, self.prior = setup_systematic_from_file(likelihood, prior, systematics_file)
        else:
            self.likelihood, self.prior = setup_systematics_basic(likelihood, prior, error_budget)

        # check that the model can describe the data for all redshifts and timeshifts allowed by the prior
        self.check_model_time_consistency()

        # setup sampler
        match sampler:
            case "flowmc":
                try:
                    from fiesta.inference.samplers.flowmc import FlowMCSampler
                except ImportError as e:
                    raise ImportError(
                        "The 'flowmc' sampler requires the optional flowMC dependency. "
                        "Install it with `pip install fiestaEM[flowmc]` (or `pip install flowMC`)."
                    ) from e
                sampler_cls = FlowMCSampler
                # keep flowMC's checkpoints and JAX compilation cache inside fiesta's outdir
                kwargs.setdefault("outdir", self.outdir)
            case "blackjax-smc":
                from fiesta.inference.samplers.blackjax_smc import BlackJaxSMC
                sampler_cls = BlackJaxSMC
            case "numpyro-svi":
                from fiesta.inference.samplers.numpyro_svi import SVISampler
                sampler_cls = SVISampler
            case _:
                raise ValueError(
                    f"Unknown sampler '{sampler}'. "
                    "Supported samplers are 'flowmc', 'blackjax-smc', 'numpyro-svi'."
                )

        
        self.sampler = sampler_cls(self.likelihood,
                                   self.prior,
                                   rng_key,
                                   **kwargs)

        logger.info("Initializing Fast Inference of Electromagnetic Transients with JAX... DONE")

    def check_model_time_consistency(self):
        """
        Check that every detection falls inside the time window the model can describe,
        for any combination of ``redshift`` and ``timeshift`` allowed by the prior (or fixed parameters).
        Ported from ``nmma.em.utils.check_model_time_consistency``.

        The model time grid in observer frame is ``(1 + z) * t_source + timeshift``. Outside of it,
        the likelihood treats the source as not detectable (mag = inf), which is the physical expectation
        for non-detections before the onset or after the transient faded, so only detections are checked.
        This avoids silently extrapolating the model during sampling.

        Raises:
            ValueError: If a detection could fall outside the model time range.
        """
        det_times = [t for t in self.likelihood.times_det.values() if t.size > 0]
        min_datatime = float(np.min(np.concatenate(det_times)))
        max_datatime = float(np.max(np.concatenate(det_times)))

        zmin, zmax = get_parameter_range(self.prior, self.likelihood.fixed_params, "redshift")
        t0_min, t0_max = get_parameter_range(self.prior, self.likelihood.fixed_params, "timeshift", default=0.0)

        source_times = self.likelihood.model.times

        t_obs_start_max = (1. + zmax) * float(source_times.min()) + t0_max
        t_obs_end_min = (1. + zmin) * float(source_times.max()) + t0_min

        if min_datatime < t_obs_start_max:
            raise ValueError(f"First detection is at {min_datatime} days,"
                             f" but with your redshift and timeshift settings, the model time array in"
                             f" observer frame can start as late as {t_obs_start_max} days."
                             f" Please check your data time range (e.g. adjust ``data_tmin`` in the likelihood)"
                             f" or your redshift/timeshift priors.")

        if t_obs_end_min < max_datatime:
            raise ValueError(f"Last detection is at {max_datatime} days,"
                             f" but with your redshift and timeshift settings, the model time array in"
                             f" observer frame can end as early as {t_obs_end_min} days."
                             f" Please check your data time range (e.g. adjust ``data_tmax`` in the likelihood)"
                             f" or your redshift/timeshift priors.")

    def sample(self, key: PRNGKeyArray, **kwargs):
        """
        Starts the sampling algorithm from ``.sampler`` to obtain the posterior. 
        After running, the posterior samples are stored as a ``.posterior_samples`` attribute.

        Args:
            key (PRNGKeyArray): Random seed to start sampling.
            **kwargs: Sampler-specific arguments forwarded to ``.sampler.sample()``.
                For flowmc: ``initial_position`` (Array).
                Other samplers accept only ``key``.
        """
        
        logger.info("Starting sampling.")
        start_time = time.perf_counter()
        self.posterior_samples = self.sampler.sample(key, **kwargs)
        end_time = time.perf_counter()
        logger.info(f"Sampling finished. Sampling took {end_time-start_time:.2f} seconds.")

    def _check_sampled(self):
        """Raise if sample() has not been called yet."""
        if not hasattr(self, "posterior_samples"):
            raise RuntimeError(
                "No posterior samples available. Call .sample() before "
                "print_summary(), save_results(), or plot methods."
            )

    def print_summary(self,):
        """
        Prints the 68% confidence intervals of the posterior and 
        some additional sampler output to terminal.
        """
        self._check_sampled()
        self.sampler.print_summary()
        for key, value in self.posterior_samples.items():
            if key in ["log_prob", "log_likelihood"]:
                continue
            lower_lim, median, upper_lim = jnp.quantile(value, q=jnp.array([0.16, 0.5, 0.84]))
            print(f"{key}: {median:.3f} + {upper_lim-median:.3f} - {median-lower_lim:.3f}")      
    
    def save_results(self, bestfit_params: bool =True, sampler_extra_output: bool=False):
        """
        Saves the posterior samples to .npz files in ``outdir``.

        Args:
            bestfit_params (bool): Whether to print an extra .pkl file with the best fit parameters and light curves. Defaults to True.
            sampler_extra_output (bool): Whether to save additional sampler output to the outdir. Defaults to False.
        """
        self._check_sampled()
        self.sampler.save(sampler_extra_output, self.outdir)

        if bestfit_params:
            # - best fit params
            name = os.path.join(self.outdir, f'bestfit_params.pkl')
            logger.info(f"Saving best fit params to {name}.")

            lc_plotter = LightcurvePlotter(self.posterior_samples,
                                           self.likelihood)
            lc_plotter._get_best_fit_lc()
            chisq_dict = lc_plotter.get_chisquared(per_dof=True)

            with open(name, "wb") as f:
                pickle.dump({"bestfit_params": lc_plotter.best_fit_params,
                             "light_curves": {"times": lc_plotter.t_best_fit, **lc_plotter.best_fit_lc},
                             "chisq": chisq_dict}, f)


        name = os.path.join(self.outdir, f"posterior.npz")
        logger.info(f"Saving posterior samples to {name}.")
        jnp.savez(name, **self.posterior_samples)
            

    def plot_lightcurves(self):
        """Plot the data and the posterior lightcurves and the best fit lightcurve more visible on top."""
        self._check_sampled()
        lc_plotter = LightcurvePlotter(self.posterior_samples,
                                       self.likelihood)

        filters = self.likelihood.filters

        ### Plot the data
        height = len(filters) * 2.5
        fig, ax = plt.subplots(nrows = len(filters), ncols = 1, figsize = (8, height), squeeze=False)
        ax = ax[:, 0]  # always a 1D array of Axes, also for a single filter
        
        for cax, filt in zip(ax, filters):

            lc_plotter.plot_data(cax, filt, color="red")
            lc_plotter.plot_best_fit_lc(cax, filt, color="blue")
            lc_plotter.plot_sample_lc(cax, filt)
            
            # Make pretty
            cax.set_ylabel(filt)
            # Time axis: log scale from the first detection on. If there are data before the trigger
            # (e.g. pre-onset upper limits when sampling a negative timeshift), use a symlog axis that also shows them.
            first_det = np.maximum(self.likelihood.tmin_det, 1e-4)
            if self.likelihood.tmin < 0:
                cax.set_xscale("symlog", linthresh=10 ** np.floor(np.log10(first_det)))
                cax.set_xlim(left=1.5 * self.likelihood.tmin, right=2 * self.likelihood.tmax)
            else:
                cax.set_xscale("log")
                cax.set_xlim(left=0.5 * first_det, right=2 * self.likelihood.tmax)
            ymin = np.min(np.concatenate([lc_plotter.mag_det[filt], lc_plotter.mag_nondet[filt]])) - 2
            ymax = np.max(np.concatenate([lc_plotter.mag_det[filt], lc_plotter.mag_nondet[filt]])) + 2
            cax.set_ylim(ymax, ymin)
        
        ax[-1].set_xlabel("$t$ in days")
        
        # Save
        fig.savefig(os.path.join(self.outdir, "lightcurves.pdf"), bbox_inches = 'tight', dpi=250)
        return fig

    def plot_corner(self, truths: dict | None = None):
        self._check_sampled()
        fig, ax = corner_plot(self.posterior_samples,
                              self.prior.naming,
                              truths=truths)

        if fig is None:
            return

        fig.savefig(os.path.join(self.outdir, "corner.pdf"), dpi=250, bbox_inches='tight')


