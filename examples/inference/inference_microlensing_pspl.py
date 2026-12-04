"""PSPL + parallax fit of a BAGLE simulated bulge microlensing event.

Simulates an OGLE-like (daily, I band) plus HST-like (every 30 d after peak,
K band) light curve with BAGLE's ``fake_data_multiphot_parallax``, then samples
fiesta's port of BAGLE's ``PSPL_Phot_Par_Param1`` with blackjax-smc.

Bulge events carry a +/- u0 degeneracy: with parallax, u0 > 0 and u0 < 0 give
two nearly equivalent solutions. Each sign is sampled on its own and the two
modes are weighted by their SMC evidences. A single run over both signs adapts
one proposal covariance to both modes and mixes poorly within each, so its
posterior widths and mode weights are less reliable.

Needs BAGLE for the simulation:
    pip install git+https://github.com/MovingUniverseLab/BAGLE_Microlensing

Usage
-----
    python examples/inference/inference_microlensing_pspl.py [--outdir DIR] [--n-particles N]
"""

import argparse
import json
import os

import jax

# t0 is an absolute MJD; float32 would resolve it only to ~0.004 d.
jax.config.update("jax_enable_x64", True)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from fiesta.inference.fiesta import Fiesta
from fiesta.inference.likelihood import EMLikelihood
from fiesta.inference.prior import CompositePrior, Uniform
from fiesta.models.analytical_models import PSPL_Phot_Par_Param1
from fiesta.models.analytical_models.microlensing_models import pspl_times

# BAGLE's multiphot-parallax test event, with t0 moved into the simulated
# 2020-2026 seasons.
TRUTH = {
    "raL": 17.30 * 15.0,
    "decL": -29.0,
    "t0": 59400.0,
    "u0_amp": 0.5,
    "tE": 100.0,
    "piE_E": 0.1,
    "piE_N": -0.1,
    "b_sff_I": 0.8,
    "mag_src_I": 19.0,
    "b_sff_K": 1.0,
    "mag_src_K": 17.0,
}
FILTERS = ["I", "K"]
FIT_PARAMS = ["t0", "u0_amp", "tE", "piE_E", "piE_N"] + [f"{p}_{f}" for f in FILTERS for p in ("b_sff", "mag_src")]
MODES = {"u0>0": ("u0_pos", (0.0, 1.5), "C0"), "u0<0": ("u0_neg", (-1.5, 0.0), "C3")}


def simulate(outdir):
    """BAGLE fake data as fiesta's {filter: [[mjd, mag, mag_err], ...]}."""
    os.environ.setdefault("PARALLAX_CACHE_DIR", os.path.join(outdir, "bagle_parallax_cache"))
    from bagle import fake_data

    t = TRUTH
    raw, _, _ = fake_data.fake_data_multiphot_parallax(
        t["raL"], t["decL"], t["t0"], t["u0_amp"], t["tE"], t["piE_E"], t["piE_N"],
        t["b_sff_I"], t["mag_src_I"], t["b_sff_K"], t["mag_src_K"],
        outdir=outdir + "/",
    )
    plt.close("all")
    return {
        "I": np.column_stack([raw["t_phot1"], raw["mag1"], raw["mag_err1"]]),
        "K": np.column_stack([raw["t_phot2"], raw["mag2"], raw["mag_err2"]]),
    }


def build_prior(u0_range):
    ranges = {
        "t0": (59300.0, 59500.0),
        "u0_amp": u0_range,
        "tE": (10.0, 400.0),
        "piE_E": (-1.0, 1.0),
        "piE_N": (-1.0, 1.0),
        "b_sff_I": (0.05, 1.2),
        "mag_src_I": (16.0, 22.0),
        "b_sff_K": (0.05, 1.2),
        "mag_src_K": (14.0, 20.0),
    }
    return CompositePrior([Uniform(xmin=lo, xmax=hi, naming=[name]) for name, (lo, hi) in ranges.items()])


def run(likelihood, prior, outdir, n_particles, seed):
    # The default random_walk_sigma (0.05) moves particles ~0.05 posterior
    # widths per step: too little to mix the correlated u0-tE-b_sff blending
    # parameters, which leaves posteriors seed-dependent.
    fiesta = Fiesta(likelihood, prior, outdir=outdir, sampler="blackjax-smc", error_budget=0.0, seed=seed,
                    n_particles=n_particles, random_walk_sigma=0.5, num_mcmc_steps=40)
    fiesta.sample(jax.random.PRNGKey(seed))
    return fiesta


def plot_lightcurve(data, t_ref, best, outdir):
    """Data and the maximum-likelihood curve of each u0 mode, around the peak."""
    grid = PSPL_Phot_Par_Param1(FILTERS, TRUTH["raL"], TRUTH["decL"], times=pspl_times(data, t_ref, dt=0.5),
                                t_ref=t_ref)
    fig, axes = plt.subplots(2, 1, figsize=(8, 7), sharex=True)
    for ax, filt in zip(axes, FILTERS):
        d = data[filt]
        ax.errorbar(d[:, 0], d[:, 1], d[:, 2], fmt=".", color="0.5", ms=3, label="BAGLE fake data")
        for mode, x in best.items():
            t, mags = grid.predict(x)
            ax.plot(t_ref + np.asarray(t), mags[filt], color=MODES[mode][2], label=f"${mode.replace('u0', 'u_0')}$")
        ax.set_ylabel(f"{filt} [mag]")
        ax.invert_yaxis()
    axes[0].legend()
    axes[-1].set_xlim(TRUTH["t0"] - 3 * TRUTH["tE"], TRUTH["t0"] + 3 * TRUTH["tE"])
    axes[-1].set_xlabel("MJD")
    fig.savefig(os.path.join(outdir, "lightcurve.png"), dpi=150, bbox_inches="tight")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--outdir", default="./microlensing_pspl_results")
    parser.add_argument("--n-particles", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    data = simulate(args.outdir)
    t_ref = min(d[:, 0].min() for d in data.values()) - 1.0

    # Evaluating on the data epochs makes EMLikelihood's interpolation exact.
    model = PSPL_Phot_Par_Param1(FILTERS, TRUTH["raL"], TRUTH["decL"], times=pspl_times(data, t_ref), t_ref=t_ref)
    likelihood = EMLikelihood(model, data, trigger_time=t_ref, data_tmin=0.0, data_tmax=1e5,
                              error_budget=0.0, fixed_params={"redshift": 0.0})

    result, best = {"truth": TRUTH}, {}
    for mode, (subdir, u0_range, _) in MODES.items():
        fit = run(likelihood, build_prior(u0_range), os.path.join(args.outdir, subdir), args.n_particles, args.seed)
        fit.plot_corner(truths={k: TRUTH[k] for k in FIT_PARAMS})
        s = {k: np.asarray(v) for k, v in fit.posterior_samples.items()}
        i_best = int(np.argmax(s["log_likelihood"]))
        best[mode] = {k: float(s[k][i_best]) for k in FIT_PARAMS}
        result[mode] = {
            "logZ": fit.sampler.metadata["logZ"],
            "max_log_likelihood": float(s["log_likelihood"][i_best]),
            "posterior": {k: (float(np.median(s[k])), float(np.std(s[k]))) for k in FIT_PARAMS},
        }

    # Equal prior mass on each sign, so the mode weights are the evidence ratio.
    ln_b = result["u0>0"]["logZ"] - result["u0<0"]["logZ"]
    result["log_bayes_factor_pos_vs_neg"] = ln_b
    result["p_u0_positive"] = float(1.0 / (1.0 + np.exp(-ln_b)))

    plot_lightcurve(data, t_ref, best, args.outdir)
    with open(os.path.join(args.outdir, "summary.json"), "w") as f:
        json.dump(result, f, indent=2)

    print(f"\nln B(u0>0 : u0<0) = {ln_b:.2f}, P(u0>0) = {result['p_u0_positive']:.4f}")
    for mode in MODES:
        r = result[mode]
        print(f"\n{mode}: logZ = {r['logZ']:.2f}, max lnL = {r['max_log_likelihood']:.2f}")
        for k, (med, std) in r["posterior"].items():
            print(f"  {k:10s} {med:12.4f} +/- {std:8.4f}   (truth {TRUTH[k]})")


if __name__ == "__main__":
    main()
