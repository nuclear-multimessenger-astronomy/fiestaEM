from os.path import dirname, join
from pathlib import Path
import shutil

import numpy as np
import pytest
import jax
import jax.numpy as jnp


from fiesta.inference.prior import Uniform, Constraint, Normal, UniformSourceFrame, ConstrainedPrior, Sine

from fiesta.models import FluxSurrogate, CombinedModel
from fiesta.inference import EMLikelihood, FluxLikelihood, Fiesta
from fiesta.inference.injection import InjectionSurrogate
from fiesta.inference.systematic import process_file
from fiesta.utils import load_event_data

FILTERS_KN = ["besselli", "bessellv"]
FILTERS_GRB = ["besselli", "radio-3GHz"]

working_dir = Path(dirname(__file__))

def test_injection():

    model_afg = FluxSurrogate(name="pbag_gaussian_CVAE",
                          filters = FILTERS_GRB)
    
    model_kn = FluxSurrogate(name="Bu2026_MLP",
                         filters = FILTERS_KN)
    
    model = CombinedModel(models=[model_kn, model_afg],
                              sample_times=jnp.geomspace(0.3, 1000, 200))


    injection = InjectionSurrogate(model=model,
                                    filters=["besselli", "radio-3GHz"],
                                    trigger_time=69807,
                                    tmin=0.5,
                                    tmax=10,
                                    N_datapoints=20,
                                    error_budget=0.1,
                                    nondetections=True,
                                    detection_limit={"besselli": 25.0, "radio-3GHz": 26.0})
    
    injection.create_injection(dict(inclination_EM=np.pi/18,
                                    log10_E0=52.,
                                    thetaCore=5*np.pi/180,
                                    alphaWing=2.,
                                    log10_n0=-2.,
                                    p=2.15,
                                    log10_epsilon_e=-1,
                                    log10_epsilon_B=-3.,
                                    Gamma0=500.,
                                    log10_mej_dyn=-2.,
                                    v_ej_dyn = 0.2,
                                    Ye_dyn =0.2,
                                    log10_mej_wind=-1.5,
                                    v_ej_wind=0.08,
                                    Ye_wind=0.35,
                                    luminosity_distance=40.0,
                                    redshift=0.)
                                )
    
    injection.write_to_file(join(working_dir, "injection_tmp.dat"))
    Path(join(working_dir, "injection_tmp.dat")).unlink()
    Path(join(working_dir, "param_dict.dat")).unlink()


def test_systematic():
    data = load_event_data(join(working_dir, "injection_KN_GRB_afterglow.dat"))
        
    model = FluxSurrogate(name="pbag_gaussian_CVAE",
                         filters = FILTERS_GRB)

    likelihood = EMLikelihood(model,
                              data,
                              data_tmin=0.3,
                              data_tmax=10.,
                              trigger_time=69807,
                              fixed_params={})
    
    
    likelihood._setup_sys_uncertainty_fixed(1.0)

    likelihood._setup_sys_uncertainty_free()


    sys_params_per_filter, time_nodes_per_filter, _ = process_file(join(working_dir, "test_systematics.yaml"), FILTERS_GRB)
    likelihood._setup_sys_uncertainty_from_file(sys_params_per_filter, time_nodes_per_filter)


#################
# test sampling #
#################

def run_sampler_in_clean_cwd(fiesta, tmp_path, monkeypatch):
    """
    Run the sampler in-process (the settings in the tests are small enough) and check its output.
    The working directory is an empty folder, to check that nothing is written outside ``fiesta.outdir``.
    """
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    monkeypatch.chdir(cwd)

    fiesta.sample(jax.random.key(0))

    samples = fiesta.posterior_samples
    for name in fiesta.prior.naming:
        assert name in samples
        assert np.all(np.isfinite(np.asarray(samples[name])))
    assert np.any(np.isfinite(np.asarray(samples["log_likelihood"])))
    assert list(cwd.iterdir()) == [], f"Sampler wrote files outside outdir: {list(cwd.iterdir())}"


def setup_fiesta_sampling(sampler: str, bounded_priors: bool = False, outdir: str = "./outdir/", **kwargs):

    data = load_event_data(join(working_dir, "injection_KN_GRB_afterglow.dat"))
        
    model = FluxSurrogate(name="pbag_gaussian_CVAE",
                         filters = FILTERS_GRB)

    likelihood = EMLikelihood(model,
                              data,
                              data_tmin=0.3,
                              data_tmax=10.,
                              trigger_time=69807,
                              fixed_params={})
    
    #########
    # PRIOR #
    #########

    KN_prior = [
                Uniform(xmin=-4.0, xmax=-1.3, naming=["log10_mej_dyn"]),
                Uniform(xmin=0.12, xmax=0.35, naming=["v_ej_dyn"]),
                Uniform(xmin=0.15, xmax=0.35, naming=["Ye_dyn"]),
                Uniform(xmin=-4., xmax=-0.56, naming=["log10_mej_wind"]),
                Uniform(xmin=0.05, xmax=0.15, naming=["v_ej_wind"]),
                Uniform(xmin=0.2, xmax=0.4, naming=["Ye_wind"])
    ]
    
    GRB_prior = [
                 Uniform(xmin=47.0, xmax=57.0, naming=['log10_E0']), 
                 Uniform(xmin=0.01, xmax=np.pi/5, naming=['thetaCore']),
                 Uniform(xmin = 0.2, xmax=3.5, naming= ["alphaWing"]),
                 Constraint(xmin = 0, xmax=np.pi/2, naming = ["thetaWing"]),
                 Uniform(xmin=-6.0, xmax=2.0, naming=['log10_n0']),
                 Uniform(xmin=2.01, xmax=3.0, naming=['p']),
                 Uniform(xmin=-4.0, xmax=0.0, naming=['log10_epsilon_e']),
                 Uniform(xmin=-8.0, xmax=0.0, naming=['log10_epsilon_B']),
                 Uniform(xmin=100., xmax=1000., naming=['Gamma0']),
                 Constraint(xmin = 0., xmax=1., naming=["epsilon_tot"])
    ]

    # Some samplers (e.g. numpyro-svi) require fully bounded priors, so allow
    # swapping the unbounded Normal redshift prior for a bounded Uniform one.
    redshift_prior = (
        Uniform(xmin=0.005, xmax=0.015, naming=['redshift'])
        if bounded_priors
        else Normal(mu=0.0098, sigma=0.0008, naming=['redshift'])
    )
    obs_prior = [
        Sine(xmin=0.0, xmax=np.pi/2, naming=['inclination_EM']),
        UniformSourceFrame(dmin=10, dmax=100., naming=['luminosity_distance']),
        redshift_prior
    ]
    
    def conversion_function(sample):
        converted_sample = sample
        converted_sample["thetaWing"] = converted_sample["thetaCore"] * converted_sample["alphaWing"]
        converted_sample["epsilon_tot"] = 10**(converted_sample["log10_epsilon_B"]) + 10**(converted_sample["log10_epsilon_e"]) 
        return converted_sample
    
    prior_list = [*GRB_prior,
                  *KN_prior,
                  *obs_prior]
    
    prior = ConstrainedPrior(prior_list, conversion_function)
    
    ################
    # LIKELIHOOD & #
    # SAMPLING     #
    ################
      
      
    detection_limit = None
    likelihood = EMLikelihood(model,
                              data,
                              data_tmin=0.3,
                              data_tmax=100.,
                              trigger_time=69807,
                              detection_limit = detection_limit,
                              fixed_params={})
    
    
    fiesta = Fiesta(likelihood,
                    prior,
                    outdir=outdir,
                    systematics_file=join(working_dir, "test_systematics.yaml"),
                    sampler=sampler,
                    **kwargs)

    return fiesta


def test_flowmc(tmp_path, monkeypatch):
    pytest.importorskip("flowMC", reason="flowMC is an optional dependency")

    fiesta = setup_fiesta_sampling("flowmc",
                                   outdir=str(tmp_path / "outdir"),
                                   n_chains=10,
                                   n_local_steps=2,
                                   n_global_steps=2,
                                   n_training_loops=2,
                                   n_production_loops=2,
                                   n_max_examples=2)

    run_sampler_in_clean_cwd(fiesta, tmp_path, monkeypatch)


def test_blackjax(tmp_path, monkeypatch):
    pytest.importorskip("blackjax", reason="blackjax is an optional dependency")

    fiesta = setup_fiesta_sampling("blackjax-smc",
                                   outdir=str(tmp_path / "outdir"),
                                   n_particles=10,
                                   num_mcmc_steps=2)

    run_sampler_in_clean_cwd(fiesta, tmp_path, monkeypatch)


def test_numpyro(tmp_path, monkeypatch):
    pytest.importorskip("numpyro", reason="numpyro is an optional dependency")

    fiesta = setup_fiesta_sampling("numpyro-svi",
                                   outdir=str(tmp_path / "outdir"),
                                   bounded_priors=True,
                                   num_iter=10,
                                   num_samples=10)

    run_sampler_in_clean_cwd(fiesta, tmp_path, monkeypatch)