import argparse
import os

os.environ["JAX_ENABLE_X64"] = "1"
for key in ("OMP", "OPENBLAS", "MKL", "NUMEXPR", "NUMBA"):
    os.environ[key + "_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMBA_THREADING_LAYER"] = "workqueue"
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ["RELIC_SINGLE_HOST"] = "1"

DEFAULT_CFG = "config/HD209458b_ns.toml"
# DEFAULT_CFG = "config/HD209458b_mcmc.toml" # uncomment to use MCMC

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-c", "--config", default=DEFAULT_CFG)
    config = parser.parse_args().config

    from relic import Relic
    from relic.parallel import fit_white, run

    relic = Relic(config) # initialize the model with the input configuration

    state_vectors = [None] * len(relic.raw_data) # supply state vectors for each dataset if required
    relic.update_covariates(state_vectors)

    fit_white(relic) # fit the white light curve

    relic.run_test(3) # testing the likelihood function using 3 random samples

    sampler, results = run(relic) # run the retrieval

    print("Done!")
