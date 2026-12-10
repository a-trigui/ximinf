from scipy import stats
import numpy as np
import skysurvey
import skysurvey_sniapop

import ximinf.cosmo_helper as ch
cosmo = ch.get_canonical("PlanckBAO18")
astropy_cosmo = ch.to_astropy(cosmo)

def uniform_distrib(xx, loc, scale):
    return xx, stats.uniform.pdf(xx, loc, scale)

def normal_distrib(xx, loc, scale):
    return xx, stats.norm.pdf(xx, loc, scale)

columns = ['magobs', 'magobs_err','x1', 'x1_err', 'c', 'c_err', 'z']

# Ginolin 2025b
params = {
    'mabs': -19.3,
    'alpha': -0.161,
    'beta': 3.05 ,
    'gamma': 0.143,
    'sigma_int': 0.0,
    'cut_loc_ZTF': 18.8,
    'cut_scale_ZTF': 4.5,
    'x1_ref': -0.5
}

types = {
    'mabs': 'uniform',
    'alpha': 'uniform',
    'beta': 'uniform',
}

z_max = 0.06

N = 10_000
N_test = 1000
n_realisations = 1
M = 1_000

survey_name = None

get_quality_mask = None

SIMULATION_MODEL = dict( redshift = {"kwargs": {"zmax":z_max}, "as":"z"},

                    x1 = {"func": uniform_distrib,
                        "kwargs": {"xx":"-3:3:0.001", "loc":-3 , "scale":6}
                         },

                      c = {"func": uniform_distrib,
                         "kwargs": {"xx":"-0.3:0.8:0.001", "loc":-0.3 , "scale":0.6}
                          },

                    magabs = {"func": skysurvey.target.snia.SNeIaMagnitude.tripp1998,
                              "kwargs": {"x1": "@x1", "c": "@c",
                                         "mabs":params['mabs'], 'alpha':params['alpha'], 'beta':params['beta'], 'sigmaint':params['sigma_int']}
                             },

                    magobs = {"func": "magabs_to_magobs", # str-> method of the class
                              "kwargs": {"z":"@z", "magabs":"@magabs"},
                             'cosmology': astropy_cosmo,
                             },
                        )

# Small gaussian noise
noise_model = {
    # SALT paramerers
    "x1": { "func": stats.norm.rvs,
            "kwargs": {"loc":0.1, "scale":0.005}
          },

    "c":
        { "func": stats.norm.rvs,
            "kwargs": {"loc":0.03, "scale":0.002}
          },

    # derived
    "magobs": { "func": stats.norm.rvs,
            "kwargs": {"loc":0.03 , "scale":0.002}
            },
}

prior_width = 10

s = np.sqrt(noise_model["magobs"]["kwargs"]["loc"]**2+params['alpha']**2*noise_model["x1"]["kwargs"]["loc"]**2+params['beta']**2*noise_model["c"]["kwargs"]["loc"]**2+params['sigma_int']**2)
sd_x1 = 6.0 / np.sqrt(12)    # x1 ~ U(-3, 3)
sd_c  = 0.6 / np.sqrt(12)    # c  ~ U(-0.3, 0.3)

sigma_mabs  = s / np.sqrt(M)
sigma_alpha = s / np.sqrt(M) / sd_x1
sigma_beta  = s / np.sqrt(M) / sd_c

ranges = {
    'mabs': np.array([params['mabs']-prior_width*sigma_mabs, params['mabs']+prior_width*sigma_mabs]),
    'alpha': np.array([params['alpha']-prior_width*sigma_alpha, params['alpha']+prior_width*sigma_alpha]),
    'beta': np.array([params['beta']-prior_width*sigma_beta, params['beta']+prior_width*sigma_beta]),
}
