# checks for --noisevar-mode analytic:
#  1. noise-only maps (white + 1/ell at nside_sim, downgraded, + regularization noise) give chi2 = n^T NoiseVar^-1 n ~ 2 N_unmasked
#  2. condition number of S + NoiseVar for a few regularization noise levels (to pick REG_NOISE)
# usage: python check_noise_model.py [nsim]
import sys
import numpy as np
import healpy as hp
import sims

nsim = int(sys.argv[1]) if len(sys.argv) > 1 else 200
mask = sims.create_mask(sims.FILENAME, class_mask=True, nside=sims.nside_xqml)
ndof = 2 * np.count_nonzero(mask)
qu_only = np.array([[0.], [1.], [1.]])
rng_seed = 42

print(f"--- chi2 check, ndof = {ndof}, nsim = {nsim} (expect mean {ndof} +- {np.sqrt(2 * ndof / nsim):.1f})")
for noise, knee, alpha in [(10.0, 0.0, 0.0), (10.0, 10.0, 2.0), (10.0, 30.0, 1.0)]:
    sigma_reg = sims.noise_calcs(sims.REG_NOISE, sims.nside_xqml)[0]
    N = sims.noise_cov(mask, noise, knee, alpha, 9, sigma_reg)
    L = np.linalg.cholesky(N)
    np.random.seed(rng_seed)
    chi2 = []
    for _ in range(nsim):
        sig = sims.noise_calcs(noise, sims.nside_sim)[0]
        n = np.random.randn(3, hp.nside2npix(sims.nside_sim)) * sig * qu_only
        if knee > 0:
            n += sims.red_noise(noise, sims.nside_sim, knee, alpha)
        d = sims.downgrade(n, 9, sims.nside_xqml)
        d[1:] += sigma_reg * np.random.randn(2, d.shape[1])
        v = np.concatenate([d[1][mask], d[2][mask]])
        y = np.linalg.solve(L, v)
        chi2.append(y @ y)
    print(f"noise {noise} knee {knee} alpha {alpha}: mean chi2 {np.mean(chi2):.1f}  ({np.mean(chi2) / ndof:.4f} x ndof)")

print("--- condition number of S + NoiseVar (signal from xQML fiducial, white noise 0.1 uK-arcmin, the lowest level)")
for reg in [0.01, 0.03, 0.1, 0.3, 1.0]:
    sigma_reg = sims.noise_calcs(reg, sims.nside_xqml)[0]
    N = sims.noise_cov(mask, 0.1, 0.0, 0.0, 9, sigma_reg)
    esti, _ = sims.simulation_setup(0.1, mask, sims.nside_xqml, 9, NoiseVar=N)
    print(f"reg_noise {reg} uK-arcmin: cond(S + N) = {np.linalg.cond(esti.SA + N):.2e}")
