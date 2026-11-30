"""Reconcile the journal (JSAC 2026) Theorem 1 with the exact finite-sample MAPRT laws.
Run:  python theorem1_reconciliation.py        (needs numpy, scipy)
Three detection-probability laws at the same calibrated P_FA and SNR r = v*g/sigma^2:
  journal  : Eq. (31) with rho = 2(r+1)        -> ncx2.sf(chi2.isf(pfa,2), 2, 2(r+1))
  fixed    : non-fluctuating RCS, |alpha|^2 = v -> ncx2.sf(chi2.isf(pfa,2), 2, 2r)
  swerling : Swerling-I (alpha ~ CN(0,v))       -> pfa**(1/(1+r))
A Monte Carlo of the literal Eq. (19) statistic checks 'fixed' and 'swerling'."""
import numpy as np
from scipy.stats import chi2, ncx2
rng = np.random.default_rng(20261130)
def mc(r, pfa, fluct, N=16, n=100000, sig2=1.0):
    v = 2.0; g = r * sig2 / v
    d = rng.standard_normal(N) + 1j*rng.standard_normal(N); d *= np.sqrt(g/np.vdot(d, d).real)
    c = r/(1+r); tau = c*chi2.isf(pfa, 2)
    z = (rng.standard_normal((n, N)) + 1j*rng.standard_normal((n, N)))*np.sqrt(sig2/2)
    a = (rng.standard_normal(n)+1j*rng.standard_normal(n))*np.sqrt(v/2) if fluct else np.sqrt(v)*np.exp(1j*rng.uniform(0, 2*np.pi, n))
    y = z + a[:, None]*d[None, :]
    s = y @ d.conj()
    T = 2*np.abs(s)**2/(sig2*g + sig2**2/v)
    return (T > tau).mean()
print("pfa     r      journal   fixed-RCS  Swerling-I  | MC fixed  MC Swerling")
for pfa in (1e-2, 1e-5):
    for r in (0.1, 1, 6, 10, 30, 100):
        th = chi2.isf(pfa, 2)
        j = ncx2.sf(th, 2, 2*(r+1)); f = ncx2.sf(th, 2, 2*r); s = pfa**(1/(1+r))
        m = (f"{mc(r, pfa, False):.4f}   {mc(r, pfa, True):.4f}" if pfa == 1e-2 else "   -")
        print(f"{pfa:<7g} {r:<6g} {j:.4f}    {f:.4f}     {s:.4f}      | {m}")
