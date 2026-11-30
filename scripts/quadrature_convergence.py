"""N_q convergence of the shared-RCS Gauss-Laguerre fusion likelihood.
Run from anywhere:  python scripts/quadrature_convergence.py   (needs numpy, scipy)"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "DET_Stage2"))
import numpy as np
from det_stage2.fusion import shared_rcs_joint_probs
snrs = [2.0, 1.5, 1.2, 1.0, 0.8, 0.6]; pfa = 0.01
for name, kw in (("ideal", dict(erasure=False)),
                 ("severe link", dict(bit_error=0.1, loss=0.2, mean_delay=0.05, deadline=0.05, erasure=True))):
    ref = shared_rcs_joint_probs(snrs, pfa, n_quad=96, **kw)[1]
    print(name, "| patterns:", len(ref), "| sum P(b|H1) at Nq=96:", round(float(ref.sum()), 12))
    for nq in (16, 32, 48, 64):
        p = shared_rcs_joint_probs(snrs, pfa, n_quad=nq, **kw)[1]
        print(f"  Nq={nq:<3d} max|dP|={np.abs(p-ref).max():.2e}  sum={p.sum():.12f}")
