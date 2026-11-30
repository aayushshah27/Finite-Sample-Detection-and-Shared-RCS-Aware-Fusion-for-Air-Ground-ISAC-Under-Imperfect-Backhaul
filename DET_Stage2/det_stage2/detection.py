"""Eq. (8) model: exact calibration, conditional/marginal laws, paper comparator."""
import numpy as np
from scipy.stats import chi2, ncx2, beta


def complex_normal(rng, shape):
    return (rng.normal(size=shape) + 1j*rng.normal(size=shape))/np.sqrt(2)


def energy(y, d, noise=1.):
    d = np.asarray(d)
    g = np.vdot(d, d).real
    if noise <= 0 or g <= 0:
        raise ValueError('Positive noise and nonzero signature required')
    return 2*np.abs(np.asarray(y) @ d.conj())**2/(noise*g)


def map_statistic(y, d, noise, prior_var):
    if prior_var <= 0:
        raise ValueError('Positive prior variance required')
    snr = prior_var*np.vdot(d,d).real/noise
    return snr/(1+snr)*energy(y,d,noise)


def threshold(pfa, snr=None):
    if not 0 < pfa < 1:
        raise ValueError('pfa must lie in (0,1)')
    return chi2.isf(pfa,2)*(1 if snr is None else snr/(1+snr))


def pd_exact(snr,pfa):
    """Same calibrated ROC for GLRT and scalar-prior MAPRT, Swerling-I average."""
    return np.asarray(pfa)**(1/(1+np.asarray(snr)))


def pd_paper(snr,pfa):
    """Paper Eq. (13)-(14), retained as a claim to compare, never ground truth."""
    return ncx2.sf(chi2.isf(pfa,2),2,2*(np.asarray(snr)+1))


def pd_conditional(snr_realization,pfa):
    return ncx2.sf(chi2.isf(pfa,2),2,2*np.asarray(snr_realization))


def binomial_interval(successes,n,confidence=.95):
    """Exact Clopper-Pearson interval, including zero observed events."""
    a=(1-confidence)/2
    return [0. if successes==0 else float(beta.ppf(a,successes,n-successes+1)),
            1. if successes==n else float(beta.ppf(1-a,successes+1,n-successes))]


def empirical_threshold(null_scores,pfa):
    """Order-statistic threshold. Held-out H0 trials must verify achieved PFA."""
    scores=np.sort(np.asarray(null_scores))
    k=int(np.ceil((len(scores)+1)*(1-pfa)))
    if k>len(scores):
        raise ValueError('Too few null calibration trials for requested pfa')
    return float(scores[k-1])


def finite_waveform_energy(rng,n,L,streams,snr,prior_ratio=1.,orthogonal=False):
    """Raw time-domain Eq.(6), waveform-conditioned whitened matched filter.

    A unit-norm transmit stream-weight vector v gives x=v^H S; target alpha
    is constant in time. The exact sufficient statistic uses realized x,
    rather than assuming S S^H/L=I at finite L. Independent trial waveforms.
    """
    if orthogonal and L<streams:
        raise ValueError('Orthogonal streams require L >= streams')
    if orthogonal:
        s=complex_normal(rng,(L,streams))
        q,_=np.linalg.qr(s)
        x=np.sqrt(L)*q[:,0]
        x=np.broadcast_to(x,(n,L))
    else:
        # For iid Gaussian S and deterministic unit v, v^H S is iid CN(0,1).
        # Generate this exact effective waveform without redundant streams.
        x=complex_normal(rng,(n,L))
    g=np.sum(np.abs(x)**2,axis=1)
    alpha=complex_normal(rng,n)*np.sqrt(snr/L)
    z=complex_normal(rng,(n,L))
    h0=2*np.abs(np.sum(x.conj()*z,axis=1))**2/g
    h1=2*np.abs(alpha*g+np.sum(x.conj()*z,axis=1))**2/g
    assumed_snr=prior_ratio*snr*g/L
    c=assumed_snr/(1+assumed_snr)
    return h0,h1,c,g
