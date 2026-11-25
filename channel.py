import numpy as np
from .topology import distance_matrix

def large_scale_gain(distance_m, carrier_frequency_hz, pathloss_exponent=3.5):
    """Simplified 1 m free-space reference gain with distance power law."""
    c = 299_792_458.0
    wavelength = c / carrier_frequency_hz
    reference_gain = (wavelength / (4.0 * np.pi)) ** 2
    return reference_gain * np.asarray(distance_m) ** (-pathloss_exponent)

def generate_channel(aps, users, antennas_per_ap, carrier_frequency_hz, rng,
                     min_distance_m=10.0):
    d = distance_matrix(aps, users, min_distance_m)
    beta = large_scale_gain(d, carrier_frequency_hz)
    l, k = beta.shape
    h = np.zeros((l * antennas_per_ap, k), dtype=np.complex128)
    for a in range(l):
        sl = slice(a * antennas_per_ap, (a + 1) * antennas_per_ap)
        g = (rng.normal(size=(antennas_per_ap, k)) +
             1j * rng.normal(size=(antennas_per_ap, k))) / np.sqrt(2.0)
        h[sl, :] = g * np.sqrt(beta[a, :])[None, :]
    return h, beta

def assign_pilots(num_users, pilot_length):
    """Deterministic reuse: users separated by pilot_length share a pilot."""
    if pilot_length < 1:
        raise ValueError("pilot_length must be positive")
    return np.arange(num_users, dtype=int) % pilot_length

def estimate_channels_ls(h, pilot_length, pilot_snr_linear, rng):
    """Simplified matched-filter LS estimate with pilot reuse.

    h: (M,K). Users with the same pilot contaminate one another's estimate.
    This is an explicit pilot-reuse abstraction, not a full Bayesian MMSE estimator.
    """
    m, k = h.shape
    pilots = assign_pilots(k, pilot_length)
    hhat = np.zeros_like(h)
    noise_var = 1.0 / max(pilot_length * pilot_snr_linear, 1e-12)
    noise = np.sqrt(noise_var / 2.0) * (
        rng.normal(size=(m, pilot_length)) +
        1j * rng.normal(size=(m, pilot_length))
    )
    for t in range(pilot_length):
        users_t = np.where(pilots == t)[0]
        if users_t.size:
            # Pilot-matched observation contains the sum of channels using pilot t.
            obs = np.sum(h[:, users_t], axis=1) + noise[:, t]
            # LS-like estimate is contaminated by co-pilot channels.
            for k_idx in users_t:
                hhat[:, k_idx] = obs
    return hhat, pilots

def imperfect_csi_abstraction(h, error_variance, rng):
    """Optional controlled CSI error abstraction for sensitivity studies."""
    e = float(error_variance)
    if not 0 <= e < 1:
        raise ValueError("error_variance must be in [0,1)")
    z = (rng.normal(size=h.shape) + 1j*rng.normal(size=h.shape)) / np.sqrt(2)
    scale = np.sqrt(np.mean(np.abs(h)**2) + 1e-30)
    return np.sqrt(1-e)*h + np.sqrt(e)*scale*z
