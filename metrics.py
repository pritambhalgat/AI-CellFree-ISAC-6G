import numpy as np

def downlink_sinr(h, w, p, noise_power_w):
    effective = h.conj().T @ w
    gains = np.abs(effective)**2
    out = np.zeros(h.shape[1], dtype=float)
    for k in range(h.shape[1]):
        desired = p[k] * gains[k, k]
        interference = np.sum(p * gains[k, :]) - desired
        out[k] = desired / (interference + noise_power_w)
    return out

def spectral_efficiency(sinr):
    return np.log2(1.0 + np.maximum(sinr, 0.0))

def summarize_metrics(sinr, bandwidth_hz):
    se = spectral_efficiency(sinr)
    return {
        "mean_sinr_linear": float(np.mean(sinr)),
        "mean_sinr_db": float(10*np.log10(np.mean(sinr)+1e-30)),
        "sum_spectral_efficiency_bps_hz": float(np.sum(se)),
        "mean_spectral_efficiency_bps_hz": float(np.mean(se)),
        "sum_rate_mbps": float(np.sum(se)*bandwidth_hz/1e6)
    }
