import numpy as np

C0 = 299_792_458.0

def simulate_ofdm_echo(num_subcarriers=128, num_symbols=64,
                       subcarrier_spacing_hz=120e3, symbol_period_s=10e-6,
                       target_range_m=35.0, target_velocity_mps=8.0,
                       carrier_frequency_hz=3.5e9, snr_db=15.0, seed=42):
    """Synthetic single-target OFDM echo. Research abstraction only."""
    rng = np.random.default_rng(seed)
    k = np.arange(num_subcarriers)
    n = np.arange(num_symbols)
    tau = 2.0*target_range_m/C0
    fd = 2.0*target_velocity_mps*carrier_frequency_hz/C0
    phase_r = np.exp(-1j*2*np.pi*k*subcarrier_spacing_hz*tau)
    phase_d = np.exp(1j*2*np.pi*n*symbol_period_s*fd)
    clean = phase_d[:, None]*phase_r[None, :]
    noise_var = 10**(-snr_db/10)
    noise = np.sqrt(noise_var/2)*(rng.normal(size=clean.shape)+1j*rng.normal(size=clean.shape))
    rx = clean + noise
    win = np.hanning(num_symbols)[:, None]*np.hanning(num_subcarriers)[None, :]
    rd = np.fft.fftshift(np.fft.fft2(rx*win))
    return {"received": rx, "range_doppler_magnitude": np.abs(rd),
            "target_range_m": target_range_m, "target_velocity_mps": target_velocity_mps,
            "range_resolution_m": C0/(2*num_subcarriers*subcarrier_spacing_hz),
            "velocity_resolution_mps": C0/(2*carrier_frequency_hz*num_symbols*symbol_period_s)}

def sensing_resource_tradeoff(total_resource_units=100, sensing_fraction=0.2):
    if not 0 <= sensing_fraction <= 1:
        raise ValueError("sensing_fraction must be between 0 and 1")
    return {"communication_units": total_resource_units*(1-sensing_fraction),
            "sensing_units": total_resource_units*sensing_fraction}
