from dataclasses import dataclass

@dataclass
class SDRConfig:
    device_args: str = ""
    sample_rate_hz: float = 1e6
    center_frequency_hz: float = 3.5e9
    tx_gain_db: float = 0.0
    rx_gain_db: float = 0.0
    num_channels: int = 1

class SDRBackend:
    """Abstract interface only. No RF transmission is implemented here."""
    def connect(self, config: SDRConfig):
        raise NotImplementedError("Implement a device-specific backend after lab review.")

    def transmit(self, samples):
        raise NotImplementedError("RF transmission intentionally disabled in this scaffold.")

    def receive(self, num_samples: int):
        raise NotImplementedError("Implement a calibrated receiver backend.")

    def close(self):
        pass

def hardware_readiness_check(config: SDRConfig):
    warnings = []
    if config.sample_rate_hz <= 0:
        warnings.append("Sample rate must be positive.")
    if config.center_frequency_hz <= 0:
        warnings.append("Center frequency must be positive.")
    if config.tx_gain_db > 0:
        warnings.append("Confirm conducted/radiated power and legal limits before enabling TX.")
    warnings.append("Confirm Indian WPC/spectrum permissions, lab RF safety, attenuators, shielding and antenna isolation.")
    warnings.append("Calibrate clocks, LO offsets, IQ imbalance, gain, cables and antenna paths.")
    warnings.append("This repository contains no active SDR driver or RF transmit routine.")
    return warnings
