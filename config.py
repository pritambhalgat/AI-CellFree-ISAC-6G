from dataclasses import dataclass
import math

@dataclass
class SimulationConfig:
    num_aps: int = 4
    antennas_per_ap: int = 8
    num_users: int = 8
    carrier_frequency_hz: float = 3.5e9
    bandwidth_hz: float = 20e6
    noise_figure_db: float = 7.0
    total_tx_power_w: float = 1.0
    area_side_m: float = 200.0
    min_distance_m: float = 10.0
    pilot_length: int = 4
    pilot_snr_db: float = 15.0
    num_channel_realizations: int = 100
    seed: int = 42

    @property
    def total_antennas(self):
        return self.num_aps * self.antennas_per_ap

    @property
    def noise_power_w(self):
        noise_dbm = -174.0 + 10.0 * math.log10(self.bandwidth_hz) + self.noise_figure_db
        return 10.0 ** ((noise_dbm - 30.0) / 10.0)

    def validate(self):
        if min(self.num_aps, self.antennas_per_ap, self.num_users) < 1:
            raise ValueError("AP, antenna and user counts must be positive.")
        if self.bandwidth_hz <= 0 or self.carrier_frequency_hz <= 0:
            raise ValueError("Frequency and bandwidth must be positive.")
        if self.pilot_length < 1:
            raise ValueError("Pilot length must be positive.")
        if self.num_channel_realizations < 1:
            raise ValueError("At least one channel realisation is required.")
