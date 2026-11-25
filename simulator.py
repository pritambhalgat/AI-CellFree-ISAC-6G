import numpy as np
from .topology import generate_topology
from .channel import generate_channel, estimate_channels_ls
from .precoding import make_precoder
from .resource_allocation import equal_power_allocation
from .metrics import downlink_sinr, summarize_metrics

def run_v1(config, precoder="mrt", seed=None):
    config.validate()
    seed = config.seed if seed is None else seed
    rng = np.random.default_rng(seed)
    aps, users = generate_topology(config.num_aps, config.num_users, config.area_side_m, seed)
    p = equal_power_allocation(config.num_users, config.total_tx_power_w)
    samples = []
    for _ in range(config.num_channel_realizations):
        h, _ = generate_channel(aps, users, config.antennas_per_ap,
                                config.carrier_frequency_hz, rng, config.min_distance_m)
        hhat, pilots = estimate_channels_ls(h, config.pilot_length,
                                            10**(config.pilot_snr_db/10), rng)
        w = make_precoder(hhat, precoder)
        samples.append(downlink_sinr(h, w, p, config.noise_power_w))
    mean_sinr = np.mean(samples, axis=0)
    return {"aps": aps, "users": users, "mean_sinr": mean_sinr, "pilots": pilots,
            "metrics": summarize_metrics(mean_sinr, config.bandwidth_hz)}
