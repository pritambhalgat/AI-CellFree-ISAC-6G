import argparse, json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from .config import SimulationConfig
from .simulator import run_v1
from .sensing import simulate_ofdm_echo, sensing_resource_tradeoff
from .resource_allocation import projected_gradient_allocation, equal_power_allocation
from .rl import train_q_learning
from .hardware import SDRConfig, hardware_readiness_check

def _save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2))

def run_v1_cmd(args):
    cfg = SimulationConfig()
    out = Path("results/v1"); out.mkdir(parents=True, exist_ok=True)
    rows = {}
    for method in (["mrt", "zf", "rzf"] if args.compare else [args.precoder]):
        result = run_v1(cfg, method, args.seed)
        rows[method] = result["metrics"]
    _save_json(out/"precoder_metrics.json", {"config": cfg.__dict__, "results": rows})
    methods = list(rows)
    plt.figure()
    plt.bar(methods, [rows[m]["sum_spectral_efficiency_bps_hz"] for m in methods])
    plt.ylabel("Sum spectral efficiency (bit/s/Hz)")
    plt.title("V1 precoder comparison (same seed/config)")
    plt.tight_layout(); plt.savefig(out/"precoder_comparison.png", dpi=180); plt.close()
    print(json.dumps(rows, indent=2))

def run_v2_cmd(args):
    out = Path("results/v2"); out.mkdir(parents=True, exist_ok=True)
    s = simulate_ofdm_echo(seed=args.seed, snr_db=args.snr_db)
    plt.figure()
    plt.imshow(s["range_doppler_magnitude"], aspect="auto", origin="lower")
    plt.xlabel("Range FFT bin"); plt.ylabel("Doppler FFT bin")
    plt.title("V2 synthetic OFDM echo range-Doppler map")
    plt.colorbar(label="Magnitude"); plt.tight_layout()
    plt.savefig(out/"range_doppler.png", dpi=180); plt.close()
    trade = sensing_resource_tradeoff(100, args.sensing_fraction)
    _save_json(out/"sensing_summary.json", {
        "target_range_m": s["target_range_m"], "target_velocity_mps": s["target_velocity_mps"],
        "range_resolution_m": s["range_resolution_m"],
        "velocity_resolution_mps": s["velocity_resolution_mps"],
        "resource_split": trade,
        "note": "Synthetic echo model; not a calibrated shared-waveform ISAC transceiver."
    })
    print(json.dumps(trade, indent=2))

def run_v3_cmd(args):
    out = Path("results/v3"); out.mkdir(parents=True, exist_ok=True)
    gain = np.array([1.0, 0.8, 0.4, 0.2])
    p_eq = equal_power_allocation(len(gain), 1.0)
    p_pg = projected_gradient_allocation(gain, 1.0, 0.05)
    q, returns = train_q_learning(episodes=args.episodes, seed=args.seed)
    _save_json(out/"allocation_summary.json", {
        "gain_surrogate": gain.tolist(), "equal_power": p_eq.tolist(),
        "projected_gradient_power": p_pg.tolist(), "q_table": q.tolist(),
        "mean_last_100_episode_return": float(np.mean(returns[-100:])),
        "note": "Projected-gradient model is a single-user surrogate; Q-learning environment is pedagogical, not a validated wireless controller."
    })
    plt.figure(); plt.plot(returns)
    plt.xlabel("Episode"); plt.ylabel("Return"); plt.title("Toy Q-learning training return")
    plt.tight_layout(); plt.savefig(out/"q_learning_return.png", dpi=180); plt.close()
    print("V3 allocation and toy Q-learning demonstration complete.")

def run_v4_cmd(args):
    cfg = SDRConfig(center_frequency_hz=args.frequency_hz)
    warnings = hardware_readiness_check(cfg)
    print("V4 HARDWARE READINESS — NO RF TRANSMISSION")
    for item in warnings: print("- " + item)
    out = Path("results/v4")
    _save_json(out/"readiness.json", {"sdr_config": cfg.__dict__, "checklist": warnings,
                                      "status": "interface scaffold only; no hardware tested"})

def main():
    parser = argparse.ArgumentParser(prog="cellfree-isac")
    sub = parser.add_subparsers(dest="version", required=True)
    p1 = sub.add_parser("v1"); p1.add_argument("--precoder", choices=["mrt","zf","rzf"], default="mrt")
    p1.add_argument("--compare", action="store_true"); p1.add_argument("--seed", type=int, default=42)
    p1.set_defaults(func=run_v1_cmd)
    p2 = sub.add_parser("v2"); p2.add_argument("--seed", type=int, default=42)
    p2.add_argument("--snr-db", type=float, default=15.0); p2.add_argument("--sensing-fraction", type=float, default=0.2)
    p2.set_defaults(func=run_v2_cmd)
    p3 = sub.add_parser("v3"); p3.add_argument("--episodes", type=int, default=1500)
    p3.add_argument("--seed", type=int, default=0); p3.set_defaults(func=run_v3_cmd)
    p4 = sub.add_parser("v4"); p4.add_argument("--frequency-hz", type=float, default=3.5e9)
    p4.set_defaults(func=run_v4_cmd)
    args = parser.parse_args(); args.func(args)

if __name__ == "__main__":
    main()
