# AI-CellFree-ISAC-6G
**AI-Assisted Joint Communication, Integrated Sensing and Adaptive Resource Allocation for Distributed Cell-Free 6G Networks**

A staged, reproducible research platform spanning four software milestones:

- **V1 — Cell-Free Massive MIMO foundation:** topology, geometry-based channel, explicit pilot transmission, LS channel estimation, pilot reuse, MRT/ZF/RZF precoding, SINR and spectral-efficiency metrics.
- **V2 — Integrated sensing research model:** OFDM communication grid, target echo generation, range-Doppler processing, sensing metrics and joint resource-budget experiments.
- **V3 — Adaptive resource allocation:** constrained equal-power and projected-gradient baselines plus a Gymnasium-compatible-style lightweight environment and tabular Q-learning demonstration. (The environment is self-contained; no Gym dependency.)
- **V4 — Hardware-in-the-loop readiness:** SDR adapter interface, configuration, logging, safety checklist and experiment protocol. This is integration scaffolding, **not** proof of a working SDR testbed.

> **Legal/status statement:** The Indian registered design *DISTRIBUTED COMMUNICATIONS INTEGRATED DEVICE*, Design No. 510669-001, is distinct from this software research framework. The design certificate does not establish a technical patent for the algorithms or system model in this repository. This repository is a research implementation and development platform; no patentability, novelty, 3GPP compliance, hardware validation or performance superiority is asserted.

## Frozen baseline configuration (simulation assumptions)

| Parameter | Baseline |
|---|---:|
| APs | 4 |
| Antennas per AP | 8 |
| Total antennas | 32 |
| Single-antenna users | 8 |
| Carrier frequency | 3.5 GHz |
| Bandwidth | 20 MHz |
| Duplex assumption | TDD |
| Subcarrier spacing (sensing sandbox) | 120 kHz |
| OFDM sensing grid | 128 subcarriers × 64 symbols |
| CSI | Explicit orthogonal/reused pilots, LS estimator |
| Precoding | MRT, ZF, RZF |
| Resource allocation | Equal-power and projected-gradient baseline |
| AI demo | Tabular Q-learning on a discretised toy control environment |
| Language | Python 3.10+ |

These are chosen engineering research assumptions, not specifications stated in the registered design certificate. The 3.5 GHz radio simulation is not a sub-THz/7G implementation.

## Install

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
pytest -q
```

## Run milestones

```bash
# V1: channel estimation and Cell-Free Massive MIMO precoder baseline
python -m cellfree_isac.cli v1 --precoder mrt

# V2: OFDM target echo and range-Doppler sensing sandbox
python -m cellfree_isac.cli v2

# V3: resource allocation baselines and Q-learning demonstration
python -m cellfree_isac.cli v3

# V4: print hardware-in-the-loop readiness configuration (no RF transmission)
python -m cellfree_isac.cli v4
```

Results are saved under `results/`.

## Scientific modelling boundaries

1. V1 uses a geometry-based pathloss abstraction and correlated-by-pilot LS estimation. It is not a complete 3GPP TR 38.901 implementation.
2. The centralised precoder concatenates AP antennas. Per-AP power constraints, distributed fronthaul quantisation and scalable local processing remain extensions.
3. V2 provides an OFDM echo/range-Doppler research sandbox. A true shared-waveform ISAC transceiver needs waveform design, RF calibration, timing, leakage/clutter models and experimental validation.
4. V3's projected-gradient allocator is a baseline. The tabular Q-learning demo is deliberately small and does not establish state-of-the-art AI performance.
5. V4 contains an abstract SDR interface and test plan only. It does not transmit RF, control a USRP, or claim hardware results.
6. All numerical results must be generated locally, checked, and compared with published baselines before use in a paper or interview.

## Roadmap to a defensible research contribution

- Add 3GPP channel scenarios and spatial correlation.
- Validate pilot estimation and pilot contamination against analytical results.
- Add user-centric AP clustering and per-AP power constraints.
- Define one clear joint communication-sensing objective and constraints.
- Compare conventional optimisation with learning-based policies on matched seeds.
- Implement two-node SDR experiments only after IP review, lab safety and spectrum/regulatory checks.

## IP and publication caution

Before making this repository public, obtain advice from a qualified Indian IP professional about prior art, novelty, inventive step, ownership, inventorship, patent eligibility and disclosure timing. Keep potentially patentable enabling details private until that review is complete. Do not label the framework “patent pending” unless a separate technical patent application has actually been filed.
## Registered Design – Contributors and Proprietors

**Title:** Distributed Communications Integrated Device

**Registered Design No.:** 510669-001

**Registered Proprietors:**
- Mr. Pritam Bhalgat
- Dr. Pratibha Chavan

**Registration Date:** 24 July 2026

This repository documents the associated research and software development framework for AI-assisted joint communication, integrated sensing and adaptive resource allocation for distributed Cell-Free 6G networks.

The acknowledgement of registered proprietors does not imply that the registered design certificate itself grants patent protection over the software algorithms or research framework.
## Registered Design and Contributors

**Design Title:** Distributed Communications Integrated Device

**Indian Design Registration No.:** 510669-001

**Registered Proprietors:**

1. Mr. Pritam Bhalgat
2. Dr. Pratibha Chavan

**Research Framework:**

AI-Assisted Joint Communication, Integrated Sensing and Adaptive Resource Allocation for Distributed Cell-Free 6G Networks.

This GitHub repository documents the associated software development, mathematical modelling, simulation framework and future hardware proof-of-concept activities related to the research concept.

Both registered proprietors are acknowledged in connection with the registered design.
