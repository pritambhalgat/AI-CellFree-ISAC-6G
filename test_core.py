import numpy as np
from cellfree_isac.config import SimulationConfig
from cellfree_isac.topology import generate_topology
from cellfree_isac.channel import generate_channel, assign_pilots, estimate_channels_ls
from cellfree_isac.precoding import make_precoder
from cellfree_isac.resource_allocation import project_simplex
from cellfree_isac.sensing import simulate_ofdm_echo
from cellfree_isac.rl import train_q_learning

def test_config_and_channel():
    c = SimulationConfig()
    c.validate()
    aps, users = generate_topology(4, 8, seed=3)
    h, beta = generate_channel(aps, users, 8, 3.5e9, np.random.default_rng(4))
    assert h.shape == (32, 8)
    assert beta.shape == (4, 8)
    assert np.isfinite(h).all()

def test_pilot_reuse_and_ls_shape():
    assert np.array_equal(assign_pilots(8, 4), [0,1,2,3,0,1,2,3])
    h = np.ones((32,8), dtype=complex)
    hhat, pilots = estimate_channels_ls(h, 4, 10, np.random.default_rng(5))
    assert hhat.shape == h.shape
    assert len(pilots) == 8

def test_precoders_unit_norm():
    rng = np.random.default_rng(8)
    h = (rng.normal(size=(32,8))+1j*rng.normal(size=(32,8)))/np.sqrt(2)
    for method in ("mrt","zf","rzf"):
        w = make_precoder(h, method)
        assert np.allclose(np.linalg.norm(w, axis=0), 1.0, atol=1e-8)

def test_simplex_projection():
    p = project_simplex(np.array([-1.0, 0.3, 2.0]), 1.0)
    assert np.all(p >= 0)
    assert np.isclose(p.sum(), 1.0)

def test_sensing_and_rl_shapes():
    s = simulate_ofdm_echo()
    assert s["range_doppler_magnitude"].shape == (64,128)
    q, returns = train_q_learning(episodes=20, seed=1)
    assert q.shape == (3,3)
    assert returns.shape == (20,)
