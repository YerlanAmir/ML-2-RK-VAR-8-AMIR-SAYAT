import numpy as np

from monitoring.drift import psi, psi_from_reference


def test_psi_zero_for_identical():
    assert psi([0.25] * 4, [0.25] * 4) < 1e-9


def test_psi_detects_shift():
    rng = np.random.default_rng(0)
    ref = rng.normal(0, 1, 5000)
    edges = np.quantile(ref, np.linspace(0, 1, 11))
    exp = np.histogram(ref, bins=edges)[0] / len(ref)
    ref_f = {"edges": edges.tolist(), "expected": exp.tolist()}
    assert psi_from_reference(ref_f, rng.normal(0, 1, 5000)) < 0.1
    assert psi_from_reference(ref_f, rng.normal(1.0, 1, 5000)) > 0.2
