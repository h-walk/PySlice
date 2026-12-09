"""Regression checks for the depth distribution of multislice potentials."""

import numpy as np

from pyslice.backend import NumpyBackend
from pyslice.multislice.multislice import Probe, Propagate
from pyslice.multislice.potentials import Potential


def test_multilayer_exit_wave_is_continuous_across_slice_boundary() -> None:
    """Shrinking an axial step across a midpoint shrinks the exit-wave change."""
    backend = NumpyBackend()
    xy = np.arange(24) * 0.2
    zs = np.arange(40) * 0.1
    probe = Probe(xy, xy, mrad=0, eV=100e3, backend=backend)

    changes = []
    for displacement in (1e-4, 1e-6):
        waves = []
        for z in (2.05 - displacement, 2.05 + displacement):
            potential = Potential(
                xy, xy, zs, [[2.0, 2.0, z]], ["C"],
                backend=backend, layers_per_atom=11,
            )
            waves.append(Propagate(probe, potential))
        changes.append(np.linalg.norm(waves[1] - waves[0]))

    assert changes[1] < changes[0] / 20


def test_multilayer_blend_preserves_projected_potential() -> None:
    """Redistributing potential along z preserves each transverse pixel's sum."""
    backend = NumpyBackend()
    xy = np.arange(24) * 0.2
    zs = np.arange(40) * 0.1
    positions = [[2.0, 2.0, 2.045], [2.4, 2.2, 0.03], [1.2, 1.2, 3.95]]
    atom_types = ["C", "C", "Si"]
    volumes = []
    for layers in (1, 11):
        potential = Potential(
            xy, xy, zs, positions, atom_types,
            backend=backend, layers_per_atom=layers,
        )
        potential.build()
        volumes.append(potential.to_numpy())

    np.testing.assert_allclose(volumes[1].sum(axis=2), volumes[0].sum(axis=2),
                               rtol=1e-12, atol=1e-10)
