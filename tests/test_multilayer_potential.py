"""Regression checks for the depth distribution of multislice potentials."""

import numpy as np
import pytest

from pyslice.backend import NumpyBackend
from pyslice.multislice.calculators import MultisliceCalculator
from pyslice.multislice.multislice import Probe, Propagate
from pyslice.multislice.potentials import Potential
from pyslice.multislice.trajectory import Trajectory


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


@pytest.fixture
def trajectory() -> Trajectory:
    """Return a one-frame trajectory with a carbon atom between slice centers."""
    positions = np.array([[[2.0, 2.0, 2.03]]])
    return Trajectory(
        atom_types=np.array(["C"]),
        positions=positions,
        velocities=np.zeros_like(positions),
        box_matrix=np.diag([4.8, 4.8, 4.0]),
        timestep=0.005,
    )


def test_wavefunction_cache_keys_use_effective_layer_count(
    trajectory: Trajectory, tmp_path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The same cache root reuses only the corresponding multilayer calculation."""
    monkeypatch.setenv("PYSLICE_BACKEND", "numpy")
    calculators = []
    for layers in (1, 10, 11):
        calc = MultisliceCalculator(force_cpu=True)
        calc.setup(
            trajectory, aperture=0, voltage_eV=100e3, sampling=0.2,
            slice_thickness=0.1, save_path=tmp_path, cache_potentials=True,
            layers_per_atom=layers,
        )
        calculators.append(calc)
    projected, even, odd = calculators

    assert projected.cache_key != even.cache_key == odd.cache_key
    projected_waves = projected.run().array
    even_waves = even.run().array
    assert not np.allclose(projected_waves, even_waves)
    np.testing.assert_array_equal(odd.run().array, even_waves)


def test_direct_potential_cache_partitions_by_layer_count(tmp_path) -> None:
    """Potential objects can share a directory across axial window widths."""
    backend = NumpyBackend()
    xy = np.arange(8) * 0.3
    zs = np.arange(10) * 0.2
    positions = [[0.8, 0.9, 0.85]]
    for layers in (1, 3, 5):
        potential = Potential(
            xy, xy, zs, positions, ["C"], layers_per_atom=layers,
            backend=backend, cache_dir=tmp_path, frame_idx=0,
        )
        reference = Potential(
            xy, xy, zs, positions, ["C"], layers_per_atom=layers, backend=backend,
        )
        potential.build()
        reference.build()
        np.testing.assert_array_equal(potential.to_numpy(), reference.to_numpy())


def test_single_layer_cache_ignores_a_legacy_multilayer_file(tmp_path) -> None:
    """A multilayer slice saved under its old name is recomputed as 2D."""
    backend = NumpyBackend()
    xy = np.arange(8) * 0.3
    np.save(tmp_path / "potential_0_0.npy", np.zeros((8, 8, 3)))
    potential = Potential(
        xy, xy, [0.0], [[0.8, 0.9, 0.0]], ["C"], backend=backend,
        cache_dir=tmp_path, frame_idx=0,
    )
    potential.build()
    assert potential.to_numpy().shape == (8, 8, 1)
    assert np.any(potential.to_numpy())


def test_multilayer_potential_is_invariant_under_periodic_z_images() -> None:
    """Moving atoms to equivalent cells leaves the depth-resolved potential intact."""
    backend = NumpyBackend()
    xy = np.arange(24) * 0.2
    dz = 0.1
    zs = np.arange(40) * dz
    positions = np.array([[2.0, 2.0, 2.035], [2.4, 2.2, 0.03], [1.2, 1.2, 3.95]])
    translated = positions.copy()
    translated[:, 2] += len(zs) * dz * np.array([1, -2, 3])
    volumes = []
    for coordinates in (positions, translated):
        potential = Potential(
            xy, xy, zs, coordinates, ["C", "C", "Si"],
            backend=backend, layers_per_atom=11,
        )
        potential.build()
        volumes.append(potential.to_numpy())

    np.testing.assert_allclose(volumes[1], volumes[0], rtol=1e-12, atol=1e-10)
