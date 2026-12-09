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
                backend=backend, layers_per_atom=11, projection="windowed",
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
            backend=backend, layers_per_atom=layers, projection="windowed",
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
            layers_per_atom=layers, projection="windowed",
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
            xy, xy, zs, positions, ["C"], layers_per_atom=layers, projection="windowed",
            backend=backend, cache_dir=tmp_path, frame_idx=0,
        )
        reference = Potential(
            xy, xy, zs, positions, ["C"], layers_per_atom=layers, projection="windowed", backend=backend,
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
        cache_dir=tmp_path, frame_idx=0, projection="windowed",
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
            backend=backend, layers_per_atom=11, projection="windowed",
        )
        potential.build()
        volumes.append(potential.to_numpy())

    np.testing.assert_allclose(volumes[1], volumes[0], rtol=1e-12, atol=1e-10)


def test_calculator_streams_multilayer_potential_with_zero_budget(
    trajectory: Trajectory, tmp_path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A zero retention budget streams planes and preserves the exit wave."""
    monkeypatch.setenv("PYSLICE_BACKEND", "numpy")
    calculators = []
    for budget in (2**20, 0):
        calc = MultisliceCalculator(force_cpu=True)
        calc.setup(
            trajectory, aperture=12, voltage_eV=100e3, sampling=0.2,
            slice_thickness=0.1, probe_positions=[(2.0, 2.0), (2.4, 2.4)],
            loop_probes=1, save_path=tmp_path, cache_wavefunctions=False,
            potential_cache_max_bytes=budget, layers_per_atom=11, projection="windowed",
        )
        calculators.append(calc)
    retained, streamed = calculators
    reference = retained.run().array

    def forbid_build(self: Potential, progress: bool = False) -> None:
        """Fail if the streamed calculation materializes the full potential."""
        pytest.fail("The zero-budget calculation must stream the potential.")

    monkeypatch.setattr(Potential, "build", forbid_build)
    np.testing.assert_allclose(streamed.run().array, reference, rtol=1e-12, atol=1e-12)


def test_multilayer_iterator_limits_lookahead(monkeypatch: pytest.MonkeyPatch) -> None:
    """The first destination plane is ready after only the local source windows."""
    backend = NumpyBackend()
    xy = np.arange(8) * 0.3
    zs = np.arange(40) * 0.1
    potential = Potential(
        xy, xy, zs, [[0.8, 0.9, 0.05]], ["C"],
        backend=backend, layers_per_atom=11, projection="windowed",
    )
    source_indices = []
    calculate = potential._calculate_slice

    def record_source(source: int) -> np.ndarray:
        """Record the axial window being evaluated."""
        source_indices.append(source)
        return calculate(source)

    monkeypatch.setattr(potential, "_calculate_slice", record_source)
    planes = potential._iter_slices()
    assert next(planes).shape == (8, 8)
    assert source_indices == list(range(6))
    assert sum(1 for _ in planes) == len(zs) - 1
    assert potential.array is None
