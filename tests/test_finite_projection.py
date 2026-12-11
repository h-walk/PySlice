"""Tests for finite axial integration of Kirkland potentials."""

from pathlib import Path

import numpy as np
import pytest
from scipy.integrate import quad

from pyslice.backend import NumpyBackend
from pyslice.multislice.calculators import MultisliceCalculator
from pyslice.multislice.finite_projection import _layers_for_tail_tolerance
from pyslice.multislice.potentials import Potential, _FE_TO_V, load_kirkland
from pyslice.multislice.trajectory import Trajectory


@pytest.mark.parametrize("n_slices", [2, 16])
def test_finite_slice_matches_quadrature(n_slices: int) -> None:
    """Finite slices integrate the periodic mixed-space field through both faces."""
    backend = NumpyBackend()
    xy = np.arange(16) * 0.2
    dz = 0.1
    z = 0.65 + np.arange(n_slices) * dz
    period = n_slices * dz
    position = np.array([0.31, 0.49, z[0] + 0.011])
    potential = Potential(
        xy, xy, z, [position], ["C"], backend=backend,
        projection="finite", tail_tolerance=None,
    )
    observed = np.fft.fft2(potential._calculate_slice(0)) * (potential.dx * potential.dy / _FE_TO_V)
    a, b, c, d = load_kirkland(backend)[5].T
    images = position[2] + period * np.arange(-128, 129)
    lo, hi = z[0] - dz / 2, z[0] + dz / 2

    for i, j in ((0, 0), (1, 2), (6, 3)):
        kx, ky = potential.kxs[i], potential.kys[j]
        q_squared = kx**2 + ky**2
        k = np.sqrt(b + q_squared)

        def kernel(depth: float) -> float:
            """Evaluate the continuous axial field of the periodic atom images."""
            axial = (depth - images)[:, None]
            exponential = a * np.pi / k * np.exp(-2 * np.pi * k * np.abs(axial))
            gaussian = c * np.exp(-d * q_squared) * np.sqrt(np.pi / d) * np.exp(-np.pi**2 * axial**2 / d)
            return float(np.sum(exponential + gaussian))

        expected = quad(kernel, lo, hi, points=[position[2]], epsabs=1e-12)[0]
        phase = np.exp(-2j * np.pi * (kx * position[0] + ky * position[1]))
        np.testing.assert_allclose(observed[i, j], expected * phase, atol=1e-11, rtol=1e-10)


@pytest.mark.parametrize("n_slices", [1, 40])
def test_finite_slabs_sum_to_full_projection(n_slices: int) -> None:
    """By default, finite slabs sum to the fully projected potential."""
    backend = NumpyBackend()
    xy = np.arange(20) * 0.2
    z = np.arange(n_slices) * 0.2
    positions = [[0.7, 1.3, 0.025], [2.1, 0.6, 1.33]]
    potentials = (
        Potential(xy, xy, z, positions, ["C", "Si"], backend=backend),
        Potential(
            xy, xy, z, positions, ["C", "Si"], backend=backend,
            projection="finite",
        ),
    )
    assert potentials[0].projection == "infinite"
    for potential in potentials:
        potential.build()
    projected, finite = (potential.to_numpy().sum(axis=2) for potential in potentials)
    np.testing.assert_allclose(finite, projected, atol=1e-10, rtol=1e-11)


def test_finite_projection_is_continuous_at_internal_and_periodic_boundaries() -> None:
    """Crossings have a vanishing potential change as the displacement shrinks."""
    backend = NumpyBackend()
    xy = np.arange(16) * 0.25
    z = np.arange(12) * 0.2
    for boundary in (1.1, -0.1):
        changes = []
        for step in (1e-3, 1e-5):
            before, after = (
                Potential(xy, xy, z, [[1.0, 2.0, depth]], ["C"],
                          backend=backend, projection="finite")
                for depth in (boundary - step, boundary + step)
            )
            before.build()
            after.build()
            changes.append(np.linalg.norm(after.to_numpy() - before.to_numpy()))
        assert changes[1] < changes[0] / 20


def test_finite_calculator_streams_multiple_frames_and_uses_its_own_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The calculator streams finite slabs, distinguishes modes, and reuses cached waves."""
    monkeypatch.setenv("PYSLICE_BACKEND", "numpy")
    positions = np.array([[[1.0, 1.5, 0.43]], [[1.0, 1.5, 0.46]]])
    trajectory = Trajectory(
        atom_types=np.array(["C"]),
        positions=positions,
        velocities=np.zeros_like(positions),
        box_matrix=np.diag([3.2, 3.2, 1.2]),
        timestep=0.005,
    )
    calculators = []
    for options in ({}, {"projection": "finite"}, {"projection": "finite"}):
        calc = MultisliceCalculator(force_cpu=True)
        calc.setup(
            trajectory, aperture=0, voltage_eV=100e3, sampling=0.2,
            slice_thickness=0.2, save_path=tmp_path, cache_potentials=True,
            potential_cache_max_bytes=0, **options,
        )
        calculators.append(calc)
    projected, finite, reload = calculators
    assert projected.projection == "infinite"
    assert projected.cache_key != finite.cache_key == reload.cache_key

    def forbid_full_volume(self: Potential, progress: bool = False) -> None:
        """Ensure propagate consumes individual projected slabs."""
        pytest.fail("Streaming unexpectedly built the full potential.")

    monkeypatch.setattr(Potential, "build", forbid_full_volume)
    projected_waves = projected.run().array
    finite_waves = finite.run().array
    assert not np.allclose(projected_waves, finite_waves)
    assert not np.allclose(finite_waves[:, 0], finite_waves[:, 1])
    np.testing.assert_array_equal(reload.run().array, finite_waves)
    assert finite.tail_tolerance is None
    assert list(finite.output_dir.glob("potential_*_finite.npy"))


def test_finite_cutoff_integrates_each_tail_into_its_own_end_slice(tmp_path: Path) -> None:
    """Each end slice includes the entire omitted tail on its side of the atom."""
    xy = np.arange(12) * 0.2
    dz = 0.2
    z = 0.65 + np.arange(41) * dz
    tolerance = 0.01
    backend = NumpyBackend()
    carbon = load_kirkland(backend)[5]
    limit = _layers_for_tail_tolerance(carbon, dz, len(z), tolerance)
    assert limit < len(z)
    position = [[0.6, 0.6, z[0]]]
    options = dict(backend=backend, projection="finite")
    full = Potential(xy, xy, z, position, ["C"], **options)
    limited = Potential(
        xy, xy, z, position, ["C"], tail_tolerance=tolerance,
        cache_dir=tmp_path, frame_idx=0, **options,
    )
    # The atom sits at the periodic seam and the odd grid puts the opposite
    # point on a slab face, so each complete slice belongs to one side.
    first = 1 - (limit + 1) // 2
    last = first + limit - 1
    left, right = first % len(z), last
    np.save(tmp_path / f"potential_0_{left}_finite_tail_0.01.npy", np.zeros((len(xy), len(xy))))
    full.build()
    limited.build()
    offsets = (np.arange(len(z)) + len(z) // 2) % len(z) - len(z) // 2
    np.testing.assert_allclose(limited.array[:, :, left], full.array[:, :, offsets <= first].sum(axis=2),
                               rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(limited.array[:, :, right], full.array[:, :, offsets >= last].sum(axis=2),
                               rtol=1e-11, atol=1e-12)
    assert (tmp_path / f"potential_0_{left}_finite_tail_to_ends_0.01.npy").exists()


def test_automatic_finite_cutoff_retains_entire_short_grid() -> None:
    """Retain all slices when a shorter window would exceed the tail budget."""
    grid = np.arange(5) * 0.2
    backend = NumpyBackend()
    options = dict(backend=backend, projection="finite")
    position = [[0.4, 0.6, 0.43]]
    full = Potential(grid, grid, grid, position, ["C"], **options)
    capped = Potential(grid, grid, grid, position, ["C"], tail_tolerance=0.01, **options)
    full.build()
    capped.build()
    np.testing.assert_array_equal(capped.array, full.array)


def test_finite_tail_tolerance_partitions_calculator_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Default finite runs integrate every slice and tolerance gets its own cache."""
    monkeypatch.setenv("PYSLICE_BACKEND", "numpy")
    positions = np.array([[[1.0, 1.5, 0.43]], [[1.0, 1.5, 0.46]]])
    trajectory = Trajectory(
        atom_types=np.array(["C"]),
        positions=positions,
        velocities=np.zeros_like(positions),
        box_matrix=np.diag([3.2, 3.2, 8.0]),
        timestep=0.005,
    )

    def setup(**options) -> MultisliceCalculator:
        """Configure one calculation on the shared cache root."""
        calc = MultisliceCalculator(force_cpu=True)
        calc.setup(
            trajectory, sampling=0.2, slice_thickness=0.2, save_path=tmp_path,
            cache_potentials=True, potential_cache_max_bytes=0, **options,
        )
        return calc

    infinite = setup()
    full = setup(projection="finite")
    automatic = setup(projection="finite", tail_tolerance=0.01)
    tighter = setup(projection="finite", tail_tolerance=0.001)
    assert infinite.projection == "infinite"
    assert full.cache_key == setup(projection="finite", tail_tolerance=None).cache_key
    assert len({calc.cache_key for calc in (full, automatic, tighter, infinite)}) == 4
    automatic.run()
    full.run()
    middle = full.nz // 2
    limited_slice = np.load(automatic.output_dir / f"potential_0_{middle}_finite_tail_to_ends_0.01.npy")
    full_slice = np.load(full.output_dir / f"potential_0_{middle}_finite.npy")
    assert np.count_nonzero(limited_slice) == 0
    assert np.any(full_slice)


@pytest.mark.parametrize("symbol", ["B", "N"])
@pytest.mark.parametrize("tolerance", [0.01, 0.001])
def test_automatic_finite_cutoff_bounds_moved_potential(symbol: str, tolerance: float) -> None:
    """Conserve the projection and bound the potential moved to the ends."""
    xy = np.arange(6) * 0.2
    z = np.arange(100) * 0.1
    backend = NumpyBackend()
    for depth in (0.0, 0.025, 0.05 - 1e-8, 0.05, 0.05 + 1e-8, 5.072, 9.98):
        position = [[0.45, 0.53, depth]]
        full = Potential(
            xy, xy, z, position, [symbol], backend=backend,
            projection="finite",
        )
        limited = Potential(
            xy, xy, z, position, [symbol], backend=backend,
            projection="finite", tail_tolerance=tolerance,
        )
        full.build()
        limited.build()
        np.testing.assert_allclose(limited.array.sum(axis=2), full.array.sum(axis=2),
                                   rtol=1e-11, atol=1e-12)
        retained = np.any(limited.array, axis=(0, 1))
        moved = full.array[:, :, ~retained].sum() / full.array.sum()
        assert 0 < moved <= tolerance
        slice_change = (limited.array - full.array).sum(axis=(0, 1))
        assert np.count_nonzero(slice_change > 1e-10) == 2
