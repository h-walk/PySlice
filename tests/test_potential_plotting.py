"""Regression tests for electrostatic potential plots."""

from pathlib import Path

import numpy as np
import pytest

from pyslice.backend import TorchBackend
from pyslice.multislice.potentials import Potential


def test_3d_potential_plot_from_metal(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Render an MPS potential without implicitly converting device tensors."""
    torch = pytest.importorskip("torch")
    if not torch.backends.mps.is_available():
        pytest.skip("Metal GPU unavailable")
    monkeypatch.delenv("PYSLICE_DEVICE", raising=False)

    xs = np.arange(16) * 0.25
    ys = np.arange(14) * 0.25
    zs = np.arange(6) * 0.2
    potential = Potential(
        xs, ys, zs, [[1.8, 1.6, 0.47]], ["C"],
        backend=TorchBackend(device="mps"), projection="finite",
    )
    filename = tmp_path / "potential.png"
    potential.plot(filename, view="3d")

    assert potential.array.device.type == "mps"
    assert filename.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
