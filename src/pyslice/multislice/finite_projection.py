"""Finite-slab projection of Kirkland potentials on a periodic grid."""

from typing import Any

import numpy as np
from scipy.special import erf

from pyslice.backend import Backend


def _gaussian_slab_fraction(
    distance: np.ndarray, half_width: float, period: float, d: float,
) -> np.ndarray:
    """Integrate a normalized periodic axial Gaussian over each slab.

    Parameters
    ----------
    distance : ndarray
        Distance from each atom to the nearest image of the slice center.
    half_width, period : float
        Half the slice thickness and the length of the periodic cell in Å.
    d : float
        Kirkland Gaussian coefficient in reciprocal space.

    Returns
    -------
    ndarray
        Fraction of the fully projected Gaussian in this slice, per atom.
    """
    if np.sqrt(d) >= period:
        # Broad real-space Gaussian: exp(-d (m / L)^2) makes modes |m| > 6
        # negligible in double precision. Integrate each mode across the slab.
        modes = np.arange(1, 7, dtype=float)
        width_fraction = 2 * half_width / period
        amplitude = np.exp(-d * (modes / period)**2) * np.sinc(modes * width_fraction)
        phase = 2 * np.pi * distance[:, None] * modes / period
        return width_fraction * (1 + 2 * (np.cos(phase) @ amplitude))

    # Narrow real-space Gaussian: images farther than two periods away have
    # integrated weight below double-precision roundoff.
    image_distance = np.abs(distance[:, None] + period * np.arange(-2, 3))
    scale = np.pi / np.sqrt(d)
    lower = scale * (image_distance - half_width)
    upper = scale * (image_distance + half_width)
    return 0.5 * np.sum(erf(upper) - erf(lower), axis=1)


class _KirklandSlabProjector:
    """Evaluate Kirkland slab integrals in transverse reciprocal space.

    Notes
    -----
    At fixed transverse frequency, the inverse axial Fourier transform of
    each Lorentzian is an exponential in the atom-relative depth. Its
    periodic images form a geometric series. The Gaussian terms separate
    into transverse factors and scalar integrals of periodic axial Gaussians.
    """

    def __init__(
        self,
        backend: Backend,
        kxs: Any,
        kys: Any,
        spacing: float,
        period: float,
        atomic_numbers: np.ndarray,
        parameters: np.ndarray,
        chunk_size: int,
        layers_per_atom: int | None = None,
    ) -> None:
        """Precompute coefficients and atom groups for the fixed simulation grid.

        Parameters
        ----------
        backend : Backend
            Backend owning the reciprocal grid and computing the slice.
        kxs, kys : array_like
            FFT frequencies in cycles per Å.
        spacing, period : float
            Uniform slice thickness and periodic cell length in Å.
        atomic_numbers : ndarray
            One atomic number for every atom, in trajectory order.
        parameters : ndarray
            Kirkland coefficients with shape (element, term, coefficient).
        chunk_size : int
            Upper bound on the atom batch size.
        layers_per_atom : int or None
            Maximum number of destination slices per atom, or None for the
            full periodic projection.
        """
        if chunk_size < 1:
            raise ValueError("Use a positive chunk_size for finite Kirkland projection.")
        self._backend = backend
        self._kxs = kxs
        self._kys = kys
        self._half_width = spacing / 2
        self._period = period
        self._layer_radius = None
        if layers_per_atom is not None and layers_per_atom < round(period / spacing):
            # Keep tied slices at the window edge out despite roundoff in
            # wrapped distances. The taper still reaches zero continuously.
            self._layer_radius = layers_per_atom * self._half_width - 4 * np.spacing(period)
        self._shape = (len(kxs), len(kys))
        # A batch temporarily holds several arrays of shape (atom, kx, ky).
        self._chunk_size = min(chunk_size, max(1, 2**18 // (self._shape[0] * self._shape[1])))
        self._elements = {}

        q_squared = kxs[:, None]**2 + kys[None, :]**2
        for number in np.unique(atomic_numbers):
            if not 1 <= number <= len(parameters):
                raise ValueError(f"Finite Kirkland projection has no coefficients for atomic number {number}.")
            a, b, c, d = parameters[number - 1].T
            k_squared = q_squared[None, :, :] + backend.asarray(b)[:, None, None]
            rate = 2 * np.pi * backend.sqrt(k_squared)
            normalization = -backend.expm1(-period * rate)
            amplitude = backend.asarray(a)[:, None, None] / (2 * k_squared * normalization)
            gaussian = backend.asarray(c)[:, None, None] * backend.exp(
                -backend.asarray(d)[:, None, None] * q_squared
            )
            indices = np.flatnonzero(atomic_numbers == number)
            self._elements[number] = (indices, rate, amplitude, gaussian, d)

    def reciprocal_slice(self, positions: np.ndarray, center: float) -> Any:
        """Sum the finite projected form factors for one destination slice.

        Parameters
        ----------
        positions : ndarray
            Atom positions in Å in the constructor's atom order.
        center : float
            Center of the fixed slab in Å.

        Returns
        -------
        array_like
            Complex integrated scattering factor on the transverse FFT grid.
        """
        backend = self._backend
        reciprocal = backend.zeros(self._shape, dtype=backend.complex_dtype)
        half_width, period = self._half_width, self._period
        for indices, rates, amplitudes, gaussians, widths in self._elements.values():
            distances = np.abs((center - positions[indices, 2] + period / 2) % period - period / 2)
            weights = None
            if self._layer_radius is not None:
                # Center the window on each atom. Fade over the final half
                # slice spacing and discard atoms at zero weight before
                # computing their integrated form factors on the FFT grid.
                edge_fraction = (self._layer_radius - distances) / half_width
                included = edge_fraction > 0
                indices = indices[included]
                distances = distances[included]
                fraction = np.minimum(edge_fraction[included], 1)
                weights = fraction**2 * (3 - 2 * fraction)

            for start in range(0, len(indices), self._chunk_size):
                batch = slice(start, start + self._chunk_size)
                atoms = positions[indices[batch]]
                distance = distances[batch]
                lower = np.maximum(distance - half_width, 0)
                upper = distance + half_width
                width = backend.asarray(upper - lower)[:, None, None]
                lower = backend.asarray(lower)[:, None, None]
                upper = backend.asarray(upper)[:, None, None]
                reflected = backend.asarray(np.maximum(half_width - distance, 0))[:, None, None]

                form_factor = backend.zeros((len(atoms), *self._shape))
                for rate, amplitude, gaussian, d in zip(rates, amplitudes, gaussians, widths):
                    # On 0 <= z <= L the periodic exponential is proportional
                    # to exp(-rate*z) + exp(-rate*(L-z)). Reflect any portion
                    # of the slab with z < 0 using symmetry about the atom.
                    positive = -backend.expm1(-rate * width) * (
                        backend.exp(-rate * lower) + backend.exp(-rate * (period - upper))
                    )
                    negative = -backend.expm1(-rate * reflected) * (
                        1 + backend.exp(-rate * (period - reflected))
                    )
                    gaussian_weight = _gaussian_slab_fraction(distance, half_width, period, d)
                    form_factor += amplitude * (positive + negative)
                    form_factor += gaussian * backend.asarray(gaussian_weight)[:, None, None]

                phase_x = backend.exp(-2j * np.pi * backend.asarray(atoms[:, 0, None]) * self._kxs)
                phase_y = backend.exp(-2j * np.pi * backend.asarray(atoms[:, 1, None]) * self._kys)
                if weights is not None:
                    phase_x = phase_x * backend.asarray(weights[batch])[:, None]
                reciprocal += backend.sum(form_factor * phase_x[:, :, None] * phase_y[:, None, :], axis=0)
        return reciprocal
