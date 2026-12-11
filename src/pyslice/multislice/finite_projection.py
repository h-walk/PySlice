"""Finite-slab projection of Kirkland potentials on a periodic grid."""

from typing import Any

import numpy as np
from scipy.special import erf, erfc

from pyslice.backend import Backend


def _gaussian_slab_fraction(
    distance: np.ndarray, half_width: float | np.ndarray, period: float, d: float,
) -> np.ndarray:
    """Integrate a normalized periodic axial Gaussian over each slab.

    Parameters
    ----------
    distance : ndarray
        Distance from each atom to the nearest image of the slice center.
    half_width : float or ndarray
        Half the integration width in Å, either shared or one per distance.
    period : float
        Length of the periodic cell in Å.
    d : float
        Kirkland Gaussian coefficient in reciprocal space.

    Returns
    -------
    ndarray
        Fraction of the fully projected Gaussian in this slice, per atom.
    """
    half_width = np.asarray(half_width)[..., None]
    # Kirkland Eq. C.15 (PDF p. 290): f_e(q)=sum_i a_i/(q^2+b_i)+sum_i c_i exp(-d_i*q^2).
    # With q^2=q_perp^2+kz^2, exp(-d_i*kz^2) inverse-transforms to
    # sqrt(pi/d_i)*exp(-pi^2*z^2/d_i); its [z0,z1] integral is
    # 1/2*[erf(pi*z1/sqrt(d_i))-erf(pi*z0/sqrt(d_i))].
    # Periodize by shifting z by mL, then Poisson-sum: the slab fraction is
    # (w/L)*[1+2*sum_n exp(-d*(n/L)^2)*sinc(n*w/L)*cos(2pi*n*distance/L)].
    if np.sqrt(d) >= period:
        # Broad real-space Gaussian: exp(-d (m / L)^2) makes modes |m| > 6
        # negligible in double precision. Integrate each mode across the slab.
        modes = np.arange(1, 7, dtype=float)
        width_fraction = 2 * half_width / period
        amplitude = np.exp(-d * (modes / period)**2) * np.sinc(modes * width_fraction)
        phase = 2 * np.pi * distance[:, None] * modes / period
        return width_fraction[..., 0] * (1 + 2 * np.sum(np.cos(phase) * amplitude, axis=1))

    # Narrow real-space Gaussian: images farther than two periods away have
    # integrated weight below double-precision roundoff.
    image_distance = np.abs(distance[:, None] + period * np.arange(-2, 3))
    scale = np.pi / np.sqrt(d)
    lower = scale * (image_distance - half_width)
    upper = scale * (image_distance + half_width)
    return 0.5 * np.sum(erf(upper) - erf(lower), axis=1)


def _layers_for_tail_tolerance(
    parameters: np.ndarray, spacing: float, n_slices: int, tolerance: float,
) -> int:
    """Find the smallest layer limit satisfying a conservative axial tail bound.

    Parameters
    ----------
    parameters : ndarray
        The element's Kirkland terms, shaped (term, coefficient).
    spacing : float
        Slice thickness in Å.
    n_slices : int
        Number of slices in the periodic cell.
    tolerance : float
        Maximum fraction of the transversely integrated potential moved into
        the end slices from outside the window.

    Returns
    -------
    int
        The layer count, or the full cell if no smaller window meets the bound.
    """
    a, b, c, d = parameters.T
    # At q_perp=0, f_e(0,kz)=sum_i a_i/(kz^2+b_i)+sum_i c_i exp(-d_i*kz^2).
    # Inverse profiles are (pi*a_i/sqrt(b_i))*exp(-2pi*sqrt(b_i)*|z|) and
    # c_i*sqrt(pi/d_i)*exp(-pi^2*z^2/d_i); their totals are a_i/b_i and c_i.
    # Tails beyond R integrate to (a_i/b_i)exp(-2pi*sqrt(b_i)*R) and
    # c_i*erfc(pi*R/sqrt(d_i)).
    # Summing bounds the omitted transversely integrated potential.
    lorentzian = a / b
    loss_budget = tolerance * np.sum(lorentzian + c)
    lorentzian_rate = 2 * np.pi * np.sqrt(b)
    gaussian_rate = np.pi / np.sqrt(d)
    roundoff = 4 * np.spacing(n_slices * spacing)

    lo, hi = min(3, n_slices), n_slices
    while lo < hi:
        layers = (lo + hi) // 2
        # Leave half a slice of margin inside the nearest possible outer
        # face of the retained window. Count the entire nonperiodic tail
        # beyond that distance as moved. Periodic wrapping can only reduce
        # this bound because some of that tail lands in retained slices.
        radius = max(0, (layers - 2) * spacing / 2 - roundoff)
        tail = np.sum(lorentzian * np.exp(-lorentzian_rate * radius)
                      + c * erfc(gaussian_rate * radius))
        if tail <= loss_budget:
            hi = layers
        else:
            lo = layers + 1
    return lo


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
        first_center: float,
        spacing: float,
        n_slices: int,
        atomic_numbers: np.ndarray,
        parameters: np.ndarray,
        chunk_size: int,
        tail_tolerance: float | None = None,
    ) -> None:
        """Precompute coefficients and atom groups for the fixed simulation grid.

        Parameters
        ----------
        backend : Backend
            Backend owning the reciprocal grid and computing the slice.
        kxs, kys : array_like
            FFT frequencies in cycles per Å.
        first_center, spacing : float
            First slice center and uniform slice thickness in Å.
        n_slices : int
            Number of slices in the periodic cell.
        atomic_numbers : ndarray
            One atomic number for every atom, in trajectory order.
        parameters : ndarray
            Kirkland coefficients with shape (element, term, coefficient).
        chunk_size : int
            Upper bound on the atom batch size.
        tail_tolerance : float or None
            Maximum fraction of the transversely integrated potential moved
            into the end slices. None uses every slice.
        """
        if chunk_size < 1:
            raise ValueError("Use a positive chunk_size for finite Kirkland projection.")
        self._backend = backend
        self._kxs = kxs
        self._kys = kys
        self._first_center = first_center
        self._spacing = spacing
        self._n_slices = n_slices
        self._half_width = spacing / 2
        period = n_slices * spacing
        self._period = period
        self._shape = (len(kxs), len(kys))
        # A batch temporarily holds several arrays of shape (atom, kx, ky).
        self._chunk_size = min(chunk_size, max(1, 2**18 // (self._shape[0] * self._shape[1])))
        self._elements = {}

        q_squared = kxs[:, None]**2 + kys[None, :]**2
        for number in np.unique(atomic_numbers):
            if not 1 <= number <= len(parameters):
                raise ValueError(f"Finite Kirkland projection has no coefficients for atomic number {number}.")
            coefficients = parameters[number - 1]
            a, b, c, d = coefficients.T
            limit = n_slices
            if tail_tolerance is not None:
                limit = _layers_for_tail_tolerance(coefficients, spacing, n_slices, tail_tolerance)
            # Kirkland Eq. C.19 (PDF pp. 292–293): V(r)=2*pi^2*a0*e*sum_i (a_i/r)*exp(-2*pi*r*sqrt(b_i))
            # +2*pi^(5/2)*a0*e*sum_i c_i*d_i^(-3/2)*exp(-pi^2*r^2/d_i), r^2=x^2+y^2+z^2.
            # For its Lorentzian term a/(q_perp^2+kz^2+b), set Q=q_perp^2+b and kappa=2pi*sqrt(Q);
            # its inverse FT in kz is pi*a*exp(-kappa*|z|)/sqrt(Q).
            # Periodizing gives [exp(-kappa*z)+exp(-kappa*(L-z))]/[1-exp(-kappa*L)].
            # Integrating [lo,hi] adds (1-exp(-kappa*width))/kappa; pi/(sqrt(Q)*kappa)
            # simplifies to 1/(2Q), giving amplitude = a/[2Q*(1-exp(-kappa*L))].
            k_squared = q_squared[None, :, :] + backend.asarray(b)[:, None, None]
            rate = 2 * np.pi * backend.sqrt(k_squared)
            normalization = -backend.expm1(-period * rate)
            amplitude = backend.asarray(a)[:, None, None] / (2 * k_squared * normalization)
            gaussian = backend.asarray(c)[:, None, None] * backend.exp(
                -backend.asarray(d)[:, None, None] * q_squared
            )
            # The remaining Gaussian factor is c*exp(-d*q_perp^2); reciprocal_slice
            # multiplies it by the normalized periodic axial slab integral above.
            indices = np.flatnonzero(atomic_numbers == number)
            self._elements[number] = (indices, rate, amplitude, gaussian, d, limit)

    def reciprocal_slice(self, positions: np.ndarray, slice_idx: int) -> Any:
        """Sum the finite projected form factors for one destination slice.

        Parameters
        ----------
        positions : ndarray
            Atom positions in Å in the constructor's atom order.
        slice_idx : int
            Index of the destination slice.

        Returns
        -------
        array_like
            Complex integrated scattering factor on the transverse FFT grid.
        """
        backend = self._backend
        reciprocal = backend.zeros(self._shape, dtype=backend.complex_dtype)
        half_width, period = self._half_width, self._period
        center = self._first_center + slice_idx * self._spacing
        for indices, rates, amplitudes, gaussians, widths, limit in self._elements.values():
            at_end = None
            if limit < self._n_slices:
                # Use the same consecutive slice window for every destination
                # so each atom has exactly two ends, including at a tie.
                depth = (positions[indices, 2] - self._first_center) % period
                first = np.floor(depth / self._spacing - limit / 2).astype(np.intp) + 1
                offset = (slice_idx - first) % self._n_slices
                included = offset < limit
                indices = indices[included]
                offset = offset[included]
                at_end = (offset == 0) | (offset == limit - 1)

            for start in range(0, len(indices), self._chunk_size):
                batch = slice(start, start + self._chunk_size)
                atoms = positions[indices[batch]]
                distance = np.abs((center - atoms[:, 2] + period / 2) % period - period / 2)
                lower = np.maximum(distance - half_width, 0)
                upper = distance + half_width
                gaussian_center = distance
                gaussian_half_width = half_width
                if at_end is not None:
                    # Extend the outer face to the point opposite the atom
                    # in the periodic cell. This assigns the whole omitted
                    # tail on this side to the end slice in one integral.
                    extension = np.where(at_end[batch], np.maximum(period / 2 - upper, 0), 0)
                    upper += extension
                    gaussian_center = distance + extension / 2
                    gaussian_half_width = half_width + extension / 2
                width = backend.asarray(upper - lower)[:, None, None]
                lower = backend.asarray(lower)[:, None, None]
                upper = backend.asarray(upper)[:, None, None]
                reflected = backend.asarray(np.maximum(half_width - distance, 0))[:, None, None]

                form_factor = backend.zeros((len(atoms), *self._shape))
                for rate, amplitude, gaussian, d in zip(rates, amplitudes, gaussians, widths):
                    # Integrating the periodized exponentials over [lower,upper]
                    # gives (1-exp(-rate*width))*(exp(-rate*lower)+exp(-rate*(L-upper))).
                    # Reflect any slab portion with z < 0 about the atom; amplitude
                    # above supplies 1/(2Q*(1-exp(-rate*L))) from the Lorentzian fit.
                    positive = -backend.expm1(-rate * width) * (
                        backend.exp(-rate * lower) + backend.exp(-rate * (period - upper))
                    )
                    negative = -backend.expm1(-rate * reflected) * (
                        1 + backend.exp(-rate * (period - reflected))
                    )
                    gaussian_weight = _gaussian_slab_fraction(
                        gaussian_center, gaussian_half_width, period, d,
                    )
                    form_factor += amplitude * (positive + negative)
                    form_factor += gaussian * backend.asarray(gaussian_weight)[:, None, None]

                # Kirkland Eq. 5.23 (PDF p. 113): F(q)=sum_j f_ej(q)*exp(2pi*i*q.x_j).
                # Here phase=exp(-2pi*i*k.r); ifft2's positive exponent then places
                # each translated atom at r_j.
                phase_x = backend.exp(-2j * np.pi * backend.asarray(atoms[:, 0, None]) * self._kxs)
                phase_y = backend.exp(-2j * np.pi * backend.asarray(atoms[:, 1, None]) * self._kys)
                reciprocal += backend.sum(form_factor * phase_x[:, :, None] * phase_y[:, None, :], axis=0)
        return reciprocal
