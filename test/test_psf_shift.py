import unittest
from unittest.mock import patch

import numpy as np

from tractor import (ConstantSky, EllipseESoft, Fluxes, FluxesPhotoCal,
                     Image, NullWCS, PixelizedPSF, PixPos, Tractor)
from tractor.galaxy import ExpGalaxy
import tractor.psf as psf_module


class LanczosShiftTest(unittest.TestCase):
    def setUp(self):
        yy, xx = np.indices((51, 51))
        self.psf = np.exp(-((xx - 25)**2 + (yy - 25)**2) / 8.)
        self.psf = (self.psf / self.psf.sum()).astype(np.float32)

    def test_python_fallback_inplace(self):
        expected = psf_module.lanczos_shift_image(
            self.psf, .2, -.3, force_python=True)
        shifted = self.psf.copy()
        result = psf_module.lanczos_shift_image(
            shifted, .2, -.3, inplace=True, force_python=True)
        np.testing.assert_allclose(shifted, expected, rtol=0, atol=1e-8)
        np.testing.assert_allclose(result, expected, rtol=0, atol=1e-8)
        self.assertGreater(np.max(np.abs(shifted - self.psf)), 1e-4)

    def test_python_fallback_preserves_input(self):
        original = self.psf.copy()
        psf_module.lanczos_shift_image(
            self.psf, .2, -.3, force_python=True)
        np.testing.assert_array_equal(self.psf, original)

    def test_compiled_matches_python(self):
        from tractor import mp_fourier

        expected = psf_module.lanczos_shift_image(
            self.psf, .2, -.3, force_python=True)
        with patch.object(psf_module, 'mp_fourier', mp_fourier):
            shifted = self.psf.copy()
            result = psf_module.lanczos_shift_image(
                shifted, .2, -.3, inplace=True)
        np.testing.assert_allclose(result, expected, rtol=0, atol=2e-7)
        np.testing.assert_allclose(shifted, expected, rtol=0, atol=2e-7)

    def test_galaxy_subpixel_shift_with_python_fallback(self):
        image = Image(
            data=np.zeros((81, 81)), invvar=np.ones((81, 81)),
            psf=PixelizedPSF(self.psf), wcs=NullWCS(pixscale=.1),
            sky=ConstantSky(0), photocal=FluxesPhotoCal('H'))

        def render(x):
            galaxy = ExpGalaxy(
                PixPos(x, 40.2), Fluxes(H=1.),
                EllipseESoft(np.log(.2), .1, -.05))
            return Tractor([image], [galaxy]).getModelImage(0)

        with patch.object(psf_module, 'mp_fourier', None):
            first = render(40.2)
            second = render(40.3)
        yy, xx = np.indices(first.shape)
        shift = ((xx * second).sum() / second.sum()
                 - (xx * first).sum() / first.sum())
        self.assertAlmostEqual(shift, .1, delta=.002)


if __name__ == '__main__':
    unittest.main()
