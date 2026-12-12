import unittest
from types import SimpleNamespace
from unittest.mock import patch

from modules.processing_helpers import calculate_refiner_steps, get_refiner_start


class TestHiresRefinerStart(unittest.TestCase):
    def test_hires_start_overrides_primary_only_for_hires(self):
        p = SimpleNamespace(enable_hr=True, refiner_start=0.4, hr_refiner_start=0.8)

        self.assertEqual(get_refiner_start(p), 0.4)
        self.assertEqual(get_refiner_start(p, hires=True), 0.8)

    def test_default_or_disabled_hires_start_preserves_primary(self):
        for enabled, hr_start in ((True, 0), (False, 0.8)):
            with self.subTest(enabled=enabled, hr_start=hr_start):
                p = SimpleNamespace(enable_hr=enabled, refiner_start=0.4, hr_refiner_start=hr_start)
                self.assertEqual(get_refiner_start(p, hires=True), 0.4)

    def test_refiner_steps_use_selected_start(self):
        p = SimpleNamespace(enable_hr=True, refiner_start=0.4, hr_refiner_start=0.8, refiner_steps=20, denoising_strength=0.3)
        with patch('modules.processing_helpers.shared', SimpleNamespace(sd_refiner_type='sdxl')):
            primary_steps = calculate_refiner_steps(p)
            hires_steps = calculate_refiner_steps(p, refiner_start=get_refiner_start(p, hires=True))

        self.assertNotEqual(primary_steps, hires_steps)


if __name__ == '__main__':
    unittest.main()
