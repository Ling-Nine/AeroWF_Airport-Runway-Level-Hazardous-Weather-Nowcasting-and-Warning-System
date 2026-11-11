import unittest
from dataclasses import replace
from unittest.mock import patch

from ui.model.atc import estimate_runway_capacity, evaluate_runway_end


class CapacityTests(unittest.TestCase):
    def evaluations(self, statuses):
        base = evaluate_runway_end(0, '01/19', '01', 10, 0, 0)
        return [replace(base, strip_index=i, status=status)
                for i, status in enumerate(statuses)]

    def test_low_nonzero_capacity_is_not_zero(self):
        result = estimate_runway_capacity('ZBAA', self.evaluations(
            ['RESTRICTED'] + ['PROHIBITED'] * 9))
        self.assertEqual(result.status_level, 'severe')
        self.assertGreater(result.effective_hourly, 0)
        self.assertIn('受限 1 条', result.note)
        self.assertIn('风况越限 9 条', result.note)

    def test_all_prohibited_and_missing_data_are_distinct(self):
        result = estimate_runway_capacity('ZBAA', self.evaluations(['PROHIBITED']))
        self.assertEqual(result.status_level, 'zero')
        self.assertEqual(result.effective_hourly, 0)
        missing = estimate_runway_capacity('ZBAA', [])
        self.assertEqual(missing.status_level, 'unknown')
        self.assertIsNone(missing.capacity_ratio)
        self.assertIsNone(missing.effective_hourly)
        unknown = estimate_runway_capacity('XXXX', self.evaluations(['AVAILABLE']))
        self.assertIsNone(unknown.nominal_hourly)

    def test_status_boundaries(self):
        for ratio, level in [(0.85, 'normal'), (0.849, 'moderate'),
                             (0.5, 'moderate'), (0.499, 'severe')]:
            with self.subTest(ratio=ratio), patch('ui.model.atc.RESTRICTED_CAPACITY_FACTOR', ratio):
                result = estimate_runway_capacity('ZBAA', self.evaluations(['RESTRICTED']))
                self.assertEqual(result.status_level, level)

    def test_two_directions_count_as_one_physical_runway(self):
        ends = self.evaluations(['PROHIBITED'])
        ends.append(replace(ends[0], designator='19', status='AVAILABLE', suitability_score=100))
        result = estimate_runway_capacity('ZBAA', ends)
        self.assertEqual(result.capacity_ratio, 1)
        self.assertEqual(result.usable_runways, ['19'])


if __name__ == '__main__':
    unittest.main()
