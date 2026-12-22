import unittest
import numpy as np
from er.features import describe, one_pair, FEATURE_NAMES


class FeatureTests(unittest.TestCase):
    def test_scripts_are_preserved(self):
        self.assertEqual(describe('école')[3], 'ecole')
        self.assertEqual(describe('राम')[3], 'राम')
        self.assertTrue(describe('राम')[4])

    def test_features_finite_for_missing_address(self):
        values = one_pair('acme','12 main road','acme','',1,0,1,0,0.5,2)
        self.assertEqual(len(values),len(FEATURE_NAMES))
        self.assertTrue(np.isfinite(values).all())
        self.assertEqual(values[FEATURE_NAMES.index('address_missing')],1)


if __name__ == '__main__':
    unittest.main()
