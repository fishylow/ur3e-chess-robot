import copy
import unittest

import cv2
import numpy as np

from handeye import calibrate, stationary_pair, flange_from_tcp
from metric_geometry import transform


class HandEyeTests(unittest.TestCase):
    def synthetic_samples(self, fit=5, check=3):
        rng = np.random.default_rng(92)
        x = transform(cv2.Rodrigues(np.array([.1, .2, -.3]))[0], [.04, -.02, .08])
        fixed = transform(cv2.Rodrigues(np.array([.2, -.3, .1]))[0], [.2, -.4, .1])
        samples = []
        for i in range(fit+check):
            g = transform(cv2.Rodrigues(rng.normal(0, .6, 3))[0], rng.normal(0, .2, 3))
            b = {'sample_id': 2*i, 'joints_rad': [0]*6, 'stationary': True, 'age_seconds': .01, 'T_base_flange': g.tolist(),
                 'tool_frame': 'tool0'}
            a = dict(b, sample_id=2*i+1)
            s = stationary_pair(b, a)
            s.update(role='fit' if i < fit else 'check', camera_geometry_id='test', image_sha256=str(i),
                     T_camera_target=(np.linalg.inv(x) @ np.linalg.inv(g) @ fixed).tolist())
            samples.append(s)
        return x, samples

    def test_park_separate_validation_and_tcp_independence(self):
        x, samples = self.synthetic_samples(15, 5)
        self.assertTrue(calibrate(samples)['valid'])  # the recommended 15 + 5 series
        x, samples = self.synthetic_samples()
        result = calibrate(samples)
        self.assertTrue(result['valid'])
        np.testing.assert_allclose(result['T_flange_camera'], x, atol=1e-8)
        flange = np.asarray(samples[0]['T_base_flange'])
        tcp = transform(np.eye(3), [0, 0, .2])
        np.testing.assert_allclose(flange_from_tcp(flange@tcp, tcp), flange, atol=1e-8)
        self.assertEqual(result['frame'], 'tool0')
        for name, entry in result['method_comparison_vs_park'].items():
            self.assertLess(entry['translation_m'], 1e-6, name)
        samples[-1]['T_camera_target'][0][3] += .03
        self.assertFalse(calibrate(samples)['valid'])

    def test_ros_flange_convention_rejected(self):
        _, samples = self.synthetic_samples()
        before = dict(samples[0]['before'], tool_frame='flange')
        with self.assertRaises(ValueError):
            stationary_pair(before, samples[0]['after'])

    def test_reject_stale_moving_repeated_and_degenerate_samples(self):
        _, samples = self.synthetic_samples()
        b, a = copy.deepcopy(samples[0]['before']), copy.deepcopy(samples[0]['after'])
        a['joints_rad'][2] = .01
        with self.assertRaises(ValueError):
            stationary_pair(b, a)
        b['age_seconds'] = 1
        with self.assertRaises(ValueError):
            stationary_pair(b, samples[0]['after'])
        with self.assertRaises(ValueError):
            calibrate(samples[:-1])
        samples[-1]['image_sha256'] = samples[0]['image_sha256']
        with self.assertRaises(ValueError):
            calibrate(samples)


if __name__ == '__main__':
    unittest.main()
