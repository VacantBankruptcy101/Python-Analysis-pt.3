import os, sys, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "code"))
import numpy as np
from ecg_digitization import (Config, Pipeline, LEADS, self_test,
                              modified_snr_db, synthetic_ecg, render_page)

class TestFixedPipeline(unittest.TestCase):
    def test_synthetic_snr_measured_and_positive(self):
        self.assertGreater(self_test(), 10.0)

    def test_lead_lengths_match_competition(self):
        config = Config(); fs = 500.0
        page = render_page(synthetic_ecg(fs), fs, config)
        pred = Pipeline(config).predict(page, fs=fs)
        self.assertEqual(len(pred["II"]), 5000)          # 10 s rhythm strip
        for lead in LEADS:
            if lead != "II":
                self.assertEqual(len(pred[lead]), 1250)  # 2.5 s cells

    def test_polarity_up_is_positive(self):
        config = Config(); fs = 500.0
        page = render_page(synthetic_ecg(fs), fs, config)
        pred = Pipeline(config).predict(page, fs=fs)
        self.assertGreater(pred["II"].max(), 0.3)
        self.assertGreater(pred["II"].max(), abs(pred["II"].min()))

    def test_metric_perfect_and_zero(self):
        truth = synthetic_ecg(500.0)
        seg = {k: v[:1250] for k, v in truth.items()}
        self.assertEqual(modified_snr_db(seg, seg, 500.0), float("inf"))
        zeros = {k: np.zeros_like(v) for k, v in seg.items()}
        # all-zero prediction is the neutral guess: ~0 dB
        self.assertLess(abs(modified_snr_db(zeros, seg, 500.0)), 1.0)

if __name__ == "__main__":
    unittest.main()
