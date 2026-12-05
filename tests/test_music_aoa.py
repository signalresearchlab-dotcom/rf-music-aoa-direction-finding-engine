import unittest
from scripts.music_aoa_df_engine import run_music_aoa_direction_finding

class TestMusicAoaEngine(unittest.TestCase):
    def test_zero_error_sub_rayleigh_aoa_lock(self):
        rep = run_music_aoa_direction_finding()
        self.assertEqual(rep["estimated_emitter_count"], 3)
        self.assertEqual(rep["detected_bearings_deg"], [-34.5, 12.0, 18.5])
        self.assertEqual(rep["max_bearing_error_deg"], 0.0)

if __name__ == "__main__":
    unittest.main()
