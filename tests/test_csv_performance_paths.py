import io
import os
import unittest

import numpy as np

from data_log import Channel, DataLog
from ldparser.ldparser import ldData
from motec_log import MotecLog


class CsvPerformancePathTests(unittest.TestCase):
    def test_clean_csv_uses_array_channels_with_headers_units_and_decimals(self):
        data_log = DataLog()
        data_log.from_csv_log(io.StringIO(
            "time,A (V),A (rpm),Unitless\n"
            "0.00,1.2,10,5\n"
            "0.10,2.34,11.0,6\n"
        ))

        self.assertEqual(["A", "A 2", "Unitless"], list(data_log.channels.keys()))
        self.assertEqual("V", data_log.channels["A"].units)
        self.assertEqual("rpm", data_log.channels["A 2"].units)
        self.assertEqual("", data_log.channels["Unitless"].units)
        self.assertEqual([2, 1, 0], [ch.decimals for ch in data_log.channels.values()])
        self.assertEqual(0.0, data_log.start())
        self.assertEqual(0.1, data_log.end())
        self.assertTrue(all(ch.has_array_data() for ch in data_log.channels.values()))

    def test_accessport_log_removes_ap_info_channel(self):
        data_log = DataLog()
        data_log.from_accessport_log(io.StringIO(
            "Time (sec),RPM (RPM),AP Info:[device]\n"
            "0.0,1000,0\n"
            "0.1,1100,0\n"
        ))

        self.assertEqual(["RPM"], list(data_log.channels.keys()))
        self.assertEqual("RPM", data_log.channels["RPM"].units)

    def test_invalid_and_missing_values_drop_entire_channels(self):
        data_log = DataLog()
        data_log.from_csv_log(io.StringIO(
            "time,A,B,C\n"
            "0,1,2,3\n"
            "1,x,4,\n"
            "2,7,8,9\n"
        ))

        self.assertEqual(["B"], list(data_log.channels.keys()))
        np.testing.assert_allclose(data_log.channels["B"].values, [2.0, 4.0, 8.0])

    def test_extra_columns_are_ignored(self):
        data_log = DataLog()
        data_log.from_csv_log(io.StringIO(
            "time,A\n"
            "0,1,unused\n"
            "1,2\n"
        ))

        self.assertEqual(["A"], list(data_log.channels.keys()))
        np.testing.assert_allclose(data_log.channels["A"].values, [1.0, 2.0])

    def test_vectorized_resample_matches_original_step_hold_rules(self):
        channel = Channel("A", "", float, 0,
                          timestamps=np.asarray([0.02, 0.04, 0.08, 0.11]),
                          values=np.asarray([1.0, 2.0, 3.0, 4.0]))

        channel.resample(0.0, 0.2, 10.0)

        np.testing.assert_allclose(channel.timestamps, [0.0, 0.1])
        np.testing.assert_allclose(channel.values, [2.0, 4.0])
        self.assertEqual(10.0, channel.avg_frequency())

    def test_vectorized_resample_preserves_initial_zero_fill(self):
        channel = Channel("A", "", float, 0,
                          timestamps=np.asarray([0.06, 0.11]),
                          values=np.asarray([6.0, 11.0]))

        channel.resample(0.0, 0.2, 10.0)

        np.testing.assert_allclose(channel.values, [0.0, 11.0])

    def test_end_to_end_ld_write_readback(self):
        data_log = DataLog()
        data_log.from_csv_log(io.StringIO(
            "time,A (V),B\n"
            "0,1.25,10\n"
            "0.05,2.5,20\n"
            "0.10,3.75,30\n"
        ))
        data_log.resample(20.0)

        motec_log = MotecLog()
        motec_log.initialize()
        motec_log.add_all_channels(data_log)

        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        ld_path = os.path.join(repo_root, ".tmp_test_ld_readback.ld")
        try:
            motec_log.write(ld_path)
            parsed = ldData.fromfile(ld_path)

            self.assertEqual(["A", "B"], [chan.name for chan in parsed.channs])
            self.assertEqual([20, 20], [chan.freq for chan in parsed.channs])
            np.testing.assert_allclose(parsed["A"].data, [1.25, 2.5])
            np.testing.assert_allclose(parsed["B"].data, [10.0, 20.0])
        finally:
            if os.path.exists(ld_path):
                try:
                    os.remove(ld_path)
                except PermissionError:
                    pass


if __name__ == "__main__":
    unittest.main()
