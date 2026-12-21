"""Unit tests for canonical timestamp-to-Unix-seconds conversion (Phase 4)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.preprocessing import combine_date_time, timestamps_to_unix_seconds


class TestTimestampsToUnixSeconds:
    REF_STR = "2025-04-01 00:02:07"
    REF_UNIX = 1743465727.0  # 2025-04-01T00:02:07Z

    @pytest.mark.parametrize("unit", ["s", "ms", "us", "ns"])
    def test_all_datetime_resolutions_match(self, unit: str):
        s = pd.Series([pd.Timestamp(self.REF_STR)], dtype=f"datetime64[{unit}]")
        out = timestamps_to_unix_seconds(s)
        assert out.shape == (1,)
        assert out[0] == pytest.approx(self.REF_UNIX, abs=1e-6)

    def test_missing_and_nat_and_invalid(self):
        s = pd.Series([self.REF_STR, None, pd.NaT, "not-a-date", ""])
        out = timestamps_to_unix_seconds(s)
        assert out[0] == pytest.approx(self.REF_UNIX, abs=1e-6)
        assert np.all(np.isnan(out[1:]))

    def test_timezone_aware_and_mixed_timezones(self):
        # 2025-04-01 05:32:07+05:30 == 2025-04-01 00:02:07+00:00
        s_utc = pd.Series([pd.Timestamp("2025-04-01 00:02:07+00:00")])
        s_ist = pd.Series([pd.Timestamp("2025-04-01 05:32:07+05:30")])
        s_mix = pd.Series(
            [
                pd.Timestamp("2025-04-01 05:32:07+05:30"),
                pd.Timestamp("2025-04-01 00:02:07+00:00"),
                pd.NaT,
            ]
        )
        assert timestamps_to_unix_seconds(s_utc)[0] == pytest.approx(self.REF_UNIX, abs=1e-6)
        assert timestamps_to_unix_seconds(s_ist)[0] == pytest.approx(self.REF_UNIX, abs=1e-6)
        mix_out = timestamps_to_unix_seconds(s_mix)
        assert mix_out[0] == pytest.approx(self.REF_UNIX, abs=1e-6)
        assert mix_out[1] == pytest.approx(self.REF_UNIX, abs=1e-6)
        assert np.isnan(mix_out[2])

    def test_60min_and_24h_intervals(self):
        t0 = pd.Timestamp("2025-06-15 10:00:00")
        t_60m = pd.Timestamp("2025-06-15 11:00:00")
        t_24h = pd.Timestamp("2025-06-16 10:00:00")
        for unit in ("s", "ms", "us", "ns"):
            s = pd.Series([t0, t_60m, t_24h], dtype=f"datetime64[{unit}]")
            sec = timestamps_to_unix_seconds(s)
            assert sec[1] - sec[0] == pytest.approx(3600.0, abs=1e-6)
            assert sec[2] - sec[0] == pytest.approx(86400.0, abs=1e-6)

    def test_combine_date_time_produces_true_seconds(self):
        dates = pd.Series(["2025-04-01", "2025-04-01", "2025-04-02", None])
        times = pd.Series(["00:00:00", "01:00:00", "00:00:00", "12:00:00"])
        dt = combine_date_time(dates, times)
        sec = timestamps_to_unix_seconds(dt)
        assert sec[1] - sec[0] == pytest.approx(3600.0, abs=1e-6)
        assert sec[2] - sec[0] == pytest.approx(86400.0, abs=1e-6)
        assert np.isnan(sec[3])

    def test_empty_input(self):
        out = timestamps_to_unix_seconds(pd.Series([], dtype="datetime64[ns]"))
        assert len(out) == 0
