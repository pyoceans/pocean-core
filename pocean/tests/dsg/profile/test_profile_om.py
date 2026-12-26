import logging
import os
import tempfile
import unittest

import numpy as np
import pandas as pd
from dateutil.parser import parse as dtparse

from pocean import logger
from pocean.dsg import OrthogonalMultidimensionalProfile
from pocean.tests.dsg.test_new import test_is_mine

logger.level = logging.INFO
logger.handlers = [logging.StreamHandler()]


class TestOrthogonalMultidimensionalProfile(unittest.TestCase):
    def setUp(self):
        self.single = os.path.join(os.path.dirname(__file__), "resources", "om-single.nc")
        self.multi = os.path.join(os.path.dirname(__file__), "resources", "om-multiple.nc")
        self.survey = os.path.join(os.path.dirname(__file__), "resources", "om-1dy11.nc")

    def test_omp_load(self):
        OrthogonalMultidimensionalProfile(self.single).close()
        OrthogonalMultidimensionalProfile(self.multi).close()

    def test_omp_dataframe(self):
        for source, unique_dims in [
            (self.single, False),
            (self.multi, False),
            (self.multi, True),
            (self.survey, False),
        ]:
            with (
                self.subTest(source=source, unique_dims=unique_dims),
                tempfile.TemporaryDirectory() as tmp,
            ):
                with OrthogonalMultidimensionalProfile(source) as ncd:
                    expected = ncd.to_dataframe()
                output = os.path.join(tmp, "profiles.nc")
                with OrthogonalMultidimensionalProfile.from_dataframe(
                    expected, output, unique_dims=unique_dims
                ) as result:
                    suffix = "_dim" if unique_dims else ""
                    assert result.variables["z"].dimensions == (f"z{suffix}",)
                    assert result.variables["temperature"].dimensions == (
                        f"profile{suffix}",
                        f"z{suffix}",
                    )
                    actual = result.to_dataframe()
                test_is_mine(OrthogonalMultidimensionalProfile, output)
                pd.testing.assert_frame_equal(
                    actual.reset_index(drop=True), expected.reset_index(drop=True)
                )

    def test_omp_sparse_levels(self):
        df = pd.DataFrame(
            {
                "cast": pd.Categorical(["B", "A", "B"]),
                "t": pd.to_datetime(["2020-01-02", "2020-01-01", "2020-01-02"], utc=True),
                "x": [1.0, 2.0, 1.0],
                "y": [3.0, 4.0, 3.0],
                "pressure": [20, 10, 0],
                "water temp": [0.0, 9.0, 4.0],
                "quality": pd.Series([1, 0, None], dtype="Int16"),
                "notes": ["ok", None, "surface"],
            }
        )
        original = df.copy()
        with tempfile.TemporaryDirectory() as tmp:
            output = os.path.join(tmp, "casts.nc")
            with OrthogonalMultidimensionalProfile.from_dataframe(
                df,
                output,
                axes={"profile": "cast", "z": "pressure"},
                attributes={
                    "t": {"units": "hours since 2020-01-01"},
                    "pressure": {"units": "dbar"},
                    "water_temp": {"_FillValue": -999.0, "units": "degree_C"},
                    "quality": {"_FillValue": -1},
                },
                unlimited=True,
            ) as result:
                assert result.dimensions["cast"].isunlimited()
                assert result.variables["cast"][:].tolist() == ["B", "A"]
                assert result.variables["t"][:].tolist() == [24, 0]
                assert result.variables["pressure"][:].tolist() == [0, 10, 20]
                assert result.variables["pressure"].units == "dbar"
                temp = result.variables["water_temp"]
                assert temp.coordinates == "t pressure x y"
                assert temp._FillValue == -999.0
                assert result.variables["quality"][:].tolist() == [[None, None, 1], [None, 0, None]]
                saved = result.to_dataframe(axes={"profile": "cast", "z": "pressure"})
                assert saved["pressure"].tolist() == [0, 20, 10]
                assert saved["notes"].fillna("-").tolist() == ["surface", "ok", "-"]
                assert temp[:].tolist() == [[4, None, 0], [None, 9, None]]
            test_is_mine(OrthogonalMultidimensionalProfile, output)
        pd.testing.assert_frame_equal(df, original)

    def test_omp_invalid_profiles(self):
        with OrthogonalMultidimensionalProfile(self.single) as ncd:
            df = ncd.to_dataframe()
        with tempfile.TemporaryDirectory() as tmp:
            output = os.path.join(tmp, "invalid.nc")
            for invalid, error in [
                (pd.concat([df, df.iloc[:1]]), "duplicate"),
                (df.assign(x=np.arange(len(df))), "single time and location"),
                (df.assign(z=np.nan), "level"),
                (df.assign(**{"a b": 0, "a_b": 1}), "Conflicting"),
            ]:
                with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                    OrthogonalMultidimensionalProfile.from_dataframe(invalid, output)
                assert not os.path.exists(output)

    def test_omp_calculated_metadata(self):
        with OrthogonalMultidimensionalProfile(self.single) as ncd:
            s = ncd.calculated_metadata()
            assert s.min_t == dtparse("2005-07-09 01:48:00")
            assert s.max_t == dtparse("2005-07-09 01:48:00")
            assert np.isclose(s.profiles[1].min_z, 0.0)
            assert np.isclose(s.profiles[1].max_z, 96.06)
            assert s.profiles[1].t == dtparse("2005-07-09 01:48:00")
            assert np.isclose(s.profiles[1].x, -149.3582)
            assert np.isclose(s.profiles[1].y, 60.0248)

        with OrthogonalMultidimensionalProfile(self.multi) as ncd:
            m = ncd.calculated_metadata()
            assert m.min_t == dtparse("2005-09-10 07:08:00")
            assert m.max_t == dtparse("2005-09-14 17:27:00")
            assert len(m.profiles.keys()) == 35
            assert np.isclose(m.profiles[2].min_z, 0.0)
            assert np.isclose(m.profiles[2].max_z, 499.69)
            assert m.profiles[2].t == dtparse("2005-09-10 07:08:00")
            assert np.isclose(m.profiles[2].x, -148.2182)
            assert np.isclose(m.profiles[2].y, 58.5395)

            assert np.isclose(m.profiles[37].min_z, 0.0)
            assert np.isclose(m.profiles[37].max_z, 292.01001)
            assert m.profiles[37].t == dtparse("2005-09-14 17:27:00")
            assert np.isclose(m.profiles[37].x, -149.468)
            assert np.isclose(m.profiles[37].y, 60.01)

    def test_json_attributes(self):
        ds = os.path.join(os.path.dirname(__file__), "resources", "om-1dy11.nc")
        om = OrthogonalMultidimensionalProfile(ds)
        om.to_dataframe()
        om.json_attributes()
        om.close()
