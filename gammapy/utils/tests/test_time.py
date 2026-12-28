# Licensed under a 3-clause BSD style license - see LICENSE.rst
from numpy.testing import assert_allclose
import pytest
from astropy.time import Time, TimeDelta
import astropy.units as u
from gammapy.utils.time import (
    absolute_time,
    extract_time_info,
    time_to_fits,
    time_to_fits_header,
    time_ref_from_dict,
    time_ref_to_dict,
    time_relative_to_ref,
    unique_time_info,
)


def test_time_to_fits():
    time = Time("2001-01-01T00:00:00")
    fits_time_simple = time_to_fits(time)

    epoch = Time(10000, format="mjd", scale="tt")

    fits_time_epoch = time_to_fits(time, epoch)
    fits_time_unit = time_to_fits(time, unit=u.d)

    assert_allclose(fits_time_simple, 4.485024e09 * u.s)
    assert_allclose(fits_time_epoch, 3.621024e09 * u.s)
    assert_allclose(fits_time_unit, 51910.000743 * u.d)


def test_time_to_fits_header():
    time = Time("2001-01-01T00:00:00")
    fits_header_value, fits_header_unit = time_to_fits_header(time)
    assert_allclose(fits_header_value, 4.485024e09)
    assert fits_header_unit == "s"


def test_time_ref_from_dict():
    d = dict(MJDREFI=51910, MJDREFF=0.00074287036841269583)
    mjd = d["MJDREFF"] + d["MJDREFI"]

    time = time_ref_from_dict(d)
    assert time.format == "mjd"
    assert time.scale == "tt"
    assert_allclose(time.mjd, mjd)


@pytest.mark.parametrize(
    ("offset", "unit", "seconds"),
    [(0, "s", 0), (2.5, "s", 2.5), (-2, "d", -172800)],
)
def test_time_ref_from_dict_timezero(offset, unit, seconds):
    base = dict(MJDREFI=51910, MJDREFF=0.00074287036841269583, TIMESYS="tt")
    expected = time_ref_from_dict(base) + seconds * u.s
    meta = dict(base, TIMEZERO=offset, TIMEUNIT=unit)
    actual = time_ref_from_dict(meta)

    assert abs((actual - expected).to_value("s")) < 1e-9
    delta = time_relative_to_ref(expected + 4 * u.s, meta)
    assert_allclose(delta.to_value("s"), 4, atol=1e-9)
    assert abs((absolute_time(delta, meta) - (expected + 4 * u.s)).to_value("s")) < 1e-6


def test_time_ref_from_dict_timezero_default_unit():
    base = dict(MJDREFI=51910, MJDREFF=0)
    assert (
        abs(
            (
                time_ref_from_dict(dict(base, TIMEZERO=3)) - time_ref_from_dict(base)
            ).to_value("s")
            - 3
        )
        < 1e-9
    )


def test_time_ref_to_dict():
    time = Time("2001-01-01T00:00:00")

    d = time_ref_to_dict(time)

    assert set(d) == {"MJDREFI", "MJDREFF", "TIMESYS"}
    assert d["MJDREFI"] == 51910
    assert_allclose(d["MJDREFF"], 0.00074287036841269583)
    assert d["TIMESYS"] == "tt"


def test_time_relative_to_ref():
    time_ref_dict = dict(MJDREFI=500, MJDREFF=0.5)
    time_ref = time_ref_from_dict(time_ref_dict)
    delta_time_1sec = TimeDelta(1.0, format="sec")
    time = time_ref + delta_time_1sec

    delta_time = time_relative_to_ref(time, time_ref_dict)

    assert_allclose(delta_time.sec, delta_time_1sec.sec)


def test_absolute_time():
    time_ref_dict = dict(MJDREFI=51000, MJDREFF=0.5)
    time_ref = time_ref_from_dict(time_ref_dict)
    delta_time_1sec = TimeDelta(1.0, format="sec")
    time = time_ref + delta_time_1sec

    abs_time = absolute_time(delta_time_1sec, time_ref_dict)

    assert abs_time.value == time.utc.isot


def test_extract_time_info():
    dd = dict(MJDREFI=1, MJDREFF=2, TIMEUNIT=3, TIMESYS=4, TIMEREF=5, TELESCOPE="IACT")
    time_row = extract_time_info(dd)

    assert time_row["TIMESYS"] == 4


def test_check_time_info():
    rows = [
        dict(MJDREFI=1, MJDREFF=2, TIMEUNIT=3, TIMESYS=4, TIMEREF=5),
        dict(MJDREFI=1, MJDREFF=2, TIMEUNIT=5, TIMESYS=4, TIMEREF=5),
    ]

    assert unique_time_info(rows) is False


def test_time_info_timezero():
    base = dict(MJDREFI=51910, MJDREFF=0, TIMEUNIT="s", TIMESYS="tt", TIMEREF="LOCAL")
    default = extract_time_info(base)
    explicit = extract_time_info(dict(base, TIMEZERO=0))
    shifted = extract_time_info(dict(base, TIMEZERO=2))
    assert unique_time_info([default, explicit])
    assert not unique_time_info([default, shifted])
