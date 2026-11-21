"""Public TDM export contracts and KSAT A2 conformance."""

from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import UUID

import numpy as np
import pytest
import tychonic as tc

CONTACT = UUID(int=1)
STATION = tc.GroundStation("ant/1", 39.613621, -104.675963, 1813.56)
HEADER = tc.TdmMetadata(
    originator="KSAT",
    creation_epoch="2005-10-16T11:12:23Z",
    spacecraft_participant="1964-123A",
    antenna_participants={"ant/1": "H16", "ant2": "H17", "ant3": "H18"},
)
SETTINGS = tc.TdmBatchMetadata(
    receive_band="X",
    tracking_mode="AUTO",
    second_antenna_id="ant2",
    integration_interval_s=1.0,
    integration_ref="END",
)
A2_COMMENTS = (
    "Ground antenna: H16 Aurora, Colorado, USA",
    "WGS84 coordinates: lat=39.613621, long=-104.675963, alt=1813.56",
    "ECEF coordinates: X=-1246890.058, Y=-4760998.779, Z=4046185.863",
    "Pedestal offset: Lg=4.331230 meters",
    "X-band TLT calibration date: 15 NOV 2023",
    "Spacecraft: Apollo 42",
    "COSPAR: 1964-123A Catalog: 987654321",
)


def test_ksat_a2_exact_bytes(tmp_path):
    start = datetime(2005, 10, 16, 11, 12, 23, 987654, tzinfo=UTC)
    epochs = [
        (start + i * timedelta(microseconds=999987)).isoformat() for i in range(15)
    ]
    offset = np.arange(15) * 0.000478128
    job = tc.JobData(UUID(int=7), tdm_metadata=replace(HEADER, comments=A2_COMMENTS))
    # Supply batches out of order and split the SCAN period across two batches.
    for a, b, mode in [
        (14, 15, "PROGRAM"),
        (5, 8, "SCAN"),
        (0, 5, "PROGRAM"),
        (11, 14, "AUTO"),
        (8, 11, "SCAN"),
    ]:
        job.add_joint(
            tc.ObservationBatch(
                samples=tc.ContactSamples(CONTACT, STATION, epochs[a:b]),
                azimuth_rad=np.deg2rad(12.345 + offset[a:b]),
                elevation_rad=np.deg2rad(47.892 + offset[a:b]),
                covariance=np.eye(2),
                tdm_metadata=tc.TdmBatchMetadata(receive_band="X", tracking_mode=mode),
            )
        )
    expected = (Path(__file__).parent / "data/ksat_a2.tdm").read_bytes()
    assert job.to_ccsds_tdm()[CONTACT, "ant/1", "angles"].encode() == expected
    (path,) = job.export_to_ccsds_tdm(tmp_path, products="angles")
    assert path.read_bytes() == expected


def mixed_batch():
    samples = tc.ContactSamples(
        CONTACT,
        STATION,
        ["2024-01-01T12:00:01Z", "2024-01-01T12:00:00Z", "2024-01-01T13:00:00+01:00"],
        carrier_hz=2.2e9,
    )
    return tc.ObservationBatch(
        samples=samples,
        covariance=np.eye(5),
        doppler_hz=np.array([10, -10, 0]),
        differential_doppler_hz=np.array([-5, 5, 0]),
        phase_difference_rad=np.zeros(3),
        azimuth_rad=np.array([1, 2, 3]),
        elevation_rad=np.zeros(3),
        phase_baseline_enu_m=np.ones(3),
        differential_baseline_enu_m=np.ones(3),
        tdm_metadata=SETTINGS,
    )


def values(text, keyword):
    return [
        float(line.split()[-1])
        for line in text.splitlines()
        if line.startswith(f"{keyword} = ")
    ]


def test_mixed_products_and_path_sign(tmp_path):
    job = tc.JobData(UUID(int=7), tdm_metadata=HEADER)
    batch = mixed_batch()
    job.add_joint(batch)
    other = replace(batch.samples, contact_id=UUID(int=22), carrier_hz=4.4e9)
    job.add_doppler(other, batch.doppler_hz, sigma_hz=0.1)
    docs = job.to_ccsds_tdm()
    primary = (CONTACT, "ant/1")
    assert set(docs) == {
        (*primary, "angles"),
        (*primary, "range_rate"),
        (*primary, "fdoa"),
        (other.contact_id, "ant/1", "range_rate"),
    }
    rr = values(docs[*primary, "range_rate"], "DOPPLER_INSTANTANEOUS")
    np.testing.assert_allclose(rr, np.array([10, 0, -10]) * 299792.458 / 2.2e9)
    assert values(
        docs[other.contact_id, "ant/1", "range_rate"], "DOPPLER_INSTANTANEOUS"
    ) == [v / 2 for v in rr]
    np.testing.assert_allclose(
        values(docs[*primary, "angles"], "ANGLE_1"), np.rad2deg([2, 3, 1])
    )

    fdoa = docs[*primary, "fdoa"]
    fields = dict(line.split(" = ", 1) for line in fdoa.splitlines() if " = " in line)
    assert fields["MODE"] == "SINGLE_DIFF"
    assert fields["RECEIVE_BAND"] == "X"
    assert fields["TIMETAG_REF"] == "RECEIVE"
    assert fields["INTEGRATION_INTERVAL"] == "1.0"
    assert fields["INTEGRATION_REF"] == "END"
    measured_shifts = {"H16": np.array([-10, 0, 10]), "H17": np.array([-15, 0, 15])}

    def received_on(path):
        transmitter, receiver = fields[path].split(",")
        assert fields[f"PARTICIPANT_{transmitter}"] == HEADER.spacecraft_participant
        return measured_shifts[fields[f"PARTICIPANT_{receiver}"]]

    np.testing.assert_array_equal(
        values(fdoa, "RECEIVE_FREQ"), received_on("PATH_2") - received_on("PATH_1")
    )
    assert list(tmp_path.iterdir()) == []
    paths = job.export_to_ccsds_tdm(tmp_path, products=("angles", "range_rate", "fdoa"))
    assert {path.read_text() for path in paths} == set(docs.values())
    assert (tmp_path / f"{CONTACT}_ant%2F1.tdm").exists()


def test_fdoa_segment_metadata_and_leap_second():
    job = tc.JobData(UUID(int=7), tdm_metadata=HEADER)
    configs = [
        SETTINGS,
        replace(SETTINGS, second_antenna_id="ant3"),
        replace(SETTINGS, receive_band="S"),
        replace(SETTINGS, integration_interval_s=2.0),
        replace(SETTINGS, integration_ref="START"),
    ]
    for i, settings in enumerate(configs):
        samples = tc.ContactSamples(
            CONTACT, STATION, [f"2016-12-31T23:59:{56 + i}Z"], carrier_hz=2.2e9
        )
        job.add_differential_doppler(
            samples,
            np.array([i]),
            baseline_enu_m=np.ones(3),
            sigma_hz=1,
            tdm_metadata=settings,
        )
    (text,) = job.to_ccsds_tdm().values()
    assert text.count("META_START") == 5
    assert "PARTICIPANT_3 = H18" in text
    assert "RECEIVE_FREQ = 2016-12-31T23:59:60    4.0" in text


@pytest.mark.parametrize(
    ("field", "value", "product"),
    [
        ("tracking_mode", None, "angles"),
        ("receive_band", None, "angles"),
        ("second_antenna_id", None, "fdoa"),
        ("second_antenna_id", "ant/1", "fdoa"),
        ("integration_interval_s", 0, "fdoa"),
        ("integration_interval_s", np.nan, "fdoa"),
        ("integration_ref", None, "fdoa"),
        ("receive_band", "X\nDATA_START", "fdoa"),
    ],
)
def test_validate_selected_metadata_only(tmp_path, field, value, product):
    batch = replace(mixed_batch(), tdm_metadata=replace(SETTINGS, **{field: value}))
    job = tc.JobData(UUID(int=7), tdm_metadata=HEADER)
    job.add_joint(batch)
    with pytest.raises(ValueError, match=f"batch 0 .*{field}"):
        job.export_to_ccsds_tdm(tmp_path, products=("range_rate", product))
    assert list(tmp_path.iterdir()) == []
    (path,) = job.export_to_ccsds_tdm(tmp_path, originator="Telemetry")
    assert "ORIGINATOR = Telemetry" in path.read_text()
    assert job.tdm_metadata.originator == "KSAT"


def test_phase_and_empty_selection():
    job = tc.JobData(UUID(int=7))
    batch = mixed_batch()
    job.add_phase_difference(
        batch.samples,
        batch.phase_difference_rad,
        baseline_enu_m=np.ones(3),
        sigma_rad=1,
    )
    assert job.to_ccsds_tdm() == {}
    with pytest.raises(NotImplementedError, match="phase_difference"):
        job.to_ccsds_tdm(products="phase_difference")
    job.add_joint(batch)
    assert job.to_ccsds_tdm(products=[]) == {}
    with pytest.raises(ValueError, match="batch 1 .*tdm_metadata"):
        job.to_ccsds_tdm()
    with pytest.raises(ValueError, match="unknown TDM product"):
        job.to_ccsds_tdm(products="velocity")


def test_file_collision_rolls_back(tmp_path, monkeypatch):
    import os

    job = tc.JobData(UUID(int=7), tdm_metadata=HEADER)
    job.add_joint(mixed_batch())
    path = tmp_path / f"angles_{CONTACT}_ant%2F1.tdm"
    real_link = os.link

    def concurrent_create(source, dest):
        if dest == path:
            path.write_text("other writer")
        real_link(source, dest)

    monkeypatch.setattr(os, "link", concurrent_create)
    with pytest.raises(FileExistsError):
        job.export_to_ccsds_tdm(tmp_path, products=["range_rate", "angles"])
    assert list(tmp_path.iterdir()) == [path]
    assert path.read_text() == "other writer"
