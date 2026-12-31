"""El header LAS 1.2 y sus VLRs, contra bytes armados desde la especificación."""

import subprocess
import sys
import tracemalloc

import pytest
from las_builder import build_las, build_vlr

from vispyx import lidar

# El header por defecto de `las_builder`, escrito a mano en hexadecimal. Es lo que
# impide que el constructor y el lector compartan un error.
GOLDEN = bytes.fromhex(
    "4c415346"                          # LASF
    "0201" "0100"                       # file source ID 258, global encoding 1
    "101112131415161718191a1b1c1d1e1f"  # GUID
    "01" "02"                           # versión 1.2
    "5343414e4e4552" + "00" * 25 +      # SCANNER
    "4255494c444552" + "00" * 25 +      # BUILDER
    "2d00" "ea07"                       # día 45 de 2026
    "e300" "e3000000" "00000000"        # header 227, puntos en 227, 0 VLRs
    "03" "2200" "00000000"              # formato 3, 34 bytes, 0 puntos
    "0b000000" "0c000000" "0d000000" "0e000000" "0f000000"
    "000000000000e03f" "000000000000d03f" "000000000000c03f"  # 0.5, 0.25, 0.125
    "0000000000005940" "0000000000006940" "0000000000c07240"  # 100, 200, 300
    "0000000000001840" "000000000000f03f"                     # x: max 6, min 1
    "0000000000001440" "0000000000000040"                     # y: max 5, min 2
    "0000000000001040" "0000000000000840"                     # z: max 4, min 3
)


@pytest.fixture
def read(tmp_path):
    def _read(data):
        path = tmp_path / "cloud.las"
        path.write_bytes(data)
        return lidar.read_header(path)

    return _read


def test_builder_matches_the_handwritten_header():
    assert len(GOLDEN) == 227
    assert build_las() == GOLDEN


def test_every_fixed_field(read):
    header = read(GOLDEN)

    assert header == lidar.LasHeader(
        file_source_id=258,
        global_encoding=1,
        project_id=bytes(range(16, 32)),
        version=(1, 2),
        system_identifier_raw=b"SCANNER" + b"\0" * 25,
        generating_software_raw=b"BUILDER" + b"\0" * 25,
        creation_day=45,
        creation_year=2026,
        header_size=227,
        offset_to_points=227,
        point_format=3,
        point_record_length=34,
        point_count=0,
        points_by_return=(11, 12, 13, 14, 15),
        scales=(0.5, 0.25, 0.125),
        offsets=(100.0, 200.0, 300.0),
        mins=(1.0, 2.0, 3.0),
        maxs=(6.0, 5.0, 4.0),
        vlrs=(),
        extra_header=b"",
        vlr_padding=b"",
    )
    assert header.system_identifier == "SCANNER"
    assert header.generating_software == "BUILDER"


def test_accepts_a_string_path(tmp_path):
    path = tmp_path / "cloud.las"
    path.write_bytes(GOLDEN)

    assert lidar.read_header(str(path)).point_format == 3


@pytest.mark.parametrize("point_format", [0, 1, 2, 3])
def test_supported_point_formats(read, point_format):
    assert read(build_las(point_format=point_format)).point_format == point_format


def test_unsigned_fields_reach_their_maximum(read):
    header = read(build_las(file_source_id=65535, point_count=4294967295))

    assert header.file_source_id == 65535
    assert header.point_count == 4294967295


def test_two_vlrs(read):
    header = read(build_las(vlrs=[
        build_vlr(b"LASF_Projection", 34735, b"GeoTIFF keys", b"\x01\x02\x03", reserved=43707),
        build_vlr(b"SIXTEEN_LETTERS_", 7, b"", b""),
    ]))

    first, second = header.vlrs
    assert first == lidar.Vlr(
        reserved=43707,
        user_id_raw=b"LASF_Projection\0",
        record_id=34735,
        description_raw=b"GeoTIFF keys" + b"\0" * 20,
        data=b"\x01\x02\x03",
    )
    assert (first.user_id, first.description) == ("LASF_Projection", "GeoTIFF keys")
    assert (second.user_id, second.record_id, second.data) == ("SIXTEEN_LETTERS_", 7, b"")


def test_text_ends_at_the_first_null_but_the_raw_bytes_survive(read):
    raw = b"ALS50\0garbage" + b"\0" * 19

    header = read(build_las(system_identifier=raw))

    assert header.system_identifier == "ALS50"
    assert header.system_identifier_raw == raw


def test_undescribed_bytes_are_kept(read):
    header = read(build_las(
        extra_header=b"HEAD", vlrs=[build_vlr(b"A", 1, b"B", b"data")], padding=b"PAD", points=b"POINTS",
    ))

    assert header.extra_header == b"HEAD"
    assert header.vlrs[0].data == b"data"
    assert header.vlr_padding == b"PAD"


def test_truncated_points_do_not_matter(read):
    assert read(build_las(point_count=1000, points=b"\0" * 5)).point_count == 1000


@pytest.mark.parametrize("offset_to_points", [227, 226])
def test_points_are_never_loaded(tmp_path, offset_to_points):
    path = tmp_path / "big.las"
    path.write_bytes(build_las(offset_to_points=offset_to_points))
    with open(path, "r+b") as file:
        file.truncate(20_000_000)  # disperso: no ocupa 20 MB en disco

    tracemalloc.start()
    try:
        lidar.read_header(path)
    except ValueError:
        assert offset_to_points == 226
    finally:
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()

    assert peak < 1_000_000


@pytest.mark.parametrize("fields, message", [
    ({"signature": b"LASX"}, r"not a LAS file: expected signature b'LASF', found b'LASX'"),
    ({"version_minor": 4}, r"unsupported LAS version 1\.4; expected 1\.2"),
    ({"version_major": 2}, r"unsupported LAS version 2\.2; expected 1\.2"),
    ({"point_format": 4}, r"unsupported point format 4; expected 0, 1, 2 or 3"),
    ({"point_format": 0x83}, r"invalid LAZ file: it has no laszip VLR"),
    ({"header_size": 226}, r"invalid header size 226; expected at least 227"),
    ({"offset_to_points": 226}, r"invalid offset to point data 226: it falls inside the 227-byte header"),
    ({"offset_to_points": 228}, r"invalid offset to point data 228: the file has only 227 bytes"),
    ({"offset_to_points": 4294967295}, r"the file has only 227 bytes"),
    ({"vlr_count": 1}, r"VLR 1 of 1 runs past the start of the point data"),
    ({"vlr_count": 4294967295}, r"VLR 1 of 4294967295 runs past"),
])
def test_invalid_fields(read, fields, message):
    with pytest.raises(ValueError, match=message):
        read(build_las(**fields))


def test_vlr_content_past_the_points(read):
    good = build_vlr(b"A", 1, b"", b"1234")
    long = build_vlr(b"B", 2, b"", b"1234", length=5)

    with pytest.raises(ValueError, match="VLR 2 of 2 runs past the start of the point data"):
        read(build_las(vlrs=[good, long], points=b"\0" * 34))


def test_empty_file(read):
    with pytest.raises(ValueError, match="not a LAS file: expected signature b'LASF', found b''"):
        read(b"")


def test_short_header(read):
    with pytest.raises(ValueError, match="truncated LAS header: expected 227 bytes, found 226"):
        read(GOLDEN[:226])


def test_every_truncation_is_a_value_error(read):
    data = build_las(extra_header=b"HEAD", vlrs=[build_vlr(b"A", 1, b"B", b"data")], padding=b"PAD")

    for length in range(len(data)):
        with pytest.raises(ValueError):
            read(data[:length])
    read(data)


def test_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        lidar.read_header(tmp_path / "missing.las")


def test_importing_vispyx_does_not_load_lidar():
    code = "import sys, vispyx; sys.exit('vispyx.lidar' in sys.modules)"

    assert subprocess.run([sys.executable, "-c", code]).returncode == 0
