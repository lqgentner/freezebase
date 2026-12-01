"""Tests for freezebase.vrt VRT generation."""

from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING
from xml.etree import ElementTree as ET

import numpy as np
import pytest
import rasterio
from rasterio.enums import ColorInterp, Resampling
from rasterio.transform import Affine, from_origin
from rasterio.vrt import WarpedVRT

from freezebase.raster import rasterio_open
from freezebase.vrt import (
    PixelFunction,
    build_vrt_mosaic,
    create_decibel_vrt,
    create_rgb_vrt,
    create_rgba_vrt,
    create_warped_vrt,
    derive,
    from_raster,
    mosaic,
    reproject,
    stack,
)
from freezebase.vrt._model import _nodata_equal

if TYPE_CHECKING:
    from upath import UPath

WIDTH, HEIGHT = 6, 4

# These tests keep the deprecated builders working; TestDeprecations checks the warnings.
pytestmark = pytest.mark.filterwarnings(
    r"ignore:freezebase\.vrt\.\w+ is deprecated:DeprecationWarning"
)


def find(element: ET.Element, path: str) -> ET.Element:
    """Return the descendant at ``path``, failing the test if it is absent."""
    found = element.find(path)
    assert found is not None, f"no element at {path!r}"
    return found


def make_tiff(
    path: Path,
    *,
    origin: tuple[float, float] = (500000, 5200000),
    fill: float | None = None,
    dtype: str = "float32",
    count: int = 1,
    nodata: float | None = np.nan,
    transform: Affine | None = None,
    crs: str = "EPSG:32632",
) -> None:
    rng = np.random.default_rng(0)
    if fill is not None:
        data = np.full((HEIGHT, WIDTH), fill, dtype=dtype)
    else:
        data = rng.random((HEIGHT, WIDTH)).astype(dtype)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=WIDTH,
        height=HEIGHT,
        count=count,
        dtype=dtype,
        crs=crs,
        transform=transform if transform is not None else from_origin(*origin, 10, 10),
        nodata=nodata,
    ) as dst:
        for band in range(1, count + 1):
            dst.write(data, band)
        dst.set_band_description(1, "VV")


def make_uint16_tiff(path: Path, *, count: int = 1, nodata: int | None = 0) -> np.ndarray:
    """Write a uint16 GTiff whose first pixel is 0; return band 1's data."""
    data = np.arange(1, WIDTH * HEIGHT + 1, dtype="uint16").reshape(HEIGHT, WIDTH)
    data[0, 0] = 0
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=WIDTH,
        height=HEIGHT,
        count=count,
        dtype="uint16",
        crs="EPSG:32632",
        transform=from_origin(500000, 5200000, 10, 10),
        nodata=nodata,
    ) as dst:
        for band in range(1, count + 1):
            dst.write(data * band, band)
    return data


@pytest.fixture
def vv_tiff(tmp_path: Path) -> Path:
    path = tmp_path / "vv.tif"
    make_tiff(path)
    return path


@pytest.fixture
def vh_tiff(tmp_path: Path) -> Path:
    path = tmp_path / "vh.tif"
    make_tiff(path)
    return path


class TestDecibelVrt:
    def test_creates_valid_vrt(self, vv_tiff: Path, tmp_path: Path) -> None:
        vrt_path = tmp_path / "vv_db.vrt"

        create_decibel_vrt(vv_tiff, vrt_path)

        root = ET.parse(vrt_path).getroot()  # noqa: S314 -- parsing our own just-written fixture
        assert root.get("rasterXSize") == str(WIDTH)
        assert root.get("rasterYSize") == str(HEIGHT)
        band = root.find("VRTRasterBand")
        assert band is not None
        assert band.findtext("PixelFunctionType") == "dB"
        assert find(band, "PixelFunctionArguments").get("fact") == "10"

        # GDAL must be able to open the derived VRT
        with rasterio.open(vrt_path) as src:
            assert src.width == WIDTH
            assert src.crs.to_epsg() == 32632

    def test_amplitude_uses_factor_20(self, vv_tiff: Path, tmp_path: Path) -> None:
        vrt_path = tmp_path / "vv_db.vrt"

        create_decibel_vrt(vv_tiff, vrt_path, from_intensity=False)

        root = ET.parse(vrt_path).getroot()  # noqa: S314 -- parsing our own just-written fixture
        assert find(root, "VRTRasterBand/PixelFunctionArguments").get("fact") == "20"

    def test_source_referenced_relative(self, vv_tiff: Path, tmp_path: Path) -> None:
        vrt_path = tmp_path / "vv_db.vrt"

        create_decibel_vrt(vv_tiff, vrt_path)

        root = ET.parse(vrt_path).getroot()  # noqa: S314 -- parsing our own just-written fixture
        source = find(root, "VRTRasterBand/ComplexSource/SourceFilename")
        assert source.text == "vv.tif"
        assert source.get("relativeToVRT") == "1"

    def test_decibel_of_nonnan_nodata_is_nodata(self, tmp_path: Path) -> None:
        src_path = tmp_path / "counts.tif"
        data = np.arange(1, WIDTH * HEIGHT + 1, dtype="uint16").reshape(HEIGHT, WIDTH)
        data[0, 0] = 0
        with rasterio.open(
            src_path,
            "w",
            driver="GTiff",
            width=WIDTH,
            height=HEIGHT,
            count=1,
            dtype="uint16",
            crs="EPSG:32632",
            transform=from_origin(500000, 5200000, 10, 10),
            nodata=0,
        ) as dst:
            dst.write(data, 1)
        vrt_path = tmp_path / "counts_db.vrt"

        create_decibel_vrt(src_path, vrt_path)

        with rasterio.open(vrt_path) as src:
            out = src.read(1)
        assert np.isnan(out[0, 0])
        assert np.isfinite(out[0, 1:]).all()

    def test_reads_band_one_only(self, tmp_path: Path) -> None:
        src_path = tmp_path / "two.tif"
        data = make_uint16_tiff(src_path, count=2)
        vrt_path = tmp_path / "two_db.vrt"

        create_decibel_vrt(src_path, vrt_path)

        with rasterio.open(vrt_path) as src:
            assert src.count == 1
            out = src.read(1)
        np.testing.assert_allclose(out[0, 1:], 10 * np.log10(data[0, 1:]), rtol=1e-5)


class TestRgbVrt:
    def test_rejects_south_up_inputs(self, tmp_path: Path) -> None:
        south_up = Affine(10, 0, 500000, 0, 10, 5200000)
        vv_path, vh_path = tmp_path / "vv.tif", tmp_path / "vh.tif"
        make_tiff(vv_path, transform=south_up)
        make_tiff(vh_path, transform=south_up)

        with pytest.raises(ValueError, match="south-up"):
            create_rgb_vrt(vv_path, vh_path, tmp_path / "rgb.vrt")

    def test_reads_band_one_of_multiband_inputs(self, tmp_path: Path) -> None:
        vv_path, vh_path = tmp_path / "vv.tif", tmp_path / "vh.tif"
        data = make_uint16_tiff(vv_path, count=2, nodata=None)
        make_uint16_tiff(vh_path, count=2, nodata=None)
        vrt_path = tmp_path / "rgb.vrt"

        create_rgb_vrt(vv_path, vh_path, vrt_path)

        with rasterio.open(vrt_path) as src:
            assert src.count == 3
            np.testing.assert_array_equal(src.read(1), data)

    def test_uint16_inputs_stay_float32_with_nan_nodata(self, tmp_path: Path) -> None:
        vv_path, vh_path = tmp_path / "vv.tif", tmp_path / "vh.tif"
        data = make_uint16_tiff(vv_path)
        make_uint16_tiff(vh_path)
        vrt_path = tmp_path / "rgb.vrt"

        create_rgb_vrt(vv_path, vh_path, vrt_path)

        with rasterio.open(vrt_path) as src:
            assert src.dtypes == ("float32",) * 3
            assert all(v is not None and np.isnan(v) for v in src.nodatavals)
            # The inputs' own nodata is not applied, so the zero pixel stays 0.
            red = src.read(1)
        assert red[0, 0] == 0
        np.testing.assert_array_equal(red, data.astype("float32"))

    def test_linear_scale_band_layout(
        self,
        vv_tiff: Path,
        vh_tiff: Path,
        tmp_path: Path,
    ) -> None:
        vrt_path = tmp_path / "rgb.vrt"

        create_rgb_vrt(vv_tiff, vh_tiff, vrt_path)

        root = ET.parse(vrt_path).getroot()  # noqa: S314 -- parsing our own just-written fixture
        bands = root.findall("VRTRasterBand")
        assert [b.findtext("Description") for b in bands] == ["VV", "VH", "VV/VH"]
        assert bands[2].findtext("PixelFunctionType") == "div"

        with rasterio.open(vrt_path) as src:
            assert src.count == 3

    def test_decibel_scale_band_layout(
        self,
        vv_tiff: Path,
        vh_tiff: Path,
        tmp_path: Path,
    ) -> None:
        vrt_path = tmp_path / "rgb.vrt"

        create_rgb_vrt(vv_tiff, vh_tiff, vrt_path, decibel_scale=True)

        root = ET.parse(vrt_path).getroot()  # noqa: S314 -- parsing our own just-written fixture
        bands = root.findall("VRTRasterBand")
        assert [b.findtext("Description") for b in bands] == ["VV_dB", "VH_dB", "VV_dB-VH_dB"]
        assert bands[2].findtext("PixelFunctionType") == "diff"

    def test_rejects_mismatched_dimensions(self, vv_tiff: Path, tmp_path: Path) -> None:
        vh_path = tmp_path / "vh_big.tif"
        with rasterio.open(
            vh_path,
            "w",
            driver="GTiff",
            width=WIDTH + 1,
            height=HEIGHT,
            count=1,
            dtype="float32",
            crs="EPSG:32632",
            transform=from_origin(500000, 5200000, 10, 10),
            nodata=np.nan,
        ) as dst:
            dst.write(np.zeros((HEIGHT, WIDTH + 1), dtype=np.float32), 1)

        with pytest.raises(ValueError, match="same size"):
            create_rgb_vrt(vv_tiff, vh_path, tmp_path / "rgb.vrt")

    def test_rejects_mismatched_crs(self, vv_tiff: Path, tmp_path: Path) -> None:
        vh_path = tmp_path / "vh_crs.tif"
        make_tiff(vh_path)
        with rasterio.open(
            vh_path,
            "w",
            driver="GTiff",
            width=WIDTH,
            height=HEIGHT,
            count=1,
            dtype="float32",
            crs="EPSG:32633",
            transform=from_origin(500000, 5200000, 10, 10),
            nodata=np.nan,
        ) as dst:
            dst.write(np.zeros((HEIGHT, WIDTH), dtype=np.float32), 1)

        with pytest.raises(ValueError, match="CRS"):
            create_rgb_vrt(vv_tiff, vh_path, tmp_path / "rgb.vrt")

    def test_rejects_mismatched_geotransform(self, vv_tiff: Path, tmp_path: Path) -> None:
        # Same size and CRS, different origin: the bands cover different ground.
        vh_path = tmp_path / "vh_shifted.tif"
        make_tiff(vh_path, origin=(600000, 5300000))

        with pytest.raises(ValueError, match="geotransform"):
            create_rgb_vrt(vv_tiff, vh_path, tmp_path / "rgb.vrt")


class TestVrtXmlSafety:
    def test_special_characters_in_filename_produce_valid_xml(self, tmp_path: Path) -> None:
        # A literal '&' in the filename would break naive string interpolation.
        src = tmp_path / "a&b<test>.tif"
        make_tiff(src)
        vrt_path = tmp_path / "db.vrt"

        create_decibel_vrt(src, vrt_path)

        # Must parse as well-formed XML with the exact (unescaped) filename.
        root = ET.parse(vrt_path).getroot()  # noqa: S314 -- parsing our own just-written fixture
        source = root.find("VRTRasterBand/ComplexSource/SourceFilename")
        assert source is not None
        assert source.text == "a&b<test>.tif"


class TestBuildVrtMosaic:
    def test_mosaics_two_adjacent_tiles(self, tmp_path: Path) -> None:
        tile_a = tmp_path / "a.tif"
        tile_b = tmp_path / "b.tif"
        make_tiff(tile_a, origin=(500000, 5200000), fill=1.0)
        make_tiff(tile_b, origin=(500000 + WIDTH * 10, 5200000), fill=2.0)
        vrt_path = tmp_path / "mosaic.vrt"

        build_vrt_mosaic([tile_a, tile_b], vrt_path)

        with rasterio.open(vrt_path) as ds:
            assert ds.width == WIDTH * 2
            assert ds.height == HEIGHT
            arr = ds.read(1)
            assert (arr[:, :WIDTH] == 1.0).all()
            assert (arr[:, WIDTH:] == 2.0).all()
            assert ds.descriptions == ("VV",)

    def test_survives_directory_move(self, tmp_path: Path) -> None:
        src_dir = tmp_path / "src"
        src_dir.mkdir()
        tile_a = src_dir / "a.tif"
        tile_b = src_dir / "b.tif"
        make_tiff(tile_a, origin=(500000, 5200000), fill=1.0)
        make_tiff(tile_b, origin=(500000, 5200000 - HEIGHT * 10), fill=2.0)
        vrt_path = src_dir / "mosaic.vrt"
        build_vrt_mosaic([tile_a, tile_b], vrt_path)

        moved_dir = tmp_path / "moved"
        src_dir.rename(moved_dir)

        with rasterio.open(moved_dir / "mosaic.vrt") as ds:
            arr = ds.read(1)
            assert (arr[:HEIGHT, :] == 1.0).all()
            assert (arr[HEIGHT:, :] == 2.0).all()

    def test_rejects_empty_input(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="must not be empty"):
            build_vrt_mosaic([], tmp_path / "mosaic.vrt")

    def test_rejects_mismatched_pixel_size(self, tmp_path: Path) -> None:
        tile_a = tmp_path / "a.tif"
        tile_b = tmp_path / "b.tif"
        make_tiff(tile_a, fill=1.0)
        with rasterio.open(
            tile_b,
            "w",
            driver="GTiff",
            width=WIDTH,
            height=HEIGHT,
            count=1,
            dtype="float32",
            crs="EPSG:32632",
            transform=from_origin(500000, 5200000, 20, 20),
            nodata=np.nan,
        ) as dst:
            dst.write(np.full((HEIGHT, WIDTH), 2.0, dtype=np.float32), 1)

        with pytest.raises(ValueError, match="pixel size"):
            build_vrt_mosaic([tile_a, tile_b], tmp_path / "mosaic.vrt")

    def test_rejects_mismatched_crs(self, tmp_path: Path) -> None:
        tile_a = tmp_path / "a.tif"
        tile_b = tmp_path / "b.tif"
        make_tiff(tile_a, fill=1.0)
        with rasterio.open(
            tile_b,
            "w",
            driver="GTiff",
            width=WIDTH,
            height=HEIGHT,
            count=1,
            dtype="float32",
            crs="EPSG:32633",
            transform=from_origin(500000 + WIDTH * 10, 5200000, 10, 10),
            nodata=np.nan,
        ) as dst:
            dst.write(np.full((HEIGHT, WIDTH), 2.0, dtype=np.float32), 1)

        with pytest.raises(ValueError, match="CRS"):
            build_vrt_mosaic([tile_a, tile_b], tmp_path / "mosaic.vrt")

    def test_rejects_mismatched_dtype(self, tmp_path: Path) -> None:
        tile_a = tmp_path / "a.tif"
        tile_b = tmp_path / "b.tif"
        make_tiff(tile_a, fill=1.0)
        with rasterio.open(
            tile_b,
            "w",
            driver="GTiff",
            width=WIDTH,
            height=HEIGHT,
            count=1,
            dtype="int16",
            crs="EPSG:32632",
            transform=from_origin(500000 + WIDTH * 10, 5200000, 10, 10),
            nodata=0,
        ) as dst:
            dst.write(np.full((HEIGHT, WIDTH), 2, dtype=np.int16), 1)

        with pytest.raises(ValueError, match="dtype"):
            build_vrt_mosaic([tile_a, tile_b], tmp_path / "mosaic.vrt")

    def test_tile_outside_vrt_directory_is_referenced_relatively(self, tmp_path: Path) -> None:
        other = tmp_path / "other"
        other.mkdir()
        tile_a = tmp_path / "a.tif"
        tile_b = other / "b.tif"
        make_tiff(tile_a, fill=1.0)
        make_tiff(tile_b, origin=(500000 + WIDTH * 10, 5200000), fill=2.0)
        vrt_path = tmp_path / "mosaic.vrt"

        build_vrt_mosaic([tile_a, tile_b], vrt_path)

        root = ET.parse(vrt_path).getroot()  # noqa: S314 -- parsing our own just-written fixture
        sources = root.findall("VRTRasterBand/ComplexSource/SourceFilename")
        assert [(s.text, s.get("relativeToVRT")) for s in sources] == [
            ("a.tif", "1"),
            ("other/b.tif", "1"),
        ]
        with rasterio.open(vrt_path) as src:
            assert src.width == 2 * WIDTH

    def test_relative_source_outside_vrt_directory_resolves_from_any_cwd(
        self, tmp_path: Path
    ) -> None:
        other = tmp_path / "other"
        other.mkdir()
        make_tiff(tmp_path / "a.tif", fill=1.0)
        make_tiff(other / "b.tif", origin=(500000 + WIDTH * 10, 5200000), fill=2.0)
        cwd = Path.cwd()
        os.chdir(tmp_path)
        try:
            # Relative inputs outside the VRT's directory must not tie it to the cwd.
            build_vrt_mosaic(["a.tif", "other/b.tif"], "mosaic.vrt")
        finally:
            os.chdir(cwd)

        vrt_path = tmp_path / "mosaic.vrt"
        elsewhere = tmp_path / "elsewhere"
        elsewhere.mkdir()
        os.chdir(elsewhere)
        try:
            with rasterio.open(vrt_path) as src:
                assert src.width == 2 * WIDTH
        finally:
            os.chdir(cwd)

    def test_bounds_override_the_source_union(self, tmp_path: Path) -> None:
        tile = tmp_path / "a.tif"
        make_tiff(tile, origin=(500000, 5200000), fill=1.0)
        vrt_path = tmp_path / "mosaic.vrt"

        # One tile wider and one taller than the source, on the same pixel grid.
        build_vrt_mosaic(
            [tile],
            vrt_path,
            bounds=(500000, 5200000 - 2 * HEIGHT * 10, 500000 + 2 * WIDTH * 10, 5200000),
        )

        with rasterio.open(vrt_path) as src:
            assert (src.width, src.height) == (2 * WIDTH, 2 * HEIGHT)
            data = src.read(1)
        # The extra area is nodata, not a repeat of the source.
        assert np.array_equal(data[:HEIGHT, :WIDTH], np.full((HEIGHT, WIDTH), 1.0, "float32"))
        assert np.isnan(data[HEIGHT:, :]).all()

    def test_rejects_bounds_off_the_pixel_grid(self, tmp_path: Path) -> None:
        tile = tmp_path / "a.tif"
        make_tiff(tile, origin=(500000, 5200000), fill=1.0)

        # 6.5 pixels wide at a 10-unit resolution: not a whole pixel count.
        with pytest.raises(ValueError, match="whole number"):
            build_vrt_mosaic(
                [tile],
                tmp_path / "mosaic.vrt",
                bounds=(500000, 5200000 - HEIGHT * 10, 500000 + 65, 5200000),
            )

    def test_rejects_off_grid_tile(self, tmp_path: Path) -> None:
        tile_a = tmp_path / "a.tif"
        tile_b = tmp_path / "b.tif"
        make_tiff(tile_a, origin=(500000, 5200000), fill=1.0)
        # Shift by half a pixel so the tile does not fall on the common grid.
        make_tiff(tile_b, origin=(500000 + WIDTH * 10 + 5, 5200000), fill=2.0)

        with pytest.raises(ValueError, match="aligned"):
            build_vrt_mosaic([tile_a, tile_b], tmp_path / "mosaic.vrt")

    def test_accepts_multiband_tiles(self, tmp_path: Path) -> None:
        tile_a = tmp_path / "a.tif"
        tile_b = tmp_path / "b.tif"
        make_tiff(tile_a, fill=1.0, count=2)
        make_tiff(tile_b, origin=(500000 + WIDTH * 10, 5200000), fill=2.0, count=2)
        vrt_path = tmp_path / "mosaic.vrt"

        build_vrt_mosaic([tile_a, tile_b], vrt_path)

        with rasterio.open(vrt_path) as src:
            assert src.count == 2
            for band in (1, 2):
                data = src.read(band)
                assert (data[:, :WIDTH] == 1.0).all()
                assert (data[:, WIDTH:] == 2.0).all()

    def test_rejects_unsupported_dtype(self, tmp_path: Path) -> None:
        tile_a = tmp_path / "a.tif"
        make_tiff(tile_a, fill=1.0, dtype="float16", nodata=None)

        # Float16 has no entry in the dtype table; better than emitting a broken VRT.
        with pytest.raises(ValueError, match="Unsupported tile dtype"):
            build_vrt_mosaic([tile_a], tmp_path / "mosaic.vrt")

    def test_accepts_complex_tiles(self, tmp_path: Path) -> None:
        make_tiff(tmp_path / "a.tif", fill=1.0, dtype="complex64", nodata=None)
        build_vrt_mosaic([tmp_path / "a.tif"], tmp_path / "mosaic.vrt")
        with rasterio.open(tmp_path / "mosaic.vrt") as ds:
            assert ds.dtypes == ("complex64",)
            assert (ds.read(1) == 1).all()

    def test_rejects_mismatched_nodata(self, tmp_path: Path) -> None:
        tile_a = tmp_path / "a.tif"
        tile_b = tmp_path / "b.tif"
        make_tiff(tile_a, fill=1.0, nodata=np.nan)
        make_tiff(tile_b, origin=(500000 + WIDTH * 10, 5200000), fill=2.0, nodata=0.0)

        # Matching CRS, dtype and pixel size is not enough; seams need NODATA too.
        with pytest.raises(ValueError, match="NODATA"):
            build_vrt_mosaic([tile_a, tile_b], tmp_path / "mosaic.vrt")

    def test_rejects_sheared_tile(self, tmp_path: Path) -> None:
        tile_a = tmp_path / "a.tif"
        tile_b = tmp_path / "b.tif"
        make_tiff(tile_a, fill=1.0)
        make_tiff(
            tile_b,
            fill=2.0,
            transform=Affine(10, 2, 500000 + WIDTH * 10, 0, -10, 5200000),
        )

        with pytest.raises(ValueError, match="Rotated/sheared"):
            build_vrt_mosaic([tile_a, tile_b], tmp_path / "mosaic.vrt")

    def test_rejects_south_up_tile(self, tmp_path: Path) -> None:
        tile = tmp_path / "a.tif"
        make_tiff(tile, fill=1.0, transform=Affine(10, 0, 500000, 0, 10, 5200000))

        # Previously the mosaic placed the tile's southern row at the top.
        with pytest.raises(ValueError, match="south-up"):
            build_vrt_mosaic([tile], tmp_path / "mosaic.vrt")

    def test_accepts_tiles_without_nodata(self, tmp_path: Path) -> None:
        tile_a = tmp_path / "a.tif"
        tile_b = tmp_path / "b.tif"
        make_tiff(tile_a, fill=1.0, nodata=None)
        make_tiff(tile_b, origin=(500000 + WIDTH * 10, 5200000), fill=2.0, nodata=None)
        vrt_path = tmp_path / "mosaic.vrt"

        build_vrt_mosaic([tile_a, tile_b], vrt_path)

        # Without a NODATA value the sources are plain SimpleSource entries.
        root = ET.parse(vrt_path).getroot()  # noqa: S314 -- parsing our own just-written fixture
        band = root.find("VRTRasterBand")
        assert band is not None
        assert band.find("NoDataValue") is None
        assert len(band.findall("SimpleSource")) == 2
        assert band.findall("ComplexSource") == []

        with rasterio.open(vrt_path) as ds:
            assert ds.width == WIDTH * 2


class TestNodataEqual:
    def test_both_none_is_equal(self) -> None:
        assert _nodata_equal(None, None)

    def test_none_against_value_is_not_equal(self) -> None:
        assert not _nodata_equal(None, 0.0)
        assert not _nodata_equal(0.0, None)

    def test_nan_matches_nan(self) -> None:
        # `nan == nan` is False, so NODATA comparison needs the special case.
        assert _nodata_equal(float("nan"), float("nan"))

    def test_nan_against_value_is_not_equal(self) -> None:
        assert not _nodata_equal(float("nan"), 0.0)

    def test_plain_values_compare_by_value(self) -> None:
        assert _nodata_equal(0.0, 0.0)
        assert not _nodata_equal(0.0, -9999.0)


def make_paletted_tiff(path: Path) -> None:
    make_tiff(path, fill=1, dtype="uint8", nodata=None)
    with rasterio.open(path, "r+") as ds:
        ds.write_colormap(1, {0: (255, 0, 0, 255), 1: (0, 255, 0, 255)})


def make_complex_tiff(path: Path) -> None:
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=2,
        height=2,
        count=1,
        dtype="complex64",
        crs="EPSG:32632",
        transform=Affine(10, 0, 500000, 0, -10, 5200020),
    ) as dst:
        dst.write(np.array([[[3 + 4j, 1 + 0j], [0 + 2j, 10 + 0j]]], dtype="complex64"))


class TestComplexInputs:
    def test_decibel_vrt_rejects_complex_input(self, tmp_path: Path) -> None:
        make_complex_tiff(tmp_path / "slc.tif")
        # 0.8 gave the dB of the real part.
        with pytest.raises(ValueError, match="complex data types are not supported"):
            create_decibel_vrt(tmp_path / "slc.tif", tmp_path / "db.vrt")

    def test_warped_vrt_matches_rasterio(self, tmp_path: Path) -> None:
        make_complex_tiff(tmp_path / "slc.tif")
        # Previously raised "Unsupported GDAL data type 'CFloat32'".
        create_warped_vrt(
            tmp_path / "slc.tif", tmp_path / "w.vrt", crs="EPSG:3857", resolution=10.0
        )
        with rasterio.open(tmp_path / "w.vrt") as ds:
            assert ds.dtypes == ("complex64",)
            with (
                rasterio.open(tmp_path / "slc.tif") as src,
                WarpedVRT(
                    src,
                    crs="EPSG:3857",
                    transform=ds.transform,
                    width=ds.width,
                    height=ds.height,
                    resampling=Resampling.average,
                ) as ref,
            ):
                np.testing.assert_array_equal(ds.read(1), ref.read(1))

    def test_rgb_vrt_rejects_complex_inputs(self, tmp_path: Path) -> None:
        make_complex_tiff(tmp_path / "vv.tif")
        make_complex_tiff(tmp_path / "vh.tif")
        with pytest.raises(ValueError, match="complex data types are not supported"):
            create_rgb_vrt(tmp_path / "vv.tif", tmp_path / "vh.tif", tmp_path / "rgb.vrt")


class TestScaleAndColourTables:
    def test_warped_vrt_rejects_colour_table(self, tmp_path: Path) -> None:
        make_paletted_tiff(tmp_path / "pal.tif")
        with pytest.raises(ValueError, match="colour table"):
            create_warped_vrt(
                tmp_path / "pal.tif", tmp_path / "w.vrt", crs="EPSG:3857", resolution=20.0
            )

    def test_mosaic_rejects_colour_table(self, tmp_path: Path) -> None:
        make_paletted_tiff(tmp_path / "pal.tif")
        with pytest.raises(ValueError, match="colour table"):
            build_vrt_mosaic([tmp_path / "pal.tif"], tmp_path / "m.vrt")

    def test_decibel_vrt_rejects_scaled_input(self, tmp_path: Path) -> None:
        make_tiff(tmp_path / "s.tif", dtype="int16", nodata=-1)
        with rasterio.open(tmp_path / "s.tif", "r+") as ds:
            ds.scales = (0.01,)
        # 0.8 gave the dB of the raw stored values.
        with pytest.raises(ValueError, match="scale or offset"):
            create_decibel_vrt(tmp_path / "s.tif", tmp_path / "db.vrt")

    def test_rgb_vrt_rejects_scaled_inputs(self, tmp_path: Path) -> None:
        for name in ("vv.tif", "vh.tif"):
            make_tiff(tmp_path / name, dtype="int16", nodata=-1)
            with rasterio.open(tmp_path / name, "r+") as ds:
                ds.scales = (0.01,)
        # Previously red and green carried the scale and blue, a ratio of raw values, didn't.
        with pytest.raises(ValueError, match="scale or offset"):
            create_rgb_vrt(tmp_path / "vv.tif", tmp_path / "vh.tif", tmp_path / "rgb.vrt")

    def test_warped_vrt_keeps_scale_and_offset(self, tmp_path: Path) -> None:
        make_tiff(tmp_path / "s.tif", dtype="int16", nodata=-1)
        with rasterio.open(tmp_path / "s.tif", "r+") as ds:
            ds.scales, ds.offsets = (0.01,), (5.0,)
        create_warped_vrt(tmp_path / "s.tif", tmp_path / "w.vrt", crs="EPSG:3857", resolution=20.0)
        with rasterio.open(tmp_path / "w.vrt") as ds:
            assert (ds.scales, ds.offsets) == ((0.01,), (5.0,))


class TestWarpedVrtNodata:
    def test_nan_source_into_integer_dtype_raises(self, tmp_path: Path) -> None:
        make_tiff(tmp_path / "f.tif")
        with pytest.raises(ValueError, match="nodata"):
            create_warped_vrt(
                tmp_path / "f.tif",
                tmp_path / "w.vrt",
                crs="EPSG:32632",
                resolution=10,
                dtype="uint8",
            )

    def test_nan_nodata_for_integer_source_raises(self, tmp_path: Path) -> None:
        make_uint16_tiff(tmp_path / "u.tif")
        with pytest.raises(ValueError, match="nodata"):
            create_warped_vrt(
                tmp_path / "u.tif",
                tmp_path / "w.vrt",
                crs="EPSG:32632",
                resolution=10,
                nodata=np.nan,
            )


class TestWarpedVrt:
    def test_reprojects_onto_the_requested_grid(self, tmp_path: Path) -> None:
        src = tmp_path / "utm.tif"
        make_tiff(src, fill=1.0)
        vrt_path = tmp_path / "warped.vrt"

        create_warped_vrt(src, vrt_path, crs="EPSG:3857", resolution=20.0)

        with rasterio.open(vrt_path) as ds:
            assert ds.crs.to_epsg() == 3857
            assert ds.transform.a == pytest.approx(20.0)
            assert ds.transform.e == pytest.approx(-20.0)
            # Snapped outward, so the origin sits on the resolution grid.
            assert ds.transform.c % 20.0 == pytest.approx(0.0)

    def test_accepts_xy_resolution(self, tmp_path: Path) -> None:
        src = tmp_path / "utm.tif"
        make_tiff(src, fill=1.0)
        vrt_path = tmp_path / "warped.vrt"

        create_warped_vrt(src, vrt_path, crs="EPSG:3857", resolution=(20.0, 40.0))

        with rasterio.open(vrt_path) as ds:
            assert ds.transform.a == pytest.approx(20.0)
            assert ds.transform.e == pytest.approx(-40.0)

    def test_accepts_default_resolution(self, tmp_path: Path) -> None:
        src = tmp_path / "utm.tif"
        make_tiff(src, fill=1.0)
        vrt_path = tmp_path / "warped.vrt"

        create_warped_vrt(src, vrt_path, crs="EPSG:3857", resolution=None)

        with rasterio.open(vrt_path) as ds:
            assert ds.crs.to_epsg() == 3857

    def test_bounds_fix_the_extent_exactly(self, tmp_path: Path) -> None:
        src = tmp_path / "utm.tif"
        make_tiff(src, fill=1.0)
        vrt_path = tmp_path / "warped.vrt"
        bounds = (800000.0, 5800000.0, 800000.0 + 40 * 20.0, 5800000.0 + 30 * 20.0)

        create_warped_vrt(src, vrt_path, crs="EPSG:3857", resolution=20.0, bounds=bounds)

        with rasterio.open(vrt_path) as ds:
            assert (ds.width, ds.height) == (40, 30)
            assert ds.bounds.left == pytest.approx(bounds[0])
            assert ds.bounds.top == pytest.approx(bounds[3])

    def test_reopens_from_another_directory(self, tmp_path: Path) -> None:
        src = tmp_path / "utm.tif"
        make_tiff(src)
        vrt_path = tmp_path / "warped.vrt"
        create_warped_vrt(src, vrt_path, crs="EPSG:3857", resolution=20.0)
        with rasterio.open(vrt_path) as ds:
            expected = ds.read(1)

        # The source is serialised absolutely, so the cwd cannot matter.
        elsewhere = tmp_path / "elsewhere"
        elsewhere.mkdir()
        cwd = Path.cwd()
        os.chdir(elsewhere)
        try:
            with rasterio.open(vrt_path) as ds:
                assert np.array_equal(ds.read(1), expected, equal_nan=True)
        finally:
            os.chdir(cwd)

    def test_rejects_non_positive_resolution(self, tmp_path: Path) -> None:
        src = tmp_path / "utm.tif"
        make_tiff(src)

        with pytest.raises(ValueError, match="resolution"):
            create_warped_vrt(src, tmp_path / "warped.vrt", crs="EPSG:3857", resolution=0.0)

    def test_rejects_bounds_off_the_resolution_grid(self, tmp_path: Path) -> None:
        src = tmp_path / "utm.tif"
        make_tiff(src)
        # 20.5 units wide at a 20-unit resolution: not a whole pixel count.
        bounds = (800000.0, 5800000.0, 800000.0 + 20.5, 5800000.0 + 40.0)

        with pytest.raises(ValueError, match="whole number"):
            create_warped_vrt(
                src, tmp_path / "warped.vrt", crs="EPSG:3857", resolution=20.0, bounds=bounds
            )


class TestRgbaVrt:
    @staticmethod
    def ramp_luts() -> list[list[tuple[float, int]]]:
        """Return a 0-1 greyscale ramp, as three identical lookup tables."""
        return [[(0.0, 0), (1.0, 255)] for _ in range(3)]

    def test_maps_values_through_the_lut(self, tmp_path: Path) -> None:
        src = tmp_path / "src.tif"
        make_tiff(src, fill=0.5)
        vrt_path = tmp_path / "rgba.vrt"

        create_rgba_vrt(src, vrt_path, luts=self.ramp_luts())

        with rasterio.open(vrt_path) as ds:
            assert ds.count == 4
            assert ds.dtypes[0] == "uint8"
            data = ds.read()
        assert np.all(data[:3] == 128)

    def test_nodata_is_transparent(self, tmp_path: Path) -> None:
        src = tmp_path / "src.tif"
        make_tiff(src, fill=float("nan"))
        vrt_path = tmp_path / "rgba.vrt"

        create_rgba_vrt(src, vrt_path, luts=self.ramp_luts())

        with rasterio.open(vrt_path) as ds:
            data = ds.read()
        # Skipped NODATA keeps the bands' zero initialisation, alpha included.
        assert np.all(data == 0)

    def test_only_nodata_pixels_are_transparent(self, tmp_path: Path) -> None:
        src = tmp_path / "src.tif"
        make_uint16_tiff(src)
        vrt_path = tmp_path / "rgba.vrt"
        luts = [[(0.0, 0), (100.0, 255)] for _ in range(3)]

        create_rgba_vrt(src, vrt_path, luts=luts)

        with rasterio.open(vrt_path) as ds:
            alpha = ds.read(4)
        assert alpha[0, 0] == 0
        assert (alpha.ravel()[1:] == 255).all()

    def test_data_is_opaque(self, tmp_path: Path) -> None:
        src = tmp_path / "src.tif"
        make_tiff(src, fill=0.25)
        vrt_path = tmp_path / "rgba.vrt"

        create_rgba_vrt(src, vrt_path, luts=self.ramp_luts())

        with rasterio.open(vrt_path) as ds:
            assert np.all(ds.read(4) == 255)

    def test_uses_each_selected_bands_own_nodata(self, tmp_path: Path) -> None:
        # Three-band source where each band's fill value equals its own NODATA
        # -- declared per band in a hand-built VRT, since GTiff cannot vary
        # NODATA across bands.
        src = tmp_path / "src.tif"
        fills = (1.0, 2.0, 3.0)
        with rasterio.open(
            src,
            "w",
            driver="GTiff",
            width=WIDTH,
            height=HEIGHT,
            count=3,
            dtype="float32",
            crs="EPSG:32632",
            transform=from_origin(500000, 5200000, 10, 10),
        ) as dst:
            for band, value in enumerate(fills, start=1):
                dst.write(np.full((HEIGHT, WIDTH), value, dtype="float32"), band)

        root = ET.Element("VRTDataset", rasterXSize=str(WIDTH), rasterYSize=str(HEIGHT))
        with rasterio.open(src) as ds:
            ET.SubElement(root, "SRS").text = ds.crs.to_wkt()
            ET.SubElement(root, "GeoTransform").text = ", ".join(
                str(v) for v in ds.transform.to_gdal()
            )
        for band, value in enumerate(fills, start=1):
            vband = ET.SubElement(root, "VRTRasterBand", dataType="Float32", band=str(band))
            ET.SubElement(vband, "NoDataValue").text = str(value)
            source = ET.SubElement(vband, "SimpleSource")
            ET.SubElement(source, "SourceFilename", relativeToVRT="1").text = src.name
            ET.SubElement(source, "SourceBand").text = str(band)
        ET.indent(root)
        multiband_vrt = tmp_path / "multiband.vrt"
        multiband_vrt.write_text(ET.tostring(root, encoding="unicode"))

        vrt_path = tmp_path / "rgba.vrt"
        create_rgba_vrt(multiband_vrt, vrt_path, luts=self.ramp_luts(), src_bands=(1, 2, 3))

        with rasterio.open(vrt_path) as ds:
            data = ds.read()
        # Each source band's fill equals its own NODATA; a per-band lookup
        # skips every one of them, keeping the R/G/B zero initialisation.
        assert np.all(data[:3] == 0)

    def test_rejects_wrong_band_count(self, tmp_path: Path) -> None:
        src = tmp_path / "src.tif"
        make_tiff(src)

        with pytest.raises(ValueError, match="entries"):
            create_rgba_vrt(src, tmp_path / "rgba.vrt", luts=[[(0.0, 0), (1.0, 255)]])


def _read_all(path: Path | UPath) -> tuple[np.ndarray, tuple[object, ...]]:
    """Return the pixels and the per-band metadata a deprecation test compares."""
    with rasterio_open(path) as ds:
        bands = np.stack([ds.read(i) for i in ds.indexes])
        return bands, (ds.dtypes, ds.descriptions, ds.colorinterp, ds.units, ds.nodatavals)


def _assert_same(old: Path | UPath, new: Path | UPath) -> None:
    """Assert two rasters hold equal pixels and per-band metadata, NaN equal to NaN."""
    (old_pixels, old_meta), (new_pixels, new_meta) = _read_all(old), _read_all(new)
    np.testing.assert_array_equal(old_pixels, new_pixels, strict=True)
    assert old_meta[:4] == new_meta[:4]
    np.testing.assert_array_equal(old_meta[4], new_meta[4])


DEPRECATED = "is deprecated and will be removed in a future release; use "


class TestDeprecations:
    def test_build_vrt_mosaic(self, tmp_path: Path) -> None:
        make_tiff(tmp_path / "a.tif", fill=1.0)
        make_tiff(tmp_path / "b.tif", fill=2.0, origin=(500000 + WIDTH * 10, 5200000))
        files = [tmp_path / "a.tif", tmp_path / "b.tif"]
        match = DEPRECATED + r"freezebase\.vrt\.mosaic\("
        with pytest.warns(DeprecationWarning, match=match) as record:
            build_vrt_mosaic(files, tmp_path / "old.vrt")
        assert record[0].filename == __file__
        new = mosaic(files).to_vrt(tmp_path / "new.vrt")
        assert (tmp_path / "old.vrt").read_text() == new.read_text()

    def test_create_warped_vrt(self, vv_tiff: Path, tmp_path: Path) -> None:
        match = DEPRECATED + r"freezebase\.vrt\.reproject\("
        with pytest.warns(DeprecationWarning, match=match) as record:
            create_warped_vrt(vv_tiff, tmp_path / "old.vrt", crs="EPSG:3857", resolution=20.0)
        assert record[0].filename == __file__
        warped = reproject(vv_tiff, crs="EPSG:3857", resolution=20.0)
        new = warped.to_vrt(tmp_path / "new.vrt", relative=False)
        assert (tmp_path / "old.vrt").read_text() == new.read_text()

    def test_create_decibel_vrt(self, vv_tiff: Path, tmp_path: Path) -> None:
        match = DEPRECATED + r"freezebase\.vrt\.derive\(.*description='dB'"
        with pytest.warns(DeprecationWarning, match=match) as record:
            create_decibel_vrt(vv_tiff, tmp_path / "old.vrt")
        assert record[0].filename == __file__
        new = derive(vv_tiff, PixelFunction.db(), description="dB", band=1)
        assert (tmp_path / "old.vrt").read_text() == new.to_vrt(tmp_path / "new.vrt").read_text()

    @pytest.mark.parametrize("decibel_scale", [False, True])
    def test_create_rgb_vrt(self, tmp_path: Path, decibel_scale: bool) -> None:
        vv, vh = tmp_path / "vv.tif", tmp_path / "vh.tif"
        make_uint16_tiff(vv)
        make_uint16_tiff(vh, nodata=0)
        match = DEPRECATED + r"freezebase\.vrt\.stack\("
        with pytest.warns(DeprecationWarning, match=match) as record:
            create_rgb_vrt(vv, vh, tmp_path / "old.vrt", decibel_scale=decibel_scale)
        assert record[0].filename == __file__
        names = ["VV_dB", "VH_dB", "VV_dB-VH_dB"] if decibel_scale else ["VV", "VH", "VV/VH"]
        blue = PixelFunction.diff() if decibel_scale else PixelFunction.div()
        rgb = stack(
            [
                derive(vv, PixelFunction.scale(), band=1),
                derive(vh, PixelFunction.scale(), band=1),
                derive([vv, vh], blue),
            ]
        ).set(
            band_names=names,
            color_interp=[ColorInterp.red, ColorInterp.green, ColorInterp.blue],
        )
        new = rgb.to_vrt(tmp_path / "new.vrt")
        (old_pixels, old_meta), (new_pixels, new_meta) = (
            _read_all(tmp_path / "old.vrt"),
            _read_all(new),
        )
        assert old_meta[:4] == new_meta[:4]
        np.testing.assert_array_equal(old_meta[4], new_meta[4])
        # Only the inputs' nodata pixels differ: NaN now, their raw value 0 before.
        valid = np.ones(old_pixels.shape[1:], dtype=bool)
        valid[0, 0] = False
        np.testing.assert_array_equal(old_pixels[:, valid], new_pixels[:, valid])
        assert np.isnan(new_pixels[:, 0, 0]).all()
        assert (old_pixels[:2, 0, 0] == 0).all()

    def test_create_rgba_vrt(self, tmp_path: Path) -> None:
        src = tmp_path / "src.tif"
        make_uint16_tiff(src)
        luts = [[(0.0, 0), (24.0, 255)], [(0.0, 255), (24.0, 0)], [(0.0, 9), (24.0, 9)]]
        match = DEPRECATED + r"freezebase\.vrt\.from_raster\(src_path\)\.colorize"
        with pytest.warns(DeprecationWarning, match=match) as record:
            create_rgba_vrt(src, tmp_path / "old.vrt", luts=luts)
        assert record[0].filename == __file__
        stops = [(v, (r, g, b)) for (v, r), (_, g), (_, b) in zip(*luts, strict=True)]
        new = from_raster(src).colorize(stops).to_vrt(tmp_path / "new.vrt")
        _assert_same(tmp_path / "old.vrt", new)
