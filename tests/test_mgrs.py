"""Tests for freezebase.mgrs - MGRS grid system."""

from collections.abc import Callable
import subprocess
import sys
from typing import Literal, assert_type

from affine import Affine
import geopandas as gpd
import numpy as np
import odc.geo.crs
from pyproj import CRS
import pytest
from shapely import (
    Point,
    Polygon,
    area,
    box,
    get_parts,
    hausdorff_distance,
    intersection,
    is_prepared,
    segmentize,
    union_all,
)
from shapely.geometry.base import BaseGeometry

from freezebase.mgrs import (
    _EDGE_TOLERANCE,
    MGRSGeoBox,
    MGRSGrid,
    UTMZones,
    _shares_zone_area,
    _zone_geometry,
    _zone_rectangles,
    mgrs_to_crs,
    transform_shapely,
    utm_to_crs,
    utms_to_epsgs,
)

# ---------------------------------------------------------------------------
# utm_to_epsg
# ---------------------------------------------------------------------------


class TestUtmToEpsg:
    """Tests for ``utms_to_epsgs``."""

    def test_northern_hemisphere(self) -> None:
        assert utms_to_epsgs(32, "N") == 32632

    def test_southern_hemisphere(self) -> None:
        assert utms_to_epsgs(34, "S") == 32734

    def test_list_inputs_broadcast_per_element(self) -> None:
        # Previously returned [32632, 32634] because the scalar hemisphere
        # comparison never matched the list.
        result = utms_to_epsgs([32, 34], ["N", "S"])
        assert result.tolist() == [32632, 32734]

    def test_array_inputs(self) -> None:
        result = utms_to_epsgs(np.array([1, 60]), np.array(["N", "S"]))
        assert result.tolist() == [32601, 32760]

    def test_rejects_invalid_zone(self) -> None:
        with pytest.raises(ValueError, match="UTM zone"):
            utms_to_epsgs([0, 61], ["N", "S"])

    def test_rejects_invalid_hemisphere(self) -> None:
        with pytest.raises(ValueError, match="Hemisphere"):
            utms_to_epsgs([32], ["X"])


class TestUtmToCrs:
    """Tests for ``utm_to_crs``."""

    def test_valid(self) -> None:
        assert utm_to_crs(32, "N").to_epsg() == 32632
        assert utm_to_crs(32, "S").to_epsg() == 32732

    def test_rejects_invalid_hemisphere(self) -> None:
        with pytest.raises(ValueError, match="Hemisphere"):
            # Deliberately invalid hemisphere.
            # pyrefly: ignore [bad-argument-type]
            utm_to_crs(32, "X")

    def test_rejects_invalid_zone(self) -> None:
        with pytest.raises(ValueError, match="UTM zone"):
            utm_to_crs(61, "N")


# ---------------------------------------------------------------------------
# UTMZoneGenerator
# ---------------------------------------------------------------------------


class TestUTMZoneGenerator:
    """Tests for ``UTMZoneGenerator.generate``."""

    def test_returns_120_zones(self) -> None:
        gdf = UTMZones().gdf
        assert len(gdf) == 120

    def test_instances_do_not_share_their_zones(self) -> None:
        edited = UTMZones()
        edited.gdf.loc[0, "name"] = "edited"
        edited.gdf.drop(index=1, inplace=True)

        fresh = UTMZones().gdf
        assert fresh.loc[0, "name"] == "1S"
        assert len(fresh) == 120

    def test_instances_do_not_share_their_zone_polygons(self) -> None:
        first = UTMZones().get_zone_geometry(31, "N")
        second = UTMZones().get_zone_geometry(31, "N")
        assert first is not second
        assert first.equals_exact(second, tolerance=0)

    def test_correct_columns(self) -> None:
        gdf = UTMZones().gdf
        assert list(gdf.columns) == ["name", "zone", "hemisphere", "epsg", "geometry"]

    def test_crs_is_wgs84(self) -> None:
        gdf = UTMZones().gdf
        assert str(gdf.crs) == "EPSG:4326"

    def test_get_zone_geometry_rejects_invalid_zone(self) -> None:
        # Previously exposed an opaque `iloc[0]` IndexError.
        with pytest.raises(ValueError, match="UTM zone"):
            UTMZones().get_zone_geometry(99, "N")

    def test_get_zone_geometry_rejects_invalid_hemisphere(self) -> None:
        with pytest.raises(ValueError, match="Hemisphere"):
            # Deliberately invalid hemisphere.
            # pyrefly: ignore [bad-argument-type]
            UTMZones().get_zone_geometry(32, "X")

    def test_find_intersecting_scalar_geometry(self) -> None:
        # Previously raised IndexError for a scalar geometry query.
        hits = UTMZones().find_intersecting(Point(8.5, 47.4))
        assert len(hits) >= 1
        assert (hits.zone == 32).any()

    def test_find_intersecting_array_geometry(self) -> None:
        geoms = np.array([Point(8.5, 47.4), Point(-100.0, 40.0)])
        hits = UTMZones().find_intersecting(geoms)
        assert len(hits) >= 2


# ---------------------------------------------------------------------------
# Norway / Svalbard zone-width exceptions
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def northern_zones() -> gpd.GeoDataFrame:
    gdf = UTMZones().gdf
    return gdf[gdf.hemisphere == "N"]


def _containing_zones(northern_zones: gpd.GeoDataFrame, lon: float, lat: float) -> list[int]:
    hits = northern_zones[northern_zones.geometry.contains(Point(lon, lat))]
    return sorted(hits.zone.tolist())


class TestUTMZoneExceptions:
    """The Norway and Svalbard deviations from the regular 6-degree zone width."""

    @pytest.mark.parametrize(
        ("lon", "lat", "expected"),
        [
            # Norway, 56-64 N: zone 31 is narrowed to 0-3 E, zone 32 widened to 3-12 E.
            (1.5, 60.0, 31),
            (4.5, 60.0, 32),
            (10.5, 60.0, 32),
            # Below 56 N the same longitudes follow the regular 6-degree zones.
            (1.5, 50.0, 31),
            (4.5, 50.0, 31),
            (10.5, 50.0, 32),
        ],
    )
    def test_norway_band(
        self,
        northern_zones: gpd.GeoDataFrame,
        lon: float,
        lat: float,
        expected: int,
    ) -> None:
        assert _containing_zones(northern_zones, lon, lat) == [expected]

    @pytest.mark.parametrize(
        ("lon", "expected"),
        [
            (4.5, 31),  # 31X spans 0-9 E
            (7.5, 31),
            (12.0, 33),  # 33X spans 9-21 E
            (19.0, 33),
            (25.0, 35),  # 35X spans 21-33 E
            (38.0, 37),  # 37X spans 33-42 E
        ],
    )
    def test_svalbard_band_above_72_degrees(
        self,
        northern_zones: gpd.GeoDataFrame,
        lon: float,
        expected: int,
    ) -> None:
        assert _containing_zones(northern_zones, lon, 78.0) == [expected]

    @pytest.mark.parametrize("zone", [32, 34, 36])
    def test_even_zones_absent_above_72_degrees(self, zone: int) -> None:
        # Zones 32X, 34X and 36X do not exist; the odd zones absorb them.
        geom = UTMZones().get_zone_geometry(zone, "N")
        assert geom.bounds[3] == 72

    def test_even_zones_still_reach_72_degrees(self, northern_zones: gpd.GeoDataFrame) -> None:
        # The cut is at 72 N, not 64 N.
        assert _containing_zones(northern_zones, 10.0, 70.0) == [32]
        assert _containing_zones(northern_zones, 10.0, 74.0) == [33]

    def test_exception_region_is_covered_exactly_once(
        self,
        northern_zones: gpd.GeoDataFrame,
    ) -> None:
        # The exception geometries must neither overlap nor leave gaps.
        offenders = []
        for lon_step in range(-2, 44):
            lon = lon_step + 0.25
            for lat_step in range(54, 84):
                lat = lat_step + 0.25
                zones = _containing_zones(northern_zones, lon, lat)
                if len(zones) != 1:
                    offenders.append((lon, lat, zones))

        assert offenders == []

    @pytest.mark.parametrize("hemisphere", ["N", "S"])
    def test_latitude_slabs_tile_every_zone(self, hemisphere: Literal["N", "S"]) -> None:
        # The grid settles most squares against these rectangles instead of the zone.
        for zone in range(1, 61):
            rects = _zone_rectangles(zone, hemisphere)
            assert union_all(box(*rects.T)).equals(UTMZones().get_zone_geometry(zone, hemisphere))

    def test_clipped_edge_areas_match_the_exact_overlay(self) -> None:
        # Zone 32N starts at 6 E, and at 3 E between 56 N and 64 N.
        zone_geom = UTMZones().get_zone_geometry(32, "N")
        overhangs = [0.05, 2e-10, 1.5e-10, 0.7e-10, 0.0]  # around the 1e-9 cutoff
        boxes = np.array(
            [box(6.0 - 0.1, 50.0, 6.0 + d, 50.1) for d in overhangs]
            + [box(5.9, 55.95, 6.05, 56.05), box(2.95, 63.95, 3.05, 64.05)],
        )
        exact = area(intersection(boxes, zone_geom)) > 1e-9 * area(boxes)

        result = _shares_zone_area(boxes, zone_geom, _zone_rectangles(32, "N"))

        assert result.tolist() == exact.tolist() == [True, True, True, False, False, True, True]


# ---------------------------------------------------------------------------
# MGRSGrid
# ---------------------------------------------------------------------------

ZURICH_AOI = box(8.4, 47.3, 8.6, 47.5)


class TestMGRSGrid:
    """Tests for ``MGRSGrid``."""

    @pytest.fixture
    def grid(self) -> MGRSGrid:
        return MGRSGrid(ZURICH_AOI)

    def test_zurich_nonempty(self, grid: MGRSGrid) -> None:
        assert len(grid) > 0

    def test_len_consistent(self, grid: MGRSGrid) -> None:
        assert len(grid) == len(list(grid))

    def test_iter_yields_grid_squares(self, grid: MGRSGrid) -> None:
        for cell in grid:
            assert isinstance(cell, MGRSGeoBox)

    def test_getitem_int(self, grid: MGRSGrid) -> None:
        assert isinstance(grid[0], MGRSGeoBox)

    def test_getitem_slice(self, grid: MGRSGrid) -> None:
        sliced = grid[0:3]
        assert isinstance(sliced, MGRSGrid)
        assert len(sliced) == min(3, len(grid))

    def test_slice_to_geodataframe(self, grid: MGRSGrid) -> None:
        # Previously raised an unequal-array ValueError because the geometry
        # array was not sliced alongside the other backing arrays.
        gdf = grid[:1].to_geodataframe()
        assert len(gdf) == 1
        assert gdf.geometry.notna().all()

    def test_accepts_ndarray_filter_geometry(self) -> None:
        # Previously raised UnboundLocalError for an ndarray input.
        grid = MGRSGrid(np.array([ZURICH_AOI]))
        assert len(grid) > 0

    def test_to_geodataframe_columns(self, grid: MGRSGrid) -> None:
        gdf = grid.to_geodataframe()
        expected = ["mgrs_code", "zone", "hemisphere", "easting", "northing", "epsg", "geometry"]
        assert list(gdf.columns) == expected

    def test_to_geodataframe_crs(self, grid: MGRSGrid) -> None:
        gdf = grid.to_geodataframe()
        assert str(gdf.crs) == "EPSG:4326"

    def test_no_duplicate_mgrs_codes(self, grid: MGRSGrid) -> None:
        codes = [cell.mgrs_code for cell in grid]
        assert len(codes) == len(set(codes))

    def test_mgrs_codes_are_seven_characters_wide(self, grid: MGRSGrid) -> None:
        assert grid.mgrs_codes.dtype == np.dtype("<U7")

    def test_mgrs_codes_sorted(self, grid: MGRSGrid) -> None:
        codes = [cell.mgrs_code for cell in grid]
        assert codes == sorted(codes)

    def test_geometries_intersect_aoi(self, grid: MGRSGrid) -> None:
        gdf = grid.to_geodataframe()
        assert gdf.geometry.intersects(ZURICH_AOI).all()

    def test_geobox_matches_from_mgrs(self, grid: MGRSGrid) -> None:
        """GeoBox from grid index must match MGRSGeoBox.from_mgrs."""
        for i in range(len(grid)):
            geobox_grid = grid[i]
            geobox_mgrs = MGRSGeoBox.from_mgrs(geobox_grid.mgrs_code)
            assert geobox_grid.affine == geobox_mgrs.affine, (
                f"{geobox_grid.mgrs_code}: grid affine {geobox_grid.affine} "
                f"!= from_mgrs affine {geobox_mgrs.affine}"
            )
            assert geobox_grid.crs == geobox_mgrs.crs
            assert geobox_grid.shape == geobox_mgrs.shape

    def test_geodataframe_geometry_sorted_with_codes(self) -> None:
        """Geometry column must stay aligned with MGRS codes after sorting."""
        geom = box(-158.5, 20.5, -157.0, 21.8)
        grid = MGRSGrid(geom)
        gdf = grid.to_geodataframe()

        row = gdf[gdf.mgrs_code == "04QFJ15"].iloc[0]

        assert row.easting == 610000
        assert row.northing == 2350000
        assert row.geometry.contains(box(-157.9, 21.28, -157.88, 21.30))


class TestMGRSGridFilterGeometryInput:
    """``filter_geometry`` accepts four container types and one CRS."""

    EXPECTED = len(MGRSGrid(ZURICH_AOI))

    def test_accepts_scalar_geometry(self) -> None:
        assert len(MGRSGrid(ZURICH_AOI)) == self.EXPECTED

    def test_accepts_geoseries(self) -> None:
        series = gpd.GeoSeries([ZURICH_AOI], crs="EPSG:4326")
        assert len(MGRSGrid(series)) == self.EXPECTED

    def test_accepts_geodataframe(self) -> None:
        gdf = gpd.GeoDataFrame({"geometry": [ZURICH_AOI]}, crs="EPSG:4326")
        # Accepted at runtime, but outside the annotated `filter_geometry` union.
        # pyrefly: ignore [bad-argument-type]
        assert len(MGRSGrid(gdf)) == self.EXPECTED

    def test_accepts_plain_list(self) -> None:
        # Accepted at runtime, but outside the annotated `filter_geometry` union.
        # pyrefly: ignore [bad-argument-type]
        assert len(MGRSGrid([ZURICH_AOI])) == self.EXPECTED

    def test_rejects_projected_crs(self) -> None:
        # A projected AOI would be read as degrees and select the wrong squares.
        series = gpd.GeoSeries([box(460000, 5240000, 480000, 5260000)], crs="EPSG:32632")
        with pytest.raises(ValueError, match="filter_geometry"):
            MGRSGrid(series)

    def test_empty_geometry_yields_empty_grid(self) -> None:
        grid = MGRSGrid(gpd.GeoSeries([Polygon()], crs="EPSG:4326"))
        assert len(grid) == 0

    def test_empty_geometry_does_not_displace_its_neighbours(self) -> None:
        # Empty geometries are nulled out, not dropped, to keep tree indices aligned.
        mixed = gpd.GeoSeries([Polygon(), ZURICH_AOI], crs="EPSG:4326")
        assert len(MGRSGrid(mixed)) == self.EXPECTED

    def test_many_parts_select_exactly_the_squares_they_intersect(self) -> None:
        parts = [box(8.0, 47.0, 8.2, 47.1), box(8.5, 47.6, 8.55, 47.65), box(5.9, 46.0, 6.3, 46.2)]
        covering = MGRSGrid(box(5.5, 45.5, 9.0, 48.0))
        hits = [any(square.intersects(part) for part in parts) for square in covering.geometries]

        grid = MGRSGrid(gpd.GeoSeries(parts, crs="EPSG:4326"))

        assert grid.mgrs_codes.tolist() == covering.mgrs_codes[hits].tolist()

    def test_leaves_the_callers_geometry_unprepared(self) -> None:
        aoi = box(8.4, 47.3, 8.6, 47.4)
        MGRSGrid(aoi)
        assert not is_prepared(aoi)


class TestMGRSGridInExceptionZones:
    """Grids built over the Norway and Svalbard exception zones."""

    @pytest.mark.parametrize(
        ("aoi", "expected_prefix"),
        [
            (box(15.0, 78.0, 15.3, 78.1), "33X"),  # Svalbard, widened zone 33
            (box(4.0, 60.0, 4.3, 60.1), "32V"),  # Norway, widened zone 32
            (box(1.0, 60.0, 1.3, 60.1), "31V"),  # Norway, narrowed zone 31
        ],
    )
    def test_squares_land_in_the_exception_zone(self, aoi: Polygon, expected_prefix: str) -> None:
        grid = MGRSGrid(aoi)

        assert len(grid) > 0
        assert {code[:3] for code in grid.mgrs_codes} == {expected_prefix}

    @pytest.mark.parametrize(
        "aoi",
        [
            box(15.0, 78.0, 15.3, 78.1),
            box(4.0, 60.0, 4.3, 60.1),
        ],
    )
    def test_geoboxes_round_trip_through_their_code(self, aoi: Polygon) -> None:
        # The grid and `from_mgrs` derive the CRS by different routes.
        grid = MGRSGrid(aoi)

        for square in grid:
            rebuilt = MGRSGeoBox.from_mgrs(square.mgrs_code)
            assert square.crs == rebuilt.crs
            assert square.affine == rebuilt.affine
            assert square.shape == rebuilt.shape

    def test_squares_intersect_the_aoi(self) -> None:
        aoi = box(15.0, 78.0, 15.3, 78.1)
        gdf = MGRSGrid(aoi).to_geodataframe()

        assert gdf.geometry.intersects(aoi).all()

    @pytest.mark.parametrize(
        "aoi",
        [
            box(2.5, 59.0, 3.5, 60.0),  # across 3 E, where zone 31V ends
            box(2.5, 63.5, 3.5, 64.5),  # where zone 31 widens again at 64 N
        ],
    )
    def test_zone_31v_edge_squares_keep_their_zone(self, aoi: Polygon) -> None:
        # Previously, zone-31 squares on the 3 E edge took the code of a zone-32 square.
        gdf = MGRSGrid(aoi).to_geodataframe()

        assert (gdf.mgrs_code.str[:2].astype(int) == gdf.zone).all()
        assert gdf.mgrs_code.is_unique

    def test_zone_31v_drops_squares_that_only_touch_the_zone(self) -> None:
        # Squares east of 3 E between 56 and 64 N lie outside zone 31 but for rounding.
        gdf = MGRSGrid(box(2.5, 59.0, 3.5, 60.0)).to_geodataframe()
        zone_31 = gdf[gdf.zone == 31]

        assert len(zone_31) > 0
        assert (zone_31.easting < 500_000).all()

    @pytest.mark.parametrize(("zone", "west"), [(32, 9.0), (34, 21.0), (36, 33.0)])
    def test_zones_without_band_x_name_squares_at_72n_in_band_w(
        self,
        zone: int,
        west: float,
    ) -> None:
        # Previously named one square per zone in band X, which `from_mgrs` rejected.
        gdf = MGRSGrid(box(west, 71.8, west + 3, 72.0)).to_geodataframe()
        codes = gdf[gdf.zone == zone].mgrs_code

        assert len(codes) > 0
        assert not codes.str[2].eq("X").any()

    def test_zone_31_squares_crossing_64n_keep_a_31v_code(self) -> None:
        # Their SW corner lies in 31V's truncated part, but they overlap zone 31 north of 64 N.
        gdf = MGRSGrid(box(2.5, 63.5, 3.5, 64.5)).to_geodataframe()
        crossing = gdf[(gdf.zone == 31) & (gdf.easting >= 500_000)]

        assert len(crossing) > 0
        assert crossing.mgrs_code.str.startswith("31V").any()


class TestMGRSGridAtAntimeridian:
    """Squares whose WGS84 outline crosses 180 degrees."""

    def test_crossing_squares_are_split_at_180(self) -> None:
        gdf = MGRSGrid(box(179.9, -17.0, 180.0, -16.9)).to_geodataframe()
        split = gdf[gdf.geom_type == "MultiPolygon"]

        assert len(split) > 0
        for square in split.geometry:
            beyond_180, before_180 = sorted(get_parts(square), key=lambda part: part.bounds[0])
            assert beyond_180.bounds[0] == -180
            assert before_180.bounds[2] == 180

    def test_squares_beyond_180_do_not_wrap_into_the_zone(self) -> None:
        # Previously squares west of 180 E wrapped into a globe-spanning box that
        # overlapped zone 2, far from them.
        gdf = MGRSGrid(box(-173.5, -72.1, -172.5, -71.9)).to_geodataframe()
        bounds = gdf.bounds

        assert len(gdf) > 0
        assert (bounds.maxx - bounds.minx < 1).all()


class TestMGRSGridSquareEdges:
    """Squares follow their UTM edges, which are curved in WGS84."""

    # Squares where a straight WGS84 edge strays furthest, 2 to 18 m, from the UTM one.
    CODES = (
        "32TMS35",  # 46 N
        "33XWN08",  # 84 N
        "21CWM07",  # 80 S
        "31NAA73",  # equator, at the zone edge
        # North edges halfway along a 100 km square, whose straight edge strays by 1 to 2 km.
        "33XWN49",
        "21CWM49",
    )
    EDGES = ("north", "south", "east", "west")

    @staticmethod
    def _near_edge(mgrs_code: str, edge: str, inset: float) -> BaseGeometry:
        """Return a WGS84 point ``inset`` metres inside the middle of a square's edge."""
        geobox = MGRSGeoBox.from_mgrs(mgrs_code)
        minx, miny, maxx, maxy = geobox.extent.geom.bounds
        x, y = {
            "north": ((minx + maxx) / 2, maxy - inset),
            "south": ((minx + maxx) / 2, miny + inset),
            "east": (maxx - inset, (miny + maxy) / 2),
            "west": (minx + inset, (miny + maxy) / 2),
        }[edge]
        return transform_shapely(Point(x, y), mgrs_to_crs(mgrs_code), CRS(4326))

    @pytest.mark.parametrize("edge", EDGES)
    @pytest.mark.parametrize("mgrs_code", CODES)
    def test_point_just_inside_selects_only_its_square(self, mgrs_code: str, edge: str) -> None:
        # Previously straight WGS84 edges put such points in a neighbouring square, or in none.
        grid = MGRSGrid(self._near_edge(mgrs_code, edge, inset=0.1))

        assert grid.mgrs_codes.tolist() == [mgrs_code]

    @pytest.mark.parametrize("edge", EDGES)
    @pytest.mark.parametrize("mgrs_code", CODES)
    def test_point_just_outside_skips_the_square(self, mgrs_code: str, edge: str) -> None:
        grid = MGRSGrid(self._near_edge(mgrs_code, edge, inset=-0.1))

        assert mgrs_code not in grid.mgrs_codes

    @pytest.mark.parametrize("mgrs_code", CODES)
    def test_geometry_is_within_tolerance_of_the_utm_square(self, mgrs_code: str) -> None:
        square = MGRSGeoBox.from_mgrs(mgrs_code).extent.geom
        utm_crs = mgrs_to_crs(mgrs_code)
        grid = MGRSGrid(transform_shapely(square.centroid, utm_crs, CRS(4326)))
        (index,) = np.flatnonzero(grid.mgrs_codes == mgrs_code)
        # Fill in the straight WGS84 edges so they keep their shape in UTM.
        footprint = transform_shapely(segmentize(grid.geometries[index], 1e-4), CRS(4326), utm_crs)

        assert hausdorff_distance(footprint, square, densify=1e-3) < _EDGE_TOLERANCE


@pytest.mark.parametrize(
    "aoi",
    [
        box(-158.5, 20.5, -157.0, 21.8),  # Hawaii
        box(-75.5, -1.0, -74.5, 1.0),  # across the equator
        box(-73.5, -50.0, -72.5, -49.0),  # Patagonia
        box(166.0, -80.3, 167.5, -79.6),  # band C, at 80 S
        box(2.5, 55.5, 3.5, 64.5),  # Norway, both ends of zone 31V
        box(14.0, 79.5, 16.0, 80.5),  # Svalbard, band X
        box(9.0, 71.8, 12.0, 72.0),  # zone 32 at 72 N, where band X is absent
        box(179.9, -17.0, 180.0, -16.9),  # Fiji, across the antimeridian
    ],
)
def test_grid_squares_round_trip_through_from_mgrs(aoi: Polygon) -> None:
    grid = MGRSGrid(aoi)

    assert len(grid) > 0
    assert len(set(grid.mgrs_codes)) == len(grid)
    for square in grid:
        rebuilt = MGRSGeoBox.from_mgrs(square.mgrs_code)
        assert square.crs == rebuilt.crs
        assert square.affine == rebuilt.affine


# ---------------------------------------------------------------------------
# MGRSGeoBox
# ---------------------------------------------------------------------------


class TestMGRSGeoBox:
    """Tests for ``MGRSGeoBox``."""

    def test_mgrs_code_attribute(self) -> None:
        crs = CRS.from_epsg(32632)
        affine = Affine(10, 0, 400000, 0, -10, 5300000)
        cell = MGRSGeoBox("32TMT64", (1000, 1000), affine, crs)
        assert cell.mgrs_code == "32TMT64"

    def test_from_mgrs(self) -> None:
        cell = MGRSGeoBox.from_mgrs("32TMT64")
        assert cell.mgrs_code == "32TMT64"
        assert cell.crs.to_epsg() == 32632

    def test_crs_is_never_none(self) -> None:
        # Previously typed `CRS | None`, inherited from GeoBox.
        cell = MGRSGeoBox.from_mgrs("32TMT64")
        assert_type(cell.crs, odc.geo.crs.CRS)
        assert isinstance(cell.crs, odc.geo.crs.CRS)

    @pytest.mark.parametrize(
        ("mgrs_code", "expected"),
        [("4QFJ15", "04QFJ15"), ("32tmt64", "32TMT64"), (" 32TMT64 ", "32TMT64")],
    )
    def test_from_mgrs_normalises_the_code(self, mgrs_code: str, expected: str) -> None:
        # Previously kept the caller's spelling, which differed from MGRSGrid's codes.
        assert MGRSGeoBox.from_mgrs(mgrs_code).mgrs_code == expected

    def test_from_mgrs_rejects_non_positive_resolution(self) -> None:
        with pytest.raises(ValueError, match="resolution must be positive"):
            MGRSGeoBox.from_mgrs("32TMT64", resolution=0)

    def test_from_mgrs_rejects_indivisible_resolution(self) -> None:
        # 3 m does not evenly divide the 10 km cell.
        with pytest.raises(ValueError, match="evenly divide"):
            MGRSGeoBox.from_mgrs("32TMT64", resolution=3)

    def test_from_mgrs_rejects_wrong_precision(self) -> None:
        # A 100 km reference must not be silently treated as a 10 km cell.
        with pytest.raises(ValueError, match="10 km MGRS reference"):
            MGRSGeoBox.from_mgrs("32TMT")

    # SW corners as computed by GeoTrans.
    @pytest.mark.parametrize(
        ("mgrs_code", "epsg", "easting", "northing"),
        [
            ("32TMT64", 32632, 460_000, 5_240_000),
            ("04QFJ15", 32604, 610_000, 2_350_000),
            ("4QFJ15", 32604, 610_000, 2_350_000),
            ("33XWG06", 32633, 500_000, 8_660_000),
            ("31VCH41", 32631, 340_000, 6_710_000),
            ("34DEF12", 32734, 510_000, 2_020_000),
            ("23MPN98", 32723, 690_000, 9_280_000),
            ("58CEU21", 32758, 520_000, 1_310_000),
            ("17NQA00", 32617, 700_000, 0),
            ("60XWG00", 32660, 500_000, 8_100_000),
            ("01CDN90", 32701, 490_000, 1_200_000),
            ("18LUL55", 32718, 350_000, 8_550_000),
            ("32tmt64", 32632, 460_000, 5_240_000),
        ],
    )
    def test_from_mgrs_places_the_square(
        self,
        mgrs_code: str,
        epsg: int,
        easting: int,
        northing: int,
    ) -> None:
        cell = MGRSGeoBox.from_mgrs(mgrs_code)

        assert cell.crs is not None
        assert cell.crs.to_epsg() == epsg
        assert cell.affine == Affine(10, 0, easting, 0, -10, northing + 10_000)

    @pytest.mark.parametrize(
        ("mgrs_code", "match"),
        [
            ("32XMG00", "zone 32 has no band X"),
            ("32TAT64", "has no square AT"),  # zone 32 columns run J-R
            ("32TMW64", "has no square MW"),  # rows run A-V
            ("61TMT64", "UTM zone"),
            ("32TMA00", "outside latitude band T"),
            ("21MZB00", "outside latitude band M"),  # north of the equator
            ("31VFH00", "outside UTM zone 31N"),  # east of where 31V ends at 3 E
            ("31VEH00", "outside UTM zone 31N"),  # touches 31V only along 3 E
            ("31XGF00", "outside UTM zone 31N"),  # east of 31X, which ends at 9 E
            ("01CAM00", "outside UTM zone 1S"),  # 400 km west of the meridian at 80 S
        ],
    )
    def test_from_mgrs_rejects_squares_outside_zone_and_band(
        self,
        mgrs_code: str,
        match: str,
    ) -> None:
        with pytest.raises(ValueError, match=match):
            MGRSGeoBox.from_mgrs(mgrs_code)


# ---------------------------------------------------------------------------
# Thread safety
# ---------------------------------------------------------------------------

# Threads that look up squares on both sides of the zone 31/32 boundary at 6 E.
_THREADED_LOOKUPS = """
import threading
from shapely import box
from freezebase.mgrs import MGRSGeoBox, MGRSGrid

def work() -> None:
    for _ in range(2):
        grid = MGRSGrid(box(5.0, 45.0, 7.0, 47.0))
        for code in grid.mgrs_codes[::8]:
            MGRSGeoBox.from_mgrs(code)

threads = [threading.Thread(target=work) for _ in range(16)]
for thread in threads:
    thread.start()
for thread in threads:
    thread.join()
"""


class TestThreadSafety:
    """MGRS lookups from several threads at once."""

    @pytest.mark.parametrize(
        ("lookup", "zones"),
        [
            pytest.param(lambda: MGRSGrid(box(5.0, 45.0, 7.0, 47.0)), [31, 32], id="grid"),
            pytest.param(lambda: MGRSGeoBox.from_mgrs("31TGK35"), [31], id="from_mgrs"),
        ],
    )
    def test_lookups_leave_the_shared_zone_geometries_unprepared(
        self,
        lookup: Callable[[], object],
        zones: list[int],
    ) -> None:
        # Previously both lookups prepared the zone geometry that every thread shares.
        lookup()
        for zone in zones:
            assert not is_prepared(_zone_geometry(zone, "N"))

    def test_lookups_do_not_share_the_zone_geometry_utm_zones_hands_out(self) -> None:
        public = UTMZones().get_zone_geometry(31, "N")
        assert _zone_geometry(31, "N") is not public
        assert _zone_geometry(31, "N").equals_exact(public, tolerance=0)

    def test_concurrent_lookups_near_a_zone_boundary(self) -> None:
        # Previously crashed with a segmentation fault; a subprocess keeps pytest alive.
        result = subprocess.run(  # noqa: S603  # this interpreter
            [sys.executable, "-X", "faulthandler", "-c", _THREADED_LOOKUPS],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        assert result.returncode == 0, f"exit {result.returncode}: {result.stderr}"


class TestMgrsToCrs:
    """Tests for ``mgrs_to_crs``."""

    def test_two_digit_zone(self) -> None:
        assert mgrs_to_crs("32TMT64").to_epsg() == 32632

    def test_single_digit_zone(self) -> None:
        # Previously failed because a two-digit zone was assumed.
        assert mgrs_to_crs("4QFJ15").to_epsg() == 32604

    def test_southern_band(self) -> None:
        assert mgrs_to_crs("34DEF12").to_epsg() == 32734

    def test_rejects_malformed(self) -> None:
        with pytest.raises(ValueError, match="Malformed MGRS"):
            mgrs_to_crs("not-mgrs")
