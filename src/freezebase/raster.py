"""Rasterio helpers for local and S3-backed files."""

from __future__ import annotations

from contextlib import AbstractContextManager, contextmanager
import copy
import logging
from pathlib import Path
from secrets import token_hex
import shutil
import tempfile
from typing import TYPE_CHECKING, Any, Literal, cast, overload

import numpy as np
from pyproj import CRS
from pyproj.exceptions import CRSError
import rasterio
import rasterio.env
from rasterio.io import MemoryFile
import rasterio.shutil
from upath import UPath

from freezebase.download import TRANSIENT_HTTP_STATUS_CODES
from freezebase.errors import RasterWriteError
from freezebase.utils import file_sha256

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Mapping, Sequence

    from rasterio.enums import ColorInterp
    from rasterio.io import DatasetReader, DatasetWriter

    from freezebase.vrt import VRT

logger = logging.getLogger(__name__)

RASTERIO_PROFILE_DEFAULTS = {
    "driver": "GTiff",
    "tiled": True,
    "blockxsize": 512,
    "blockysize": 512,
    "interleave": "pixel",
    "compress": "deflate",
    # IF_NEEDED never picks BigTIFF for a compressed file, which then fails past 4 GB.
    "bigtiff": "IF_SAFER",
}
"""Default ``GTiff`` profile: tiled, compressed, without overviews."""

type AnyPath = str | Path | UPath

COG_PROFILE: dict[str, Any] = {
    "driver": "COG",
    "compress": "deflate",
    "blocksize": 512,
    "overviews": "IGNORE_EXISTING",
    # AVERAGE skips NODATA pixels.
    "overview_resampling": "AVERAGE",
    # Select the predictor from the data type.
    "predictor": "YES",
    "overview_predictor": "YES",
    # IF_NEEDED never picks BigTIFF for a compressed file, which then fails past 4 GB.
    "bigtiff": "IF_SAFER",
}
"""Default GDAL ``COG`` creation profile."""

# GDAL retries independently from botocore/s3fs.
GDAL_HTTP_RETRY_CODES = ",".join(str(code) for code in sorted({403, *TRANSIENT_HTTP_STATUS_CODES}))
GDAL_HTTP_MAX_RETRY = 5
GDAL_HTTP_RETRY_DELAY_S = 1

GDAL_HTTP_OPTIONS: Mapping[str, str] = {
    "GDAL_HTTP_TIMEOUT": "30",
    "GDAL_HTTP_CONNECTTIMEOUT": "10",
    "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
    "VSI_CACHE": "TRUE",
    "VSI_CACHE_SIZE": "25000000",
    "GDAL_HTTP_MAX_RETRY": str(GDAL_HTTP_MAX_RETRY),
    "GDAL_HTTP_RETRY_DELAY": str(GDAL_HTTP_RETRY_DELAY_S),
    "GDAL_HTTP_RETRY_CODES": GDAL_HTTP_RETRY_CODES,
}
"""GDAL configuration for reading public ``http(s)`` rasters through ``/vsicurl/``."""

_SHA256_MULTIHASH_PREFIX = "1220"
"""Multihash function+length header for a raw SHA-256 digest, per ``file:checksum``."""

_COG_CREATION_OPTIONS = (
    "bigtiff",
    "blocksize",
    "compress",
    "geotiff_version",
    "interleave",
    "level",
    "max_z_error",
    "max_z_error_overview",
    "nbits",
    "num_threads",
    "overviews",
    "overview_count",
    "overview_quality",
    "overview_resampling",
    "overview_predictor",
    "overview_compress",
    "predictor",
    "quality",
    "sparse_ok",
    "statistics",
)

# COG options that reproject the output away from the grid the caller built.
_COG_REPROJECTION_OPTIONS = (
    "add_alpha",
    "aligned_levels",
    "extent",
    "res",
    "target_srs",
    "tiling_scheme",
    "warp_resampling",
    "zoom_level",
    "zoom_level_strategy",
)

_COG_OPTION_NAMES = frozenset(_COG_CREATION_OPTIONS + _COG_REPROJECTION_OPTIONS)


@contextmanager
def http_env(**options: str) -> Generator[None]:
    """Return a rasterio environment for public HTTP(S) sources, without credentials.

    Parameters
    ----------
    **options : str
        GDAL configuration options that override `GDAL_HTTP_OPTIONS`.

    Returns
    -------
    AbstractContextManager
        Context manager that applies the options while active.
    """
    # Typed `Any`, since a `str` value could otherwise bind Env's own keyword arguments.
    env_options: dict[str, Any] = {**GDAL_HTTP_OPTIONS, **options}
    with rasterio.env.Env(**env_options):
        yield


@contextmanager
def _env_for_path(path: AnyPath) -> Generator[None]:
    """Enter a local, credentialed S3 or public HTTP(S) rasterio environment.

    Raises
    ------
    ValueError
        If ``path`` uses a protocol other than local (``""``), ``"s3"``, ``"http"`` or ``"https"``.
    """
    path = UPath(path)
    match path.protocol:
        case "":
            with rasterio.env.Env():
                yield
        case "s3":
            # Lazy import: keeps botocore/s3fs (the `[s3]` extra) out of the base import.
            from freezebase.s3 import s3_env  # noqa: PLC0415

            with s3_env(path):
                yield
        case "http" | "https":
            with http_env():
                yield
        case p:
            msg = f"Unsupported protocol '{p}'."
            raise ValueError(msg)


def _to_vsi_uri(path: AnyPath) -> str:
    """Return a GDAL path, converting S3 and HTTP(S) paths to ``/vsis3/`` and ``/vsicurl/`` URIs.

    Raises
    ------
    ValueError
        If ``path`` uses a protocol other than local (``""``), ``"s3"``, ``"http"`` or ``"https"``.
    """
    path = UPath(path)
    match path.protocol:
        case "":
            return str(path)
        case "s3":
            return f"/vsis3/{path.path}"
        case "http" | "https":
            return f"/vsicurl/{path}"
        case p:
            msg = f"Unsupported protocol '{p}'."
            raise ValueError(msg)


def _upload(src: bytes | Path, dst: UPath) -> None:
    """Upload an encoded raster to S3; GDAL never writes to ``/vsis3/`` itself."""
    # Lazy import: keeps botocore/s3fs (the `[s3]` extra) out of the base import.
    from freezebase.s3 import upload_object  # noqa: PLC0415

    upload_object(src, dst)


@contextmanager
def _rasterio_open(
    path: AnyPath,
    mode: Literal["r", "r+", "w", "w+"] = "r",
    **kwargs: Any,
) -> Generator[DatasetReader | DatasetWriter]:
    """Yield a dataset in the appropriate rasterio environment."""
    path = UPath(path)
    if mode != "r" and path.protocol == "s3":
        with _staged_s3_open(path, mode, **kwargs) as dataset:
            yield dataset
        return
    with _env_for_path(path), rasterio.open(str(path), mode, **kwargs) as dataset:
        yield dataset


@contextmanager
def _staged_s3_open(
    path: UPath,
    mode: Literal["r+", "w", "w+"],
    **kwargs: Any,
) -> Generator[DatasetWriter]:
    """Open a local copy of an S3 raster, uploaded once the dataset closes cleanly."""
    with tempfile.TemporaryDirectory(prefix="freezebase-") as tmp:
        local = Path(tmp) / path.name
        if mode == "r+":
            path.fs.get_file(str(path.path), str(local))
        # The S3 environment serves any remote source the local copy references.
        with _env_for_path(path), rasterio.open(local, mode, **kwargs) as dataset:
            yield dataset
        _upload(local, path)


@overload
def rasterio_open(
    path: AnyPath,
    mode: Literal["r"] = ...,
    **kwargs: Any,
) -> AbstractContextManager[DatasetReader]: ...
@overload
def rasterio_open(
    path: AnyPath,
    mode: Literal["r+", "w", "w+"],
    **kwargs: Any,
) -> AbstractContextManager[DatasetWriter]: ...
def rasterio_open(
    path: AnyPath,
    mode: Literal["r", "r+", "w", "w+"] = "r",
    **kwargs: Any,
) -> AbstractContextManager[DatasetReader | DatasetWriter]:
    """Open a local, S3-backed or public HTTP(S) rasterio dataset.

    On S3, a write mode opens a local copy that is uploaded once the dataset
    closes without an error; ``"r+"`` downloads the object first.

    Parameters
    ----------
    path : str | Path | UPath
        Raster path. An S3 ``UPath`` supplies its storage options to GDAL.
    mode : {"r", "r+", "w", "w+"}, optional
        File mode passed directly to ``rasterio.open``. Defaults to ``"r"``.
    **kwargs : Any
        Additional arguments for ``rasterio.open``.

    Returns
    -------
    AbstractContextManager
        Context manager yielding a dataset reader or writer.

    Raises
    ------
    ValueError
        If ``path`` uses a protocol other than local (``""``), ``"s3"``, ``"http"`` or ``"https"``.
    """
    return _rasterio_open(path, mode, **kwargs)


def build_rasterio_profile(*profiles: dict[str, Any] | None) -> dict[str, Any]:
    """Merge profiles over :data:`RASTERIO_PROFILE_DEFAULTS` in order.

    Parameters
    ----------
    *profiles : dict[str, Any] or None
        Profile dicts to merge, in order of increasing precedence.

    Returns
    -------
    dict[str, Any]
        Merged rasterio profile.
    """
    dst_profile = RASTERIO_PROFILE_DEFAULTS.copy()
    for profile in profiles:
        if profile is not None:
            dst_profile.update(profile)
    return dst_profile


def _inject_band_metadata(
    dst_file: AnyPath,
    *,
    band_names: list[str] | None = None,
    color_interp: list[ColorInterp] | None = None,
    tags: Mapping[str, str] | None = None,
    band_tags: Sequence[Mapping[str, str]] | None = None,
    units: list[str] | None = None,
) -> None:
    """Update raster metadata in place."""
    if all(x is None for x in (band_names, color_interp, tags, band_tags, units)):
        return
    with rasterio_open(dst_file, "r+", IGNORE_COG_LAYOUT_BREAK="YES") as ds:
        _apply_band_metadata(
            ds,
            band_names=band_names,
            color_interp=color_interp,
            tags=tags,
            band_tags=band_tags,
            units=units,
        )


def _check_band_lengths(count: int, **sequences: Sequence[Any] | None) -> None:
    """Reject a per-band sequence that does not hold exactly one entry per band."""
    for name, values in sequences.items():
        if values is not None and len(values) != count:
            msg = f"{name} must hold one entry per band; got {len(values)} for {count} bands."
            raise ValueError(msg)


def _apply_band_metadata(
    ds: DatasetWriter,
    *,
    band_names: list[str] | None = None,
    color_interp: list[ColorInterp] | None = None,
    tags: Mapping[str, str] | None = None,
    band_tags: Sequence[Mapping[str, str]] | None = None,
    units: list[str] | None = None,
) -> None:
    """Write metadata to an open dataset.

    Raises
    ------
    ValueError
        If a per-band sequence length does not match the band count.
    """
    _check_band_lengths(
        ds.count,
        band_names=band_names,
        color_interp=color_interp,
        band_tags=band_tags,
        units=units,
    )
    if band_names is not None:
        for i, name in enumerate(band_names, 1):
            ds.set_band_description(i, name)
    if color_interp is not None:
        ds.colorinterp = color_interp
    if tags is not None:
        ds.update_tags(0, **tags)
    if band_tags is not None:
        for i, band in enumerate(band_tags, 1):
            ds.update_tags(i, **band)
    if units is not None:
        for i, unit in enumerate(units, 1):
            ds.set_band_unit(i, unit)


def get_utm_zone_string(projparams: Any) -> str:
    """Return a zero-padded UTM zone identifier.

    Parameters
    ----------
    projparams : Any
        Value accepted by ``pyproj.CRS``.

    Returns
    -------
    str
        UTM zone such as ``"32N"`` or ``"01S"``.

    Raises
    ------
    ValueError
        If the CRS is invalid or has no UTM zone.
    """
    try:
        crs = CRS(projparams)
    except CRSError as err:
        msg = f"Invalid `projparams` {projparams!r}, could not initialize `pyproj.CRS`."
        raise ValueError(msg) from err

    utm_zone = crs.utm_zone
    if utm_zone is None:
        msg = f"Could not extract CRS identifier from: {crs.name}"
        raise ValueError(msg)
    zone_number = utm_zone[:-1]
    hemisphere_letter = utm_zone[-1]

    return f"{int(zone_number):02d}{hemisphere_letter}"


def get_epsg_string(projparams: Any) -> str:
    """Return an ``EPSG:<code>`` identifier.

    Parameters
    ----------
    projparams : Any
        Value accepted by ``pyproj.CRS``.

    Returns
    -------
    str
        Identifier such as ``"EPSG:4326"``.

    Raises
    ------
    ValueError
        If the CRS is invalid or has no EPSG code.
    """
    try:
        crs = CRS(projparams)
    except CRSError as err:
        msg = f"Invalid `projparams` {projparams!r}, could not initialize `pyproj.CRS`."
        raise ValueError(msg) from err

    epsg_code = crs.to_epsg()
    if epsg_code is None:
        msg = f"Could not extract EPSG code from: {crs.name}"
        raise ValueError(msg)

    return f"EPSG:{epsg_code}"


def utm_zone_to_crs(utm_zone: str) -> CRS:
    """Create a CRS from a UTM zone.

    Parameters
    ----------
    utm_zone : str
        UTM zone such as ``"32N"`` or ``"01S"``.

    Returns
    -------
    pyproj.CRS
        The coordinate reference system.

    Raises
    ------
    ValueError
        If ``utm_zone`` is malformed, the zone is outside 1-60, or the
        hemisphere is not ``'N'``/``'S'``.
    """
    hemisphere = utm_zone[-1:]
    if hemisphere not in ("N", "S"):
        msg = f"UTM zone hemisphere must be 'N' or 'S', got {utm_zone!r}."
        raise ValueError(msg)
    try:
        zone_number = int(utm_zone[:-1])
    except ValueError as err:
        msg = f"Invalid UTM zone string {utm_zone!r}: zone number is not an integer."
        raise ValueError(msg) from err
    if not 1 <= zone_number <= 60:  # noqa: PLR2004
        msg = f"UTM zone must be in [1, 60], got {zone_number} from {utm_zone!r}."
        raise ValueError(msg)
    epsg_code = 32600 + zone_number if hemisphere == "N" else 32700 + zone_number
    return CRS.from_epsg(epsg_code)


def group_tiffs_by_crs(src_tiffs: Sequence[AnyPath]) -> dict[str, list[UPath]]:
    """Group GeoTIFFs by CRS.

    Parameters
    ----------
    src_tiffs : Sequence[str | Path | UPath]
        GeoTIFF paths.

    Returns
    -------
    dict[str, list[UPath]]
        Paths keyed by ``UTM<zone>`` or ``EPSG<code>``.

    Raises
    ------
    ValueError
        If ``src_tiffs`` is empty.
    TypeError
        If a file has no CRS.
    FileNotFoundError
        If any source file does not exist.
    """
    if not src_tiffs:
        msg = "src_tiffs list cannot be empty"
        raise ValueError(msg)

    groups: dict[str, list[UPath]] = {}

    for src_tiff in src_tiffs:
        src_path = UPath(src_tiff)

        if not src_path.exists():
            msg = f"Source file not found: {src_path}"
            raise FileNotFoundError(msg)

        with rasterio_open(src_path) as src:
            if src.crs is None:
                msg = f"File has no CRS: {src_path}"
                raise TypeError(msg)

            crs = CRS.from_user_input(src.crs)
            try:
                utm_str = get_utm_zone_string(crs)
                crs_str = "UTM" + utm_str
            except ValueError:
                epsg_str = get_epsg_string(crs)
                crs_str = epsg_str.replace(":", "")

        if crs_str not in groups:
            groups[crs_str] = []
        groups[crs_str].append(src_path)

        logger.debug("Grouped %s into CRS group '%s'", src_path.name, crs_str)

    logger.info("Grouped %d files into %d CRS groups", len(src_tiffs), len(groups))
    return groups


# Dataset properties, which a raster's creation options never hold.
_DATASET_KEYS = ("driver", "dtype", "nodata", "crs", "transform", "count", "width", "height")
_GTIFF_ONLY_KEYS = ("tiled", "blockxsize", "blockysize", "interleave")


def _creation_options(profile: Mapping[str, Any], driver: str) -> dict[str, Any]:
    """Return ``profile`` without dataset keys, nor the TIFF-only ones another driver lacks."""
    dropped = _DATASET_KEYS if driver == "GTiff" else _DATASET_KEYS + _GTIFF_ONLY_KEYS
    if driver.upper() not in _GEOTIFF_DRIVERS:
        dropped += ("bigtiff",)
    return {key: value for key, value in profile.items() if key not in dropped}


def rewrite_tiff(
    src_file: AnyPath | VRT,
    dst_file: AnyPath,
    profile: dict[str, Any] | None = None,
    *,
    band_names: list[str] | None = None,
    color_interp: list[ColorInterp] | None = None,
    tags: Mapping[str, str] | None = None,
    band_tags: Sequence[Mapping[str, str]] | None = None,
    units: list[str] | None = None,
    move: bool = False,
) -> None:
    """Rewrite a raster file or ``VRT`` locally or on S3 while preserving metadata.

    The staged write leaves an existing destination untouched on failure.

    Parameters
    ----------
    src_file : str | Path | UPath | VRT
        Source file or VRT.
    dst_file : str | Path | UPath
        Destination file. May equal ``src_file`` for an in-place rewrite.
    profile : dict[str, Any] or None, optional
        Output profile. For ``GTiff`` and ``COG``, overrides of
        ``RASTERIO_PROFILE_DEFAULTS``; another driver gets only these options.
    band_names : list[str] or None, optional
        Band descriptions. Defaults to the source descriptions.
    color_interp : list[ColorInterp] or None, optional
        Color interpretation. Defaults to the source values.
    tags : Mapping[str, str] or None, optional
        Dataset tags to merge.
    band_tags : Sequence[Mapping[str, str]] or None, optional
        Per-band tags to merge.
    units : list[str] or None, optional
        Band units. Defaults to the source values.
    move : bool, default False
        Delete the source after a successful rewrite to a different path.

    Raises
    ------
    ValueError
        If ``move`` is set for a ``VRT`` source, a per-band sequence does not hold one
        entry per band, or the bands of a ``VRT`` differ in dtype or nodata.
    RasterWriteError
        If the rewrite fails, also when the driver writes several files or GeoTIFF cannot
        store the CRS.
    """
    from freezebase.vrt import VRT  # noqa: PLC0415  # freezebase.vrt imports raster

    if isinstance(src_file, VRT) and move:
        msg = "move needs a source file"
        raise ValueError(msg)
    dst_file = UPath(dst_file)

    driver = (profile or {}).get("driver", "GTiff")
    # The GTiff defaults are TIFF options, which another driver does not take.
    if str(driver).upper() in _GEOTIFF_DRIVERS:
        dst_profile = build_rasterio_profile(profile)
    else:
        dst_profile = dict(profile or {})
    dst_profile = _creation_options(dst_profile, driver)

    if isinstance(src_file, VRT):
        _rewrite_vrt(
            src_file,
            dst_file,
            driver=driver,
            dst_profile=dst_profile,
            band_names=band_names,
            color_interp=color_interp,
            tags=tags,
            band_tags=band_tags,
            units=units,
        )
        logger.debug("Rewrote a VRT to '%s'", dst_file.name)
        return

    src_file = UPath(src_file)
    in_place = src_file == dst_file
    per_band = {
        "band_names": band_names,
        "color_interp": color_interp,
        "band_tags": band_tags,
        "units": units,
    }
    if any(v is not None for v in per_band.values()):
        try:
            with rasterio_open(src_file) as src:
                count = src.count
        except Exception as e:
            msg = f"Failed to rewrite GeoTIFF: {e}"
            raise RasterWriteError(msg) from e
        _check_band_lengths(count, **per_band)
    # The stage helpers configure each backend independently.
    stage = _rewrite_via_memory if dst_file.protocol == "s3" else _rewrite_via_tempfile
    try:
        stage(
            src_file,
            dst_file,
            driver=driver,
            dst_profile=dst_profile,
            band_names=band_names,
            color_interp=color_interp,
            tags=tags,
            band_tags=band_tags,
            units=units,
        )
    except Exception as e:
        msg = f"Failed to rewrite GeoTIFF: {e}"
        raise RasterWriteError(msg) from e

    if move and not in_place:
        src_file.unlink()

    logger.debug("Rewrote GeoTIFF from '%s' to '%s'", src_file.name, dst_file.name)


def _rewrite_vrt(
    vrt: VRT,
    dst_file: UPath,
    *,
    driver: str,
    dst_profile: dict[str, Any],
    band_names: list[str] | None,
    color_interp: list[ColorInterp] | None,
    tags: Mapping[str, str] | None,
    band_tags: Sequence[Mapping[str, str]] | None,
    units: list[str] | None,
) -> None:
    """Apply the metadata to a copy of ``vrt`` and encode it in one staged copy."""
    vrt = copy.deepcopy(vrt)
    # Outside the try: a bad argument is the caller's ValueError, as in write_cog.
    _apply_vrt_metadata(
        vrt,
        band_names=band_names,
        color_interp=color_interp,
        tags=tags,
        band_tags=band_tags,
        units=units,
    )
    # profile dtype and nodata are ignored here, so mixed bands would be coerced.
    _require_uniform_bands(vrt)
    try:
        # Entered in the main thread: credentials set in a worker don't reach GDAL's readers.
        with vrt.env():
            _encode(vrt.to_xml(), dst_file, {"driver": driver, **dst_profile}, checksum=False)
    except Exception as e:
        msg = f"Failed to rewrite GeoTIFF: {e}"
        raise RasterWriteError(msg) from e


def _rewrite_via_memory(
    src_file: UPath,
    dst_file: UPath,
    *,
    driver: str,
    dst_profile: dict[str, Any],
    band_names: list[str] | None,
    color_interp: list[ColorInterp] | None,
    tags: Mapping[str, str] | None,
    band_tags: Sequence[Mapping[str, str]] | None,
    units: list[str] | None,
) -> None:
    """Stage in memory with the metadata, then encode and upload it in one put."""
    with MemoryFile() as memfile:
        with _env_for_path(src_file):
            rasterio.shutil.copy(_to_vsi_uri(src_file), memfile.name, driver="GTiff")
        _inject_band_metadata(
            memfile.name,
            band_names=band_names,
            color_interp=color_interp,
            tags=tags,
            band_tags=band_tags,
            units=units,
        )
        _encode(memfile.name, dst_file, {"driver": driver, **dst_profile}, checksum=False)


def _rewrite_via_tempfile(
    src_file: UPath,
    dst_file: UPath,
    *,
    driver: str,
    dst_profile: dict[str, Any],
    band_names: list[str] | None,
    color_interp: list[ColorInterp] | None,
    tags: Mapping[str, str] | None,
    band_tags: Sequence[Mapping[str, str]] | None,
    units: list[str] | None,
) -> None:
    """Encode beside a local destination, then atomically replace it."""
    metadata = {
        "band_names": band_names,
        "color_interp": color_interp,
        "tags": tags,
        "band_tags": band_tags,
        "units": units,
    }
    options = {"driver": driver, **dst_profile}
    if driver != "GTiff" and any(
        v is not None for k, v in metadata.items() if k != "color_interp"
    ):
        # Other drivers cannot update in place, so the metadata goes into a GTiff stage.
        stage = dst_file.with_name(f".{dst_file.name}.{token_hex(8)}.stage.tif")
        try:
            with _env_for_path(src_file):
                rasterio.shutil.copy(_to_vsi_uri(src_file), _to_vsi_uri(stage), driver="GTiff")
            _inject_band_metadata(stage, **metadata)
            _encode(_to_vsi_uri(stage), dst_file, options, checksum=False)
        finally:
            stage.unlink(missing_ok=True)
            stage.with_name(f"{stage.name}.aux.xml").unlink(missing_ok=True)
        return
    with _env_for_path(src_file):
        _encode(
            _to_vsi_uri(src_file),
            dst_file,
            options,
            checksum=False,
            finish=lambda encoded: _inject_band_metadata(encoded, **metadata),
        )


def _cog_creation_options(profile: Mapping[str, Any]) -> dict[str, Any]:
    """Merge the profile's COG creation options over ``COG_PROFILE``."""
    options = COG_PROFILE | {key: profile[key] for key in _COG_CREATION_OPTIONS if key in profile}
    # LERC does not use predictors.
    if str(options.get("compress", "")).lower().startswith("lerc"):
        options.pop("predictor", None)
        options.pop("overview_predictor", None)
    return options


def _lowercase_cog_options(profile: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """Spell the profile's ``COG`` option keys in lowercase; a later spelling wins."""
    if profile is None:
        return None
    # GDAL creation options are case-insensitive; raster metadata keys are not.
    return {
        key.lower() if isinstance(key, str) and key.lower() in _COG_OPTION_NAMES else key: value
        for key, value in profile.items()
    }


def _reject_reprojection_options(profile: Mapping[str, Any] | None) -> None:
    """Raise if ``profile`` asks the COG driver to reproject."""
    keys = [key for key in _COG_REPROJECTION_OPTIONS if key in (profile or {})]
    if keys:
        msg = (
            f"write_cog does not reproject, but {', '.join(keys)} would change the output "
            "grid. Reproject with freezebase.vrt.reproject first."
        )
        raise ValueError(msg)


def _require_profile(profile: dict[str, Any] | None) -> dict[str, Any]:
    """Return the profile an array write needs."""
    if profile is None:
        msg = "profile is required when writing an array."
        raise ValueError(msg)
    return profile


def _wrap_for_nodata(vrt: VRT, nodata: float | None) -> VRT:
    """Nest ``vrt`` under bands with a new nodata, mapping its old nodata pixels to it."""
    # The private stack: ``vrt`` is already the caller's copy.
    from freezebase.vrt._builders import _stack  # noqa: PLC0415  # freezebase.vrt imports raster
    from freezebase.vrt._model import _nodata_equal  # noqa: PLC0415

    if nodata is None or all(_nodata_equal(band.nodata, nodata) for band in vrt.bands):
        return vrt
    wrapper = _stack([vrt])
    wrapper.metadata = dict(vrt.metadata)
    wrapper.metadata_domains = copy.deepcopy(vrt.metadata_domains)
    for band, inner in zip(wrapper.bands, vrt.bands, strict=True):
        # Masked pixels fall through to the band's init value, the new nodata.
        band.sources[0].nodata = inner.nodata
        band.nodata = nodata
    return wrapper


def _dtype_name(dtype: Any) -> str:
    """Normalise a dtype spelling like rasterio, keeping the complex integers NumPy lacks."""
    if str(dtype).startswith("complex_int"):
        return str(dtype)
    try:
        return np.dtype(dtype).name
    except TypeError as e:
        msg = f"Unsupported dtype {dtype!r}."
        raise ValueError(msg) from e


def _cast_and_check(vrt: VRT, dtype: Any) -> None:
    """Set every band's dtype, if given, and refuse a nodata value it cannot hold."""
    from freezebase.vrt._model import _check_nodata_fits  # noqa: PLC0415

    # Normalised like rasterio does, except for the complex integers NumPy lacks.
    name = None if dtype is None else _dtype_name(dtype)
    for band in vrt.bands:
        if name is not None:
            band.dtype = name
        try:
            _check_nodata_fits(band.dtype, band.nodata)
        except ValueError as e:
            if name is None:
                raise
            msg = f"casting to {name} needs a nodata value that fits it: {e}"
            raise ValueError(msg) from e


def _require_uniform_bands(vrt: VRT) -> None:
    """Refuse bands of differing dtype or nodata, which a raster file cannot hold."""
    from freezebase.vrt._model import _nodata_equal  # noqa: PLC0415

    first = vrt.bands[0]
    if any(band.dtype != first.dtype for band in vrt.bands):
        msg = (
            f"the bands have different dtypes ({sorted({b.dtype for b in vrt.bands})}) "
            "but a raster file holds one: pass dtype in profile."
        )
        raise ValueError(msg)
    if not all(_nodata_equal(band.nodata, first.nodata) for band in vrt.bands):
        msg = (
            f"the bands have different nodata values ({[b.nodata for b in vrt.bands]}) "
            "but a raster file holds one: pass nodata in profile."
        )
        raise ValueError(msg)


def _apply_vrt_metadata(
    vrt: VRT,
    *,
    band_names: list[str] | None,
    color_interp: list[ColorInterp] | None,
    tags: Mapping[str, str] | None,
    band_tags: Sequence[Mapping[str, str]] | None,
    units: list[str] | None,
) -> None:
    """Set the metadata on the VRT model, one entry per band."""
    _check_band_lengths(
        len(vrt.bands),
        band_names=band_names,
        color_interp=color_interp,
        band_tags=band_tags,
        units=units,
    )
    for i, band in enumerate(vrt.bands):
        if band_names is not None:
            band.description = band_names[i]
        if color_interp is not None:
            band.color_interp = color_interp[i]
        if units is not None:
            band.unit = units[i]
        if band_tags is not None:
            band.metadata.update(band_tags[i])
    if tags is not None:
        vrt.metadata.update(tags)


def _is_vrt_input(data: object) -> bool:
    """Whether ``data`` is a VRT or a path rather than an array."""
    from freezebase.vrt import VRT  # noqa: PLC0415  # freezebase.vrt imports raster

    # Non-local UPaths have no __fspath__, so they are named; other path-likes have one.
    return isinstance(data, VRT | str | UPath) or hasattr(data, "__fspath__")


_GEOTIFF_DRIVERS = frozenset({"COG", "GTIFF"})


def _encode(
    src: str,
    dst_file: UPath,
    options: Mapping[str, Any],
    *,
    checksum: bool,
    finish: Callable[[Path], None] | None = None,
) -> str | None:
    """Encode ``src`` with ``options`` as the one file ``dst_file``; return its digest.

    ``finish`` updates the encoded file before it lands.
    """
    digest: str | None = None
    if dst_file.protocol == "s3":
        # Encoded to a temporary file and uploaded in one put, never through /vsis3/.
        with tempfile.TemporaryDirectory(prefix="freezebase-") as tmp:
            encoded = Path(tmp) / dst_file.name
            _encode_file(src, encoded, options, finish)
            if checksum:
                digest = _SHA256_MULTIHASH_PREFIX + file_sha256(encoded)
            _upload(encoded, dst_file)
        return digest
    if dst_file.protocol != "":
        msg = f"Unsupported protocol '{dst_file.protocol}'."
        raise ValueError(msg)
    target = Path(dst_file.path)
    if not target.parent.is_dir():
        msg = f"The directory of {dst_file} does not exist."
        raise FileNotFoundError(msg)
    # A hidden directory beside the destination, so the raster lands by an atomic rename.
    work_dir = target.with_name(f".{target.name}.{token_hex(8)}.tmp")
    work_dir.mkdir()
    try:
        encoded = work_dir / target.name
        _encode_file(src, encoded, options, finish)
        if checksum:
            digest = _SHA256_MULTIHASH_PREFIX + file_sha256(encoded)
        encoded.replace(target)
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)
    return digest


def _encode_file(
    src: str,
    encoded: Path,
    options: Mapping[str, Any],
    finish: Callable[[Path], None] | None,
) -> None:
    """Encode ``src`` as ``encoded``, alone in its directory, without a sidecar file."""
    driver = str(options.get("driver", "GTiff"))
    # Opened before GDAL_PAM_ENABLED is off, so a source's own .aux.xml is still read.
    with rasterio.open(src) as source:
        crs = source.crs
        # Without PAM, GDAL drops what the format cannot hold instead of writing a .aux.xml.
        with rasterio.Env(GDAL_PAM_ENABLED="NO"):
            rasterio.shutil.copy(source, str(encoded), **options)
            if finish is not None:
                finish(encoded)
    extra = sorted(path.name for path in encoded.parent.iterdir() if path != encoded)
    if extra:
        msg = f"The {driver} driver writes several files ({', '.join(extra)}); write one file."
        raise ValueError(msg)
    if driver.upper() in _GEOTIFF_DRIVERS and crs is not None:
        with rasterio.Env(GDAL_PAM_ENABLED="NO"), rasterio.open(encoded) as written:
            if written.crs is None:
                name = CRS.from_wkt(crs.to_wkt()).name
                msg = (
                    f"GeoTIFF cannot store the CRS {name!r}, such as a projected CRS with "
                    "ellipsoidal heights; use its 2D CRS or a compound CRS with a vertical CRS."
                )
                raise ValueError(msg)


def _prepare_vrt_for_file(
    vrt: VRT,
    profile: Mapping[str, Any],
    *,
    band_names: list[str] | None,
    color_interp: list[ColorInterp] | None,
    tags: Mapping[str, str] | None,
    band_tags: Sequence[Mapping[str, str]] | None,
    units: list[str] | None,
) -> VRT:
    """Return a copy of ``vrt`` with the metadata, ``profile`` dtype and nodata a file holds."""
    vrt = copy.deepcopy(vrt)
    _apply_vrt_metadata(
        vrt,
        band_names=band_names,
        color_interp=color_interp,
        tags=tags,
        band_tags=band_tags,
        units=units,
    )
    # Opens the VRT to nest it, so it can raise an OSError.
    vrt = _wrap_for_nodata(vrt, profile.get("nodata"))
    if profile.get("dtype") is not None or profile.get("nodata") is not None:
        _cast_and_check(vrt, profile.get("dtype"))
    _require_uniform_bands(vrt)
    return vrt


def _write_cog_from_vrt(
    data: VRT | AnyPath,
    dst_file: UPath,
    profile: dict[str, Any] | None,
    *,
    band_names: list[str] | None,
    color_interp: list[ColorInterp] | None,
    tags: Mapping[str, str] | None,
    band_tags: Sequence[Mapping[str, str]] | None,
    units: list[str] | None,
    checksum: bool,
) -> str | None:
    """Stream a VRT or raster file into a COG at ``dst_file``."""
    from freezebase.vrt import VRT, from_raster  # noqa: PLC0415  # freezebase.vrt imports raster

    profile = profile or {}
    source = data if isinstance(data, VRT) else from_raster(data)
    try:
        vrt = _prepare_vrt_for_file(
            source,
            profile,
            band_names=band_names,
            color_interp=color_interp,
            tags=tags,
            band_tags=band_tags,
            units=units,
        )
    except OSError as e:
        msg = f"Failed to write COG: {e}"
        raise RasterWriteError(msg) from e
    xml = vrt.to_xml()
    try:
        # Entered in the main thread: credentials set in a worker don't reach GDAL's readers.
        with vrt.env():
            digest = _encode(xml, dst_file, _cog_creation_options(profile), checksum=checksum)
    except Exception as e:
        msg = f"Failed to write COG: {e}"
        raise RasterWriteError(msg) from e

    logger.debug("Wrote COG to '%s'", dst_file.name)
    return digest


def _raster_creation_options(profile: Mapping[str, Any], driver: str) -> dict[str, Any]:
    """Return ``driver`` and the creation options of ``profile``, over the GTiff defaults."""
    if driver == "GTiff":
        return {
            "driver": driver,
            **_creation_options({**RASTERIO_PROFILE_DEFAULTS, **profile}, driver),
        }
    return {"driver": driver, **_creation_options(profile, driver)}


def _write_raster_from_vrt(
    vrt: VRT,
    dst_file: AnyPath,
    profile: dict[str, Any] | None,
    *,
    driver: str,
    band_names: list[str] | None,
    color_interp: list[ColorInterp] | None,
    tags: Mapping[str, str] | None,
    band_tags: Sequence[Mapping[str, str]] | None,
    units: list[str] | None,
) -> None:
    """Stream a VRT into a raster file of any format GDAL can copy to; see ``VRT.to_raster``."""
    if driver.upper() == "COG":
        msg = "to_raster does not write COGs; use to_cog, which also refuses reprojection."
        raise ValueError(msg)
    profile = profile or {}
    requested = profile.get("driver", driver)
    if str(requested).upper() != driver.upper():
        msg = f"profile sets driver {requested!r} but driver is {driver!r}; pass one of them."
        raise ValueError(msg)
    # GDAL matches driver names in any case; the GTiff defaults key on this spelling.
    driver = "GTiff" if driver.upper() == "GTIFF" else driver
    dst_file = UPath(dst_file)
    try:
        prepared = _prepare_vrt_for_file(
            vrt,
            profile,
            band_names=band_names,
            color_interp=color_interp,
            tags=tags,
            band_tags=band_tags,
            units=units,
        )
    except OSError as e:
        msg = f"Failed to write raster: {e}"
        raise RasterWriteError(msg) from e
    xml = prepared.to_xml()
    try:
        # Entered in the main thread: credentials set in a worker don't reach GDAL's readers.
        with prepared.env():
            _encode(xml, dst_file, _raster_creation_options(profile, driver), checksum=False)
    except Exception as e:
        msg = f"Failed to write raster: {e}"
        raise RasterWriteError(msg) from e

    logger.debug("Wrote a %s raster to '%s'", driver, dst_file.name)


@overload
def write_cog(
    data: np.ndarray | VRT | AnyPath,
    dst_file: AnyPath,
    profile: dict[str, Any] | None = ...,
    *,
    band_names: list[str] | None = ...,
    color_interp: list[ColorInterp] | None = ...,
    tags: Mapping[str, str] | None = ...,
    band_tags: Sequence[Mapping[str, str]] | None = ...,
    units: list[str] | None = ...,
    checksum: Literal[False] = ...,
) -> None: ...
@overload
def write_cog(
    data: np.ndarray | VRT | AnyPath,
    dst_file: AnyPath,
    profile: dict[str, Any] | None = ...,
    *,
    band_names: list[str] | None = ...,
    color_interp: list[ColorInterp] | None = ...,
    tags: Mapping[str, str] | None = ...,
    band_tags: Sequence[Mapping[str, str]] | None = ...,
    units: list[str] | None = ...,
    checksum: Literal[True],
) -> str: ...
@overload
def write_cog(
    data: np.ndarray | VRT | AnyPath,
    dst_file: AnyPath,
    profile: dict[str, Any] | None = ...,
    *,
    band_names: list[str] | None = ...,
    color_interp: list[ColorInterp] | None = ...,
    tags: Mapping[str, str] | None = ...,
    band_tags: Sequence[Mapping[str, str]] | None = ...,
    units: list[str] | None = ...,
    checksum: bool,
) -> str | None: ...
def write_cog(
    data: np.ndarray | VRT | AnyPath,
    dst_file: AnyPath,
    profile: dict[str, Any] | None = None,
    *,
    band_names: list[str] | None = None,
    color_interp: list[ColorInterp] | None = None,
    tags: Mapping[str, str] | None = None,
    band_tags: Sequence[Mapping[str, str]] | None = None,
    units: list[str] | None = None,
    checksum: bool = False,
) -> str | None:
    """Write an array, a ``VRT`` or a raster file as a Cloud Optimized GeoTIFF.

    A ``VRT`` or raster path is streamed through GDAL without loading it into memory. A
    path is read with ``freezebase.vrt.from_raster``, which refuses colour tables and
    south-up rasters.

    Parameters
    ----------
    data : numpy.ndarray | VRT | str | Path | UPath
        Single- or multi-band array (or array-like), a VRT, or a raster file.
    dst_file : str | Path | UPath
        Destination COG (local or S3).
    profile : dict[str, Any] or None, optional
        Raster metadata and native GDAL ``COG`` creation options, the latter in any case;
        required for an array. For a VRT or path only ``dtype``, ``nodata`` and the creation
        options apply: ``dtype`` casts every band, and a ``nodata`` value that differs from a
        band's moves the pixels holding the old one to it. ``nodata=None`` keeps the VRT's
        nodata, as leaving it out. A cast rounds and clamps out-of-range values, so a valid
        value can become the nodata value. Bands that differ in dtype or nodata need
        ``dtype`` or ``nodata`` here.
    band_names : list[str] or None, optional
        Band descriptions, one per band.
    color_interp : list[ColorInterp] or None, optional
        Per-band color interpretation.
    tags : Mapping[str, str] or None, optional
        Dataset-level tags.
    band_tags : Sequence[Mapping[str, str]] or None, optional
        Per-band tags, one mapping per band.
    units : list[str] or None, optional
        Band unit strings, one per band.
    checksum : bool, default False
        Hash the encoded COG file, the exact bytes that land at ``dst_file``, and return
        the digest.

    Returns
    -------
    str or None
        The SHA-256 digest as a multihash (``"1220"`` + hex) when ``checksum``
        is ``True``, otherwise ``None``.

    Raises
    ------
    ValueError
        If ``profile`` is missing for an array, a per-band sequence has the wrong length, the dtype
        is unknown, a nodata value does not fit the dtype, a raster path is under a GDAL virtual
        file system such as ``/vsitar/`` or has a colour table or is south-up, or the bands differ
        in dtype or nodata without ``profile`` setting it, or ``profile`` holds a ``COG`` option
        that reprojects, such as ``target_srs`` or ``tiling_scheme``.
    RasterWriteError
        If the write fails, also when GeoTIFF cannot store the CRS, such as a projected
        CRS with ellipsoidal heights.
    """
    profile = _lowercase_cog_options(profile)
    _reject_reprojection_options(profile)
    dst_file = UPath(dst_file)
    if _is_vrt_input(data):
        return _write_cog_from_vrt(
            data,  # pyrefly: ignore[bad-argument-type]  # narrowed by _is_vrt_input
            dst_file,
            profile,
            band_names=band_names,
            color_interp=color_interp,
            tags=tags,
            band_tags=band_tags,
            units=units,
            checksum=checksum,
        )
    # Keeps a masked array's mask, which rasterio fills with nodata.
    array = np.asanyarray(data)
    _check_band_lengths(
        1 if array.ndim == 2 else array.shape[0],  # noqa: PLR2004
        band_names=band_names,
        color_interp=color_interp,
        band_tags=band_tags,
        units=units,
    )
    profile = _require_profile(profile)
    mem_profile = build_rasterio_profile(profile)
    mem_profile.pop("driver", None)
    # Keep the staging image lossless to avoid double quantisation.
    for key in _COG_CREATION_OPTIONS:
        mem_profile.pop(key, None)
    mem_profile["compress"] = "deflate"
    mem_profile["bigtiff"] = "IF_SAFER"

    try:
        with MemoryFile() as memfile:
            with memfile.open(driver="GTiff", **mem_profile) as opened:
                # An empty MemoryFile opens for writing, which the stub's union cannot express.
                mem_ds = cast("DatasetWriter", opened)
                if array.ndim == 2:  # noqa: PLR2004
                    mem_ds.write(array, 1)
                else:
                    mem_ds.write(array)
                # Post-write metadata updates break COG layout.
                _apply_band_metadata(
                    mem_ds,
                    band_names=band_names,
                    color_interp=color_interp,
                    tags=tags,
                    band_tags=band_tags,
                    units=units,
                )
            digest = _encode(
                memfile.name, dst_file, _cog_creation_options(profile), checksum=checksum
            )
    except Exception as e:
        msg = f"Failed to write COG: {e}"
        raise RasterWriteError(msg) from e

    logger.debug("Wrote COG to '%s'", dst_file.name)
    return digest
