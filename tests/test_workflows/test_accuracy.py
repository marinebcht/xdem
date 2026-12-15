# Copyright (c) 2025 Centre National d'Etudes Spatiales (CNES).
#
# This file is part of the xDEM project:
# https://github.com/glaciohack/xdem
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
#
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
Test DiffAnalysis class
"""

# mypy: disable-error-code=no-untyped-def
from pathlib import Path
from typing import Any, Dict

import geoutils as gu
import numpy as np
import pandas as pd
import pytest
from rasterio import Affine

import xdem
from xdem.workflows import Accuracy, toolbox
from xdem.workflows.schemas import MIN_STATS
from xdem.workflows.workflows import _ALIAS, Workflows

pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")
pytest.importorskip("cerberus")


def test_init_accuracy_workflow(get_accuracy_inputs_test: Dict[str, Any]) -> None:
    """Test initialization of accuracy class."""
    user_config = get_accuracy_inputs_test
    workflows = Accuracy(user_config)

    assert isinstance(workflows, Workflows)
    assert isinstance(workflows, Accuracy)


@pytest.mark.parametrize("pipeline", [False, True])
@pytest.mark.parametrize("execution", [None, {"backend": "dask", "chunks": {"raster": [200, 200]}}])
def test__compute_coregistration(
    get_accuracy_inputs_test: Dict[str, Any], tmp_path: Path, pipeline: bool, execution: dict[str, Any] | None
) -> None:
    """Compare configured coregistration steps with the equivalent manual coregistration."""
    config = get_accuracy_inputs_test
    config["outputs"] = {"path": str(tmp_path), "generate_pdf": False}
    config["execution"] = execution
    config["coregistration"] = {"step_one": {"method": "LZD", "extra_information": {"subsample": 10000}}}
    method: xdem.coreg.Coreg = xdem.coreg.LZD(subsample=10000)
    if pipeline:
        config["coregistration"]["step_two"] = {"method": "VerticalShift"}
        method = method + xdem.coreg.VerticalShift()

    workflow = Accuracy(config)
    workflow._load_data()
    ref = xdem.DEM(config["inputs"]["reference_elev"]["path_to_elev"])
    tba = xdem.DEM(config["inputs"]["to_be_aligned_elev"]["path_to_elev"])
    ref.set_mask(gu.Vector(config["inputs"]["reference_elev"]["path_to_mask"]).create_mask(ref))
    expected = tba.coregister_3d(ref, method, random_state=42)
    workflow._compute_coregistration()
    actual = xdem.DEM(tmp_path / "rasters" / "aligned_elev.tif")
    assert actual.raster_equal(expected, strict_masked=False)


@pytest.mark.parametrize(
    "stats_name, res",
    [
        [MIN_STATS, [_ALIAS.get(k) for k in MIN_STATS]],
        [list(_ALIAS.keys()), [_ALIAS.get(k) for k in _ALIAS.keys()]],
        [["std"], ["Standard deviation"]],
        [["standarddeviation"], ["Standard deviation"]],
        [["std", "standarddeviation"], ["Standard deviation"]],
    ],
)
@pytest.mark.parametrize("dask", [False, True])
def test__get_stats_name(
    get_accuracy_inputs_test: Dict[str, Any],
    tmp_path: Path,
    stats_name: list[str],
    res: list[str],
    dask: bool,
) -> None:
    user_config = get_accuracy_inputs_test
    user_config["outputs"] = {"path": str(tmp_path), "level": 1, "generate_pdf": False}
    user_config["coregistration"] = {"process": False}
    user_config["statistics"] = stats_name
    user_config["execution"] = {"backend": "dask", "chunks": {"raster": [40, 40]}} if dask else None
    workflows = Accuracy(user_config)
    workflows.run()

    expected = {_ALIAS.get(metric, metric): workflows.stats[metric] for metric in stats_name}
    actual = pd.read_csv(tmp_path / "tables" / "diff_elev_without_coreg_stats.csv")
    assert list(actual.columns) == list(dict.fromkeys(res))
    np.testing.assert_allclose(actual.iloc[0].to_numpy(), list(expected.values()), equal_nan=True)


@pytest.mark.parametrize("process", [False, True])
@pytest.mark.parametrize("dask", [False, True])
def test_stats(
    get_accuracy_inputs_test: Dict[str, Any],
    tmp_path: Path,
    process: bool,
    dask: bool,
) -> None:
    """Validate statistics CSVs against exported rasters, with and without coregistration."""
    config = get_accuracy_inputs_test
    config["outputs"] = {"path": str(tmp_path), "level": 2, "generate_pdf": False}
    config["coregistration"] = {"process": process}
    config["execution"] = {"backend": "dask", "chunks": {"raster": [40, 40]}} if dask else None
    config["statistics"] = ["mean", "std", "median", "nmad"]
    metrics = config["statistics"]
    workflow = Accuracy(config)
    workflow.run()

    def check_stats(csv_path: Path, raster_path: Path) -> None:
        """Reopen the TIFF with the same backend and chunks used to compute the CSV."""
        dem = xdem.open_dem(raster_path, chunks={"x": 40, "y": 40}).dem if dask else xdem.DEM(raster_path)
        stats = dem.stats(metrics)
        expected = pd.DataFrame([{_ALIAS[metric]: stats[metric] for metric in metrics}])
        actual = pd.read_csv(csv_path)
        pd.testing.assert_frame_equal(actual, expected, check_dtype=False, check_exact=False, rtol=1e-7, atol=0)

    to_verify = [
        ("reference_elev", "reference_elev_reprojected.tif"),
        ("to_be_aligned_elev", "to_be_aligned_elev_reprojected.tif"),
    ]

    if process:
        to_verify.extend(
            [
                ("aligned_elev", "aligned_elev.tif"),
                ("diff_elev_before_coreg", "diff_elev_before_coreg_map.tif"),
                ("diff_elev_after_coreg", "diff_elev_after_coreg_map.tif"),
            ]
        )
    else:
        to_verify.append(("diff_elev_without_coreg", "diff_elev_without_coreg_map.tif"))

    for name, raster_filename in to_verify:
        check_stats(tmp_path / "tables" / f"{name}_stats.csv", tmp_path / "rasters" / raster_filename)


@pytest.mark.parametrize("dask", [False, True])
@pytest.mark.parametrize("requested", [None, ["median", "min"], ["mean", "median", "nmad"]])
def test_stats_reuses_computed_metrics(
    get_accuracy_inputs_test: Dict[str, Any],
    tmp_path: Path,
    dask: bool,
    requested: list[str] | None,
) -> None:
    """Export only requested difference metrics while retaining metrics needed by plots."""
    config = get_accuracy_inputs_test
    config["outputs"] = {"path": str(tmp_path), "level": 1, "generate_pdf": False}
    config["coregistration"] = {"process": False}
    config["execution"] = {"backend": "dask", "chunks": {"raster": [40, 40]}} if dask else None
    config["statistics"] = requested
    workflow = Accuracy(config)
    metrics = list(dict.fromkeys(["min", "max", "nmad", "median"] + (requested or [])))
    workflow.run()
    assert set(workflow.stats) == set(metrics)
    csv_path = tmp_path / "tables" / "diff_elev_without_coreg_stats.csv"
    if requested is None:
        assert not csv_path.exists()
    else:
        expected = {_ALIAS.get(metric, metric): workflow.stats[metric] for metric in requested}
        actual = pd.read_csv(csv_path)
        assert list(actual.columns) == list(expected)
        np.testing.assert_allclose(actual.iloc[0].to_numpy(), list(expected.values()), equal_nan=True)


@pytest.mark.parametrize("level", [1, 2])
@pytest.mark.parametrize("generate_pdf", [True, False])
@pytest.mark.parametrize("execution", [None, {"backend": "dask", "chunks": {"raster": [40, 40]}}])
def test_run(
    get_accuracy_inputs_test: Dict[str, Any],
    tmp_path: Path,
    level: int,
    generate_pdf: bool,
    execution: dict[str, Any] | None,
) -> None:
    """Test run function with (process = True)."""
    user_config = get_accuracy_inputs_test
    user_config["outputs"] = {"path": str(tmp_path), "level": level, "generate_pdf": generate_pdf}
    user_config["execution"] = execution
    workflows = Accuracy(user_config)
    workflows.run()

    assert Path(tmp_path / "tables").joinpath("aligned_elev_stats.csv").exists()

    if level == 1:
        assert Path(tmp_path / "plots").joinpath("diff_elev_diff_coreg_map.png").exists()
    else:
        assert Path(tmp_path / "plots").joinpath("diff_elev_before_coreg_map.png").exists()
        assert Path(tmp_path / "plots").joinpath("diff_elev_after_coreg_map.png").exists()

    assert Path(tmp_path / "plots").joinpath("elev_diff_histo.png").exists()
    assert Path(tmp_path / "plots").joinpath("masked_elev_map.png").exists()
    assert Path(tmp_path / "plots").joinpath("inputs.png").exists()

    assert Path(tmp_path / "rasters").joinpath("aligned_elev.tif").exists()

    assert Path(tmp_path).joinpath("report.html").exists()
    assert Path(tmp_path).joinpath("report.pdf").exists() == generate_pdf
    assert Path(tmp_path).joinpath("used_config.yaml").exists()

    csv_files_level_1 = [
        "diff_elev_after_coreg_stats.csv",
        "diff_elev_before_coreg_stats.csv",
    ]

    csv_files_level_2 = [
        "reference_elev_stats.csv",
        "to_be_aligned_elev_stats.csv",
    ]

    raster_files = [
        "diff_elev_after_coreg_map.tif",
        "diff_elev_before_coreg_map.tif",
        "to_be_aligned_elev_reprojected.tif",
        "reference_elev_reprojected.tif",
    ]

    if level == 1:
        for file in csv_files_level_1:
            assert (Path(tmp_path) / "tables" / file).exists()
        for file in csv_files_level_2:
            assert not (Path(tmp_path) / "tables" / file).exists()
        for file in raster_files:
            assert not (Path(tmp_path) / "rasters" / file).exists()

    if level == 2:
        for file in csv_files_level_1:
            assert (Path(tmp_path) / "tables" / file).exists()
        for file in csv_files_level_2:
            assert (Path(tmp_path) / "tables" / file).exists()
        for file in raster_files:
            assert (Path(tmp_path) / "rasters" / file).exists()


@pytest.mark.parametrize("level", [1, 2])
@pytest.mark.parametrize("generate_pdf", [True, False])
@pytest.mark.parametrize("execution", [None, {"backend": "dask", "chunks": {"raster": [40, 40]}}])
def test_run_without_coreg(
    get_accuracy_inputs_test: Dict[str, Any],
    tmp_path: Path,
    level: int,
    generate_pdf: bool,
    execution: dict[str, Any] | None,
) -> None:
    """Test run function with (process = False)."""
    user_config = get_accuracy_inputs_test
    user_config["outputs"] = {"path": str(tmp_path), "level": level, "generate_pdf": generate_pdf}
    user_config["coregistration"] = {"process": False}
    user_config["execution"] = execution
    workflows = Accuracy(user_config)
    workflows.run()

    assert Path(tmp_path / "tables").joinpath("diff_elev_without_coreg_stats.csv").exists()

    assert Path(tmp_path / "plots").joinpath("diff_elev_without_coreg_map.png").exists()
    assert not Path(tmp_path / "plots").joinpath("diff_elev_diff_coreg_map.png").exists()
    assert not Path(tmp_path / "plots").joinpath("elev_diff_histo.png").exists()
    assert Path(tmp_path / "plots").joinpath("masked_elev_map.png").exists()
    assert Path(tmp_path / "plots").joinpath("inputs.png").exists()

    assert not Path(tmp_path / "rasters").joinpath("aligned_elev.tif").exists()

    assert Path(tmp_path).joinpath("report.html").exists()
    assert Path(tmp_path).joinpath("report.pdf").exists() == generate_pdf
    assert Path(tmp_path).joinpath("used_config.yaml").exists()

    csv_files = [
        "diff_elev_without_coreg_stats.csv",
        "reference_elev_stats.csv",
        "to_be_aligned_elev_stats.csv",
    ]

    raster_files = ["diff_elev_without_coreg_map.tif"]

    if level == 1:
        for file in csv_files:
            assert (Path(tmp_path) / "tables" / file).exists()
        for file in raster_files:
            assert not (Path(tmp_path) / "rasters" / file).exists()

    if level == 2:
        for file in csv_files:
            assert (Path(tmp_path) / "tables" / file).exists()
        for file in raster_files:
            assert (Path(tmp_path) / "rasters" / file).exists()


@pytest.mark.parametrize(
    "config",
    [
        (True, "reference_elev", "reference_elev", None),
        (False, "reference_elev", "reference_elev", None),
        (True, "to_be_aligned_elev", "to_be_aligned_elev", None),
        (False, "to_be_aligned_elev", "to_be_aligned_elev", None),
        (True, None, None, "must be set to"),
        (True, None, "reference_elev", "must be set to"),
        (False, None, None, None),
        (False, None, "reference_elev", "same shape, transform and CRS"),
    ],
)
@pytest.mark.parametrize("execution", [None, {"backend": "dask", "chunks": {"raster": [40, 40]}}])
def test_run_prepare_datas(
    get_accuracy_inputs_test: Dict[str, Any], tmp_path: Path, config: Any, execution: Any
) -> None:
    """Test preparation data with all sampling_grid values in a coreg/no coreg process."""
    process, sampling_grid, dem_to_crop, error = config
    user_config = get_accuracy_inputs_test
    user_config["outputs"] = {"path": str(tmp_path), "level": 2, "generate_pdf": False}
    user_config["coregistration"] = {"process": process}
    user_config["inputs"]["sampling_grid"] = sampling_grid
    user_config["execution"] = execution

    if dem_to_crop is not None:
        dem = xdem.DEM(user_config["inputs"][dem_to_crop]["path_to_elev"])
        nrows, ncols = dem.shape

        dem_crop = dem.icrop((0, 0, ncols - 3, nrows - 3))
        dem_crop.to_file(Path(tmp_path / (dem_to_crop + "_crop.tif")))
        user_config["inputs"][dem_to_crop]["path_to_elev"] = Path(tmp_path / (dem_to_crop + "_crop.tif")).as_posix()

    if error is not None:
        with pytest.raises(ValueError, match=error):
            workflows = Accuracy(user_config)
            workflows.run()
    else:
        workflows = Accuracy(user_config)
        workflows.run()

        if sampling_grid is not None:
            raster_files = [
                "to_be_aligned_elev_reprojected.tif",
                "reference_elev_reprojected.tif",
            ]

            for file in raster_files:
                dem_test = xdem.DEM(Path(tmp_path) / "rasters" / file)
                assert dem_crop.shape == dem_test.shape

            csv_files = [
                "reference_elev_stats.csv",
                "to_be_aligned_elev_stats.csv",
            ]
            for file in csv_files:
                stats = pd.read_csv(Path(tmp_path / "tables" / file).as_posix())
                assert stats["Total count"].values[0] == dem_crop.shape[0] * dem_crop.shape[1]
        else:
            ref = xdem.DEM(user_config["inputs"]["reference_elev"]["path_to_elev"])
            tba = xdem.DEM(user_config["inputs"]["to_be_aligned_elev"]["path_to_elev"])
            ref.set_mask(gu.Vector(user_config["inputs"]["reference_elev"]["path_to_mask"]).create_mask(ref))
            actual = xdem.DEM(tmp_path / "rasters" / "diff_elev_without_coreg_map.tif")
            expected = tba - ref
            actual.set_nodata(expected.nodata)
            assert actual.raster_equal(expected, strict_masked=False)


@pytest.mark.parametrize(
    "config",
    [
        ("reference_elev", "reference_elev"),
        ("reference_elev", "to_be_aligned_elev"),
        ("to_be_aligned_elev", "reference_elev"),
        ("to_be_aligned_elev", "to_be_aligned_elev"),
    ],
)
@pytest.mark.parametrize("execution", [None, {"backend": "dask", "chunks": {"raster": [40, 40]}}])
def test_prepare_datas_with_overlap(
    get_accuracy_inputs_test: Dict[str, Any], tmp_path: Path, config: Dict[str, Any], execution: Dict[str, Any]
) -> None:
    """Test preparation data with all sampling_grid values when ref and tba do overlap."""
    sampling_grid, dem_to_crop = config
    user_config = get_accuracy_inputs_test
    user_config["execution"] = execution

    # Save path before crop(s)
    original_ref_path = user_config["inputs"]["reference_elev"]["path_to_elev"]
    original_tba_path = user_config["inputs"]["to_be_aligned_elev"]["path_to_elev"]
    user_config["inputs"]["reference_elev"]["path_to_mask"] = None
    user_config["inputs"]["to_be_aligned_elev"]["path_to_mask"] = None

    # Update user_config
    user_config["outputs"] = {"path": str(tmp_path), "level": 2}
    user_config["coregistration"] = {"process": False}
    user_config["inputs"]["sampling_grid"] = sampling_grid
    # Init crops possible values
    crop = dict()
    nrows, ncols = xdem.DEM(user_config["inputs"]["reference_elev"]["path_to_elev"]).shape
    crop["reference_elev"] = (0, 0, int(ncols / 2) - 1, int(nrows / 2) - 1)
    crop["to_be_aligned_elev"] = (int(ncols / 2) + 1, int(nrows / 2) + 1, ncols, nrows)

    # Crop dems(s) and update config
    dem = xdem.DEM(user_config["inputs"][dem_to_crop]["path_to_elev"])
    dem_crop = dem.icrop(crop[dem_to_crop])
    dem_crop.to_file(Path(tmp_path / (dem_to_crop + "_crop.tif")))
    user_config["inputs"][dem_to_crop]["path_to_elev"] = Path(tmp_path / (dem_to_crop + "_crop.tif")).as_posix()

    workflows = Accuracy(user_config)
    workflows.run()

    raster_files = [
        "to_be_aligned_elev_reprojected.tif",
        "reference_elev_reprojected.tif",
    ]

    # Verify shape and CRS of both outputs
    final_shape = xdem.DEM(user_config["inputs"][sampling_grid]["path_to_elev"]).shape
    final_crs = xdem.DEM(user_config["inputs"][sampling_grid]["path_to_elev"]).get_metric_crs()
    for raster_file in raster_files:
        dem_raster_file = xdem.DEM(Path(tmp_path) / "rasters" / raster_file)
        assert dem_raster_file.shape == final_shape
        assert dem_raster_file.crs == final_crs

    # Verify array of both outputs by means to the array wanted
    reference_elev_reprojected_mean = xdem.DEM(Path(tmp_path) / "rasters" / "reference_elev_reprojected.tif").get_stats(
        "mean"
    )
    to_be_aligned_elev_reprojected_mean = xdem.DEM(
        Path(tmp_path) / "rasters" / "to_be_aligned_elev_reprojected.tif"
    ).get_stats("mean")

    if sampling_grid == "reference_elev":
        dem_ref_ref = xdem.DEM(original_ref_path)
        # If reference_elev is cropped (input)
        if "reference_elev" == dem_to_crop:
            dem_ref_ref = dem_ref_ref.icrop(crop["reference_elev"])
        assert dem_ref_ref.get_stats("mean") == reference_elev_reprojected_mean

        assert xdem.DEM(original_tba_path).icrop(crop[dem_to_crop]).get_stats("mean") == pytest.approx(
            to_be_aligned_elev_reprojected_mean
        )

    else:
        dem_tba_ref = xdem.DEM(original_tba_path)
        # If to_be_aligned_elev is cropped (input)
        if "to_be_aligned_elev" == dem_to_crop:
            dem_tba_ref = dem_tba_ref.icrop(crop["to_be_aligned_elev"])
        assert dem_tba_ref.get_stats("mean") == to_be_aligned_elev_reprojected_mean

        assert xdem.DEM(original_ref_path).icrop(crop[dem_to_crop]).get_stats("mean") == pytest.approx(
            reference_elev_reprojected_mean
        )


@pytest.mark.parametrize("process", [True, False])
@pytest.mark.parametrize("sampling_grid", ["reference_elev", "to_be_aligned_elev"])
@pytest.mark.parametrize("execution", [None, {"backend": "dask", "chunks": {"raster": [40, 40]}}])
def test_no_overlap(
    get_accuracy_inputs_test: Dict[str, Any],
    tmp_path: Path,
    process: bool,
    sampling_grid: str,
    execution: dict[str, Any] | None,
) -> None:
    """Test coreg/no coreg processes when ref and tba do not overlap."""
    user_config = get_accuracy_inputs_test
    user_config["outputs"] = {"path": str(tmp_path), "generate_pdf": False}
    user_config["execution"] = execution
    user_config["inputs"]["sampling_grid"] = sampling_grid
    if not process:
        user_config["coregistration"] = {"process": False}

    ref_dem = xdem.DEM(user_config["inputs"]["reference_elev"]["path_to_elev"])
    nrows, ncols = ref_dem.shape
    ref_dem = ref_dem.icrop((ncols - int(ncols / 2), nrows - int(nrows / 2), ncols, nrows))
    ref_dem.to_file(tmp_path / "ref_cropped.tif")
    user_config["inputs"]["reference_elev"]["path_to_elev"] = str(tmp_path / "ref_cropped.tif")

    tba_dem = xdem.DEM(user_config["inputs"]["to_be_aligned_elev"]["path_to_elev"])
    nrows, ncols = tba_dem.shape
    tba_dem = tba_dem.icrop((0, 0, ncols - int(ncols / 2), nrows - int(nrows / 2)))
    tba_dem.to_file(tmp_path / "tba_cropped.tif")
    user_config["inputs"]["to_be_aligned_elev"]["path_to_elev"] = str(tmp_path / "tba_cropped.tif")

    workflows = Accuracy(user_config)
    if process:
        msg_error = "methods rely on elevation differencing"
    else:
        msg_error = "No differences can be calculated"
    with pytest.raises(ValueError, match=msg_error):
        workflows.run()


@pytest.mark.parametrize(
    "masked",
    [
        (True, True),
        (False, True),
        (True, False),
        (False, False),
    ],
)
@pytest.mark.parametrize("execution", [None, {"backend": "dask", "chunks": {"raster": [40, 40]}}])
def test_mask(
    tmp_path: Path,
    get_accuracy_inputs_test: Dict[str, Any],
    masked: tuple[bool, bool],
    execution: dict[str, Any] | None,
) -> None:
    """Check mask initialization and coreg."""
    user_config = get_accuracy_inputs_test
    masked_ref, masked_tba = masked
    user_config["outputs"] = {"path": str(tmp_path), "level": 2, "generate_pdf": False}
    user_config["execution"] = execution

    ref_dem_path = xdem.examples.get_path_test("longyearbyen_ref_dem")
    tba_dem_path = xdem.examples.get_path_test("longyearbyen_tba_dem")
    mask_ref_dem_path = xdem.examples.get_path_test("longyearbyen_glacier_outlines")
    mask_tba_dem_path = xdem.examples.get_path_test("longyearbyen_glacier_outlines_2010")

    # Create 1/2 mask (up) for ref and 1/2 mask (bottom) for tba
    ref_dem = xdem.DEM(ref_dem_path)
    ref_dem.load()
    tba_dem = xdem.DEM(tba_dem_path)
    tba_dem.load()
    ref_mask = gu.Vector(mask_ref_dem_path)
    tba_mask = gu.Vector(mask_tba_dem_path)

    user_config["inputs"]["reference_elev"]["path_to_elev"] = ref_dem_path
    if masked_ref:
        inlier_mask = ~ref_mask.create_mask(ref_dem)
        inlier_mask_reproject = inlier_mask.reproject(ref_dem).crop(ref_dem)
        ref_dem.set_mask(~inlier_mask_reproject)
        user_config["inputs"]["reference_elev"]["path_to_mask"] = mask_ref_dem_path
    else:
        user_config["inputs"]["reference_elev"]["path_to_mask"] = None

    user_config["inputs"]["to_be_aligned_elev"]["path_to_elev"] = tba_dem_path
    if masked_tba:
        inlier_mask = ~tba_mask.create_mask(tba_dem)
        inlier_mask_reproject = inlier_mask.reproject(tba_dem).crop(tba_dem)
        tba_dem.set_mask(~inlier_mask_reproject)
        user_config["inputs"]["to_be_aligned_elev"]["path_to_mask"] = mask_tba_dem_path
    else:
        user_config["inputs"]["to_be_aligned_elev"]["path_to_mask"] = None

    # Apply to config dict
    workflows = Accuracy(user_config)
    workflows._load_data()
    for res_dem, expected_dem in [(workflows.reference_elev, ref_dem), (workflows.to_be_aligned_elev, tba_dem)]:
        np.testing.assert_array_equal(
            np.isfinite(np.ma.filled(res_dem.data, np.nan)),
            np.isfinite(np.ma.filled(expected_dem.data, np.nan)),
        )
    workflows.run()

    # Verify 1/2 mask application for ref data
    stats_ref = pd.read_csv(Path(tmp_path / "tables" / "reference_elev_stats.csv").as_posix())
    assert stats_ref["Valid count"].values[0] == ref_dem.get_stats("Valid count")

    # Count 1/2 mask application for tba data
    stats_tba = pd.read_csv(Path(tmp_path / "tables" / "to_be_aligned_elev_stats.csv").as_posix())
    assert stats_tba["Valid count"].values[0] == tba_dem.get_stats("Valid count")

    stats_tba_aligned = pd.read_csv(Path(tmp_path / "tables" / "aligned_elev_stats.csv").as_posix())
    aligned_tba = tba_dem.coregister_3d(ref_dem, xdem.coreg.LZD(subsample=10000), random_state=42)
    assert stats_tba_aligned["Valid count"].values[0] == aligned_tba.get_stats("Valid count")

    # Count full mask on diff elev data
    stats_before = pd.read_csv(Path(tmp_path / "tables" / "diff_elev_before_coreg_stats.csv").as_posix())
    stats_after = pd.read_csv(Path(tmp_path / "tables" / "diff_elev_after_coreg_stats.csv").as_posix())

    diff_before = tba_dem - ref_dem
    assert stats_before["Valid count"].values[0] == diff_before.get_stats("Valid count")
    diff_after = aligned_tba.reproject(ref_dem) - ref_dem
    assert stats_after["Valid count"].values[0] == diff_after.get_stats("Valid count")


@pytest.mark.parametrize("execution", [None, {"backend": "dask", "chunks": {"raster": [40, 40]}}])
def test_input_plots(
    get_accuracy_inputs_test: Dict[str, Any], tmp_path: Path, execution: dict[str, Any] | None
) -> None:
    """Check that both input plots show the reference and to-be-aligned DEMs."""
    config = get_accuracy_inputs_test
    config["outputs"] = {"path": str(tmp_path), "generate_pdf": False}
    config["execution"] = execution
    workflow = Accuracy(config)
    vmin, vmax = workflow._load_data()

    ref, _, _ = workflow.load_dem(workflow.config["inputs"]["reference_elev"], dask=workflow.dask)
    tba, _, _ = workflow.load_dem(workflow.config["inputs"]["to_be_aligned_elev"], dask=workflow.dask)
    toolbox.generate_plot(
        dem=ref if execution is None else ref.dem,
        title="Reference elevation",
        file_path=tmp_path / "expected_inputs.png",
        dem_right=tba if execution is None else tba.dem,
        title_dem_right="To-be-aligned elevation",
        vmin=vmin,
        vmax=vmax,
    )
    toolbox.generate_plot(
        dem=workflow.reference_elev if execution is None else workflow.reference_elev.dem,
        title="Masked terrain for reference elevation",
        file_path=tmp_path / "expected_masked.png",
        dem_right=workflow.to_be_aligned_elev if execution is None else workflow.to_be_aligned_elev.dem,
        title_dem_right="Masked terrain for to-be-aligned elevation",
        vmin=vmin,
        vmax=vmax,
    )
    assert (tmp_path / "plots" / "inputs.png").read_bytes() == (tmp_path / "expected_inputs.png").read_bytes()
    assert (tmp_path / "plots" / "masked_elev_map.png").read_bytes() == (tmp_path / "expected_masked.png").read_bytes()


@pytest.mark.skip("Todo when VCRS will be a part of CRS")
@pytest.mark.parametrize("vcrs_first_step", [[None, "Ellipsoid"], ["Ellipsoid", None]])
# @pytest.mark.parametrize("vcrs_second_step", [[None, "EGM96"],["EGM96", None]])
@pytest.mark.parametrize("sampling_grid_first_step", ["reference_elev", "to_be_aligned_elev"])
# @pytest.mark.parametrize("sampling_grid_second_step", ["reference_elev", "to_be_aligned_elev"])
@pytest.mark.parametrize("execution", [None, {"backend": "dask", "chunks": {"raster": [40, 40]}}])
def test_vcrs_change(
    tmp_path: Path,
    get_accuracy_inputs_test: Dict[str, Any],
    vcrs_first_step: list[str | None],
    sampling_grid_first_step: str,
    execution: dict[str, Any] | None,
) -> None:
    """Check that output rasters use the vertical CRS of the chosen sampling grid."""
    user_config = get_accuracy_inputs_test
    user_config["inputs"]["reference_elev"]["force_vcrs"] = vcrs_first_step[0]
    user_config["inputs"]["to_be_aligned_elev"]["force_vcrs"] = vcrs_first_step[1]
    user_config["execution"] = execution

    ref = xdem.DEM(user_config["inputs"]["reference_elev"]["path_to_elev"])
    ref.set_vcrs("Ellipsoid")
    ref.to_vcrs("EGM96", inplace=True)

    user_config["inputs"]["reference_elev"]["path_to_mask"] = None
    user_config["inputs"]["sampling_grid"] = sampling_grid_first_step
    user_config["outputs"] = {"path": str(tmp_path), "level": 2}
    workflows = Accuracy(user_config)
    workflows.run()

    if sampling_grid_first_step == "reference_elev":
        vcrs_res = vcrs_first_step[0]
    else:
        vcrs_res = vcrs_first_step[1]

    assert xdem.DEM(Path(tmp_path / "rasters" / "reference_elev_reprojected.tif")).vcrs == vcrs_res
    assert xdem.DEM(Path(tmp_path / "rasters" / "to_be_aligned_elev_reprojected.tif")).vcrs == vcrs_res
    assert xdem.DEM(Path(tmp_path / "rasters" / "aligned_elev.tif")).vcrs == vcrs_res


@pytest.mark.parametrize("difference", ["shape", "transform", "crs"])
@pytest.mark.parametrize("execution", [None, {"backend": "dask", "chunks": {"raster": [200, 200]}}])
def test_no_sampling_grid_requires_matching_grids(
    get_accuracy_inputs_test: Dict[str, Any], tmp_path: Path, difference: str, execution: Any
) -> None:
    """Reject mismatched raster grids when no sampling grid is specified."""
    config = get_accuracy_inputs_test
    config["outputs"] = {"path": str(tmp_path), "level": 1, "generate_pdf": False}
    config["coregistration"] = {"process": False}
    config["inputs"]["sampling_grid"] = None
    config["execution"] = execution

    dem = xdem.DEM(config["inputs"]["reference_elev"]["path_to_elev"])
    if difference == "shape":
        rows, cols = dem.shape
        dem = dem.icrop((0, 0, cols - 3, rows - 3))
    elif difference == "transform":
        dem.set_transform(dem.transform * Affine.translation(1, 0))
    else:
        dem.set_crs(4326)
    dem.to_file(tmp_path / "different_dem.tif")
    config["inputs"]["to_be_aligned_elev"]["path_to_elev"] = str(tmp_path / "different_dem.tif")

    with pytest.raises(ValueError, match="same shape, transform and CRS"):
        Accuracy(config).run()
