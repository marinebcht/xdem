# Copyright (c) 2025 Centre National d'Etudes Spatiales (CNES)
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
Accuracy class from workflow
"""

import matplotlib

matplotlib.use("Agg")

import logging
import time
from datetime import datetime
from functools import partial
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd
from geoutils.raster import Raster, RasterType

import xdem
from xdem._misc import import_optional
from xdem.workflows import toolbox
from xdem.workflows.schemas import ACCURACY_SCHEMA
from xdem.workflows.workflows import _ALIAS, Workflows


class Accuracy(Workflows):
    """
    Accuracy class, inherits from the Workflow class to apply a workflow.
    """

    def __init__(self, config_dem: str | Dict[str, Any], output: str | None = None) -> None:
        """
        Initialization with configuration file.

        :param config_dem: Path to user configuration file.
        """

        yaml = import_optional("yaml", package_name="pyyaml")

        self.schema = ACCURACY_SCHEMA
        self.elapsed: float | None = None
        self.df_stats: pd.DataFrame | None = None

        super().__init__(config_dem, output)
        self.create_output_dir()

        self.compute_coreg = self.config["coregistration"]["process"]

        if not self.compute_coreg:
            del self.config["coregistration"]["step_one"]
        else:
            if self.config["inputs"]["sampling_grid"] is None:
                raise ValueError(
                    'In case of a coregistration process, "sampling grid" must be set to '
                    '"reference_elev" or "to_be_aligned_elev"'
                )

        yaml_str = yaml.dump(self.config, allow_unicode=True, Dumper=self.NoAliasDumper)
        Path(self.outputs_folder / "used_config.yaml").write_text(yaml_str, encoding="utf-8")

        self.config = self.remove_none(self.config)  # type: ignore

    def _load_data(self) -> tuple[float, float]:
        """
        Load data

        :return vmin, vmax: to plot elevation data with the same scale
        """
        self.reference_elev, ref_mask, ref_mask_path = self.load_dem(
            self.config["inputs"].get("reference_elev", None), dask=self.dask
        )
        self.to_be_aligned_elev, tba_mask, tba_path_mask = self.load_dem(
            self.config["inputs"]["to_be_aligned_elev"], dask=self.dask
        )
        if self.reference_elev is None:
            self.reference_elev = self._get_reference_elevation()

        if isinstance(self.reference_elev, Raster):
            ref_percentiles = np.nanpercentile(self.reference_elev, q=[5, 95])
            tba_percentiles = np.nanpercentile(self.to_be_aligned_elev, q=[5, 95])
        else:
            import dask
            import dask.array as da

            # Exact global percentiles require gathering each DEM into a single reduction chunk.
            ref_percentiles, tba_percentiles = dask.compute(
                da.nanpercentile(self.reference_elev.data, q=[5, 95], axis=(0, 1)),
                da.nanpercentile(self.to_be_aligned_elev.data, q=[5, 95], axis=(0, 1)),
            )
        vmin = float(min(ref_percentiles[0], tba_percentiles[0]))
        vmax = float(max(ref_percentiles[1], tba_percentiles[1]))

        toolbox.generate_plot(
            dem=self.reference_elev if isinstance(self.reference_elev, Raster) else self.reference_elev.dem,
            title="Reference elevation",
            file_path=self.outputs_folder / "plots" / "inputs.png",
            dem_right=self.to_be_aligned_elev
            if isinstance(self.to_be_aligned_elev, Raster)
            else self.to_be_aligned_elev.dem,
            title_dem_right="To-be-aligned elevation",
            vmin=vmin,
            vmax=vmax,
        )
        if ref_mask is not None or tba_mask is not None:
            if ref_mask is not None:
                inlier_mask_crop = (
                    ref_mask.reproject(self.reference_elev, silent=True).crop(self.reference_elev)
                    if isinstance(ref_mask, Raster)
                    else ref_mask.dem.reproject(self.reference_elev.dem).dem.crop(self.reference_elev.dem)
                )
                self.reference_elev.data = np.where(inlier_mask_crop.data, self.reference_elev.data, np.nan)

            if tba_mask is not None:
                inlier_mask_crop = (
                    tba_mask.reproject(self.to_be_aligned_elev, silent=True).crop(self.to_be_aligned_elev)
                    if isinstance(tba_mask, Raster)
                    else tba_mask.dem.reproject(self.to_be_aligned_elev.dem, silent=True).dem.crop(
                        self.to_be_aligned_elev.dem
                    )
                )
                self.to_be_aligned_elev.data = np.where(inlier_mask_crop.data, self.to_be_aligned_elev.data, np.nan)
            toolbox.generate_plot(
                dem=self.reference_elev if isinstance(self.reference_elev, Raster) else self.reference_elev.dem,
                title="Masked terrain for reference elevation",
                file_path=self.outputs_folder / "plots" / "masked_elev_map.png",
                dem_right=self.to_be_aligned_elev
                if isinstance(self.to_be_aligned_elev, Raster)
                else self.to_be_aligned_elev.dem,
                title_dem_right="Masked terrain for to-be-aligned elevation",
                vmin=vmin,
                vmax=vmax,
            )

        self.dico_to_show = [
            ("Information about inputs", self.config["inputs"]),
        ]

        return vmin, vmax

    def _get_reference_elevation(self) -> float:
        """
        Get reference elevation.
        """

        raise NotImplementedError("This is not implemented, add a reference elevation")

    def _compute_coregistration(self) -> RasterType:
        """
        Wrapper for coregistration.
        """

        coreg_steps = ["step_one", "step_two", "step_three"]
        coreg_functions = []

        method_map = {
            "NuthKaab": xdem.coreg.NuthKaab,
            "DhMinimize": xdem.coreg.DhMinimize,
            "VerticalShift": xdem.coreg.VerticalShift,
            "DirectionalBias": xdem.coreg.DirectionalBias,
            "TerrainBias": xdem.coreg.TerrainBias,
            "LZD": xdem.coreg.LZD,
        }

        for step in coreg_steps:
            config_coreg = self.config["coregistration"].get(step)
            if config_coreg:
                method_name = config_coreg.get("method")
                coreg_extra = config_coreg.get("extra_information", {})
                coreg_fun = partial(method_map[method_name], **coreg_extra)
                coreg_functions.append(coreg_fun())
        my_coreg = sum(coreg_functions[1:], coreg_functions[0]) if len(coreg_functions) > 1 else coreg_functions[0]

        # Coregister
        if isinstance(self.to_be_aligned_elev, xdem.DEM):
            aligned_elev = self.to_be_aligned_elev.coregister_3d(self.reference_elev, my_coreg, random_state=42)
        else:
            aligned_elev = self.to_be_aligned_elev.dem.coregister_3d(self.reference_elev.dem, my_coreg, random_state=42)
        toolbox.save_dem(aligned_elev, self.outputs_folder / "rasters" / "aligned_elev.tif")

        self.dico_to_show.append(("Coregistration user configuration", self.config["coregistration"]))

        for idx, step in enumerate(coreg_steps):
            config_coreg = self.config["coregistration"].get(step)
            if config_coreg:
                method_name = config_coreg.get("method")
                self.dico_to_show.append(
                    (f"{method_name} inputs", toolbox.recursive_format_values(coreg_functions[idx].meta["inputs"]))
                )
                self.dico_to_show.append(
                    (f"{method_name} outputs", toolbox.recursive_format_values(coreg_functions[idx].meta["outputs"]))
                )

        return aligned_elev

    def _prepare_datas(self, vmin: float, vmax: float) -> None:
        """
        Compute reprojection.

        :param vmin: to plot elevation data with the same scale
        :param vmax: to plot elevation data with the same scale
        """

        sampling_grid = self.config["inputs"]["sampling_grid"]

        ref = self.reference_elev
        tba = self.to_be_aligned_elev
        ref_raster = self.reference_elev if isinstance(self.reference_elev, Raster) else self.reference_elev.dem
        tba_raster = (
            self.to_be_aligned_elev if isinstance(self.to_be_aligned_elev, Raster) else self.to_be_aligned_elev.dem
        )

        # Reprojection
        if sampling_grid == "reference_elev":
            crs_utm = ref_raster.get_metric_crs()
        else:
            crs_utm = tba_raster.get_metric_crs()

        logging.info("Computing reprojection")
        if not crs_utm.is_geographic:
            logging.info(f"CRS not geographic: data reprojection with {crs_utm}")
            tba = tba_raster.reproject(crs=crs_utm)
            ref = ref_raster.reproject(crs=crs_utm)

        ref_raster = ref if isinstance(ref, Raster) else ref.dem
        tba_raster = tba if isinstance(tba, Raster) else tba.dem

        if sampling_grid == "reference_elev":
            tba = tba_raster.reproject(ref, silent=True)
        elif sampling_grid == "to_be_aligned_elev":
            ref = ref_raster.reproject(tba, silent=True)

        ref_raster = ref if isinstance(ref, Raster) else ref.dem
        tba_raster = tba if isinstance(tba, Raster) else tba.dem

        if not ref_raster.stats("validcount") or not tba_raster.stats("validcount"):
            msg_error = "Reference and to-be-aligned elevation datasets do not overlap horizontally. "
            if self.compute_coreg:
                msg_error += (
                    "All possible coregistration methods rely on elevation differencing, and thus produce only NaNs. "
                )
            else:
                msg_error += "No differences can be calculated. "
            msg_error += (
                "If no large misalignment was expected, check the georeferencing of your data and re-set it "
                "manually with 'set_crs()' or 'set_transform()'."
            )
            raise ValueError(msg_error)

        # Intersection
        logging.info("Computing intersection")
        coord_intersection = ref_raster.intersection(tba_raster)

        if sampling_grid == "reference_elev":
            tba = tba_raster.crop(coord_intersection)
            self.reference_elev = ref
            self.to_be_aligned_elev = tba
            toolbox.generate_plot(
                tba if isinstance(tba, Raster) else tba.dem,
                title="Preprocessed to-be-aligned elevation",
                file_path=self.outputs_folder / "plots" / "preprocessed_to_be_aligned_elev_map.png",
                vmin=vmin,
                vmax=vmax,
            )
        else:
            ref = ref_raster.crop(coord_intersection)
            self.reference_elev = ref
            self.to_be_aligned_elev = tba
            toolbox.generate_plot(
                ref if isinstance(ref, Raster) else ref.dem,
                title="Preprocessed reference elevation",
                file_path=self.outputs_folder / "plots" / "preprocessed_reference_elev_map.png",
                vmin=vmin,
                vmax=vmax,
            )

        if self.level > 1:
            toolbox.save_dem(self.reference_elev, self.outputs_folder / "rasters" / "reference_elev_reprojected.tif")
            toolbox.save_dem(
                self.to_be_aligned_elev, self.outputs_folder / "rasters" / "to_be_aligned_elev_reprojected.tif"
            )

    def run(self) -> None:
        """
        Run function for the coregistration workflow.

        :return: None
        """
        with self.execution_context():
            self._run()

    def _run(self) -> None:
        t0 = time.time()

        vmin, vmax = self._load_data()

        # Reprojection step
        if "sampling_grid" in self.config["inputs"]:
            self._prepare_datas(vmin, vmax)
        else:
            ref = self.reference_elev if isinstance(self.reference_elev, Raster) else self.reference_elev.dem
            if not ref.georeferenced_grid_equal(self.to_be_aligned_elev):
                raise ValueError(
                    "Reference and to-be-aligned elevation datasets must have the same shape, transform and CRS "
                    "when no sampling grid is specified."
                )

        if self.compute_coreg:
            # Coregistration step
            aligned_elev = self._compute_coregistration()
        else:
            logging.info("Coregistration not executed, returned to_be_aligned_elev")
            aligned_elev = self.to_be_aligned_elev

        stats_keys = list(dict.fromkeys(["min", "max", "nmad", "median"] + (self.config["statistics"] or [])))

        if self.compute_coreg:
            self.diff_before = self.to_be_aligned_elev - self.reference_elev
            self.stats_before = (
                self.diff_before.stats(stats_keys)
                if isinstance(self.diff_before, xdem.DEM)
                else self.diff_before.dem.stats(stats_keys)
            )

            self.diff_after = (
                (aligned_elev.reproject(self.reference_elev) - self.reference_elev)
                if isinstance(aligned_elev, xdem.DEM)
                else (aligned_elev.dem.reproject(self.reference_elev.dem) - self.reference_elev)
            )
            self.stats_after = (
                self.diff_after.stats(stats_keys)
                if isinstance(self.diff_after, xdem.DEM)
                else self.diff_after.dem.stats(stats_keys)
            )

            vmin_diff = min(
                -(self.stats_before["median"] + 3 * self.stats_before["nmad"]),
                -(self.stats_after["median"] + 3 * self.stats_after["nmad"]),
            )
            vmax_diff = max(
                self.stats_before["median"] + 3 * self.stats_before["nmad"],
                self.stats_after["median"] + 3 * self.stats_after["nmad"],
            )

            if self.level == 1:
                toolbox.generate_plot(
                    dem=self.diff_before if isinstance(self.diff_before, Raster) else self.diff_before.dem,
                    title="Difference between To-be-aligned and Reference elevation\n(before coregistration)",
                    file_path=self.outputs_folder / "plots" / "diff_elev_diff_coreg_map.png",
                    dem_right=self.diff_after if isinstance(self.diff_after, Raster) else self.diff_after.dem,
                    title_dem_right="Difference between Aligned and Reference elevation\n(after coregistration)",
                    vmin=vmin_diff,
                    vmax=vmax_diff,
                    cmap="RdBu",
                )
            else:
                toolbox.generate_plot_with_profiles(
                    dem=self.diff_before if isinstance(self.diff_before, Raster) else self.diff_before.dem,
                    title="Difference between To-be-aligned and Reference elevation\n(before coregistration)",
                    file_path=self.outputs_folder / "plots" / "diff_elev_before_coreg_map.png",
                    vmin=vmin_diff,
                    vmax=vmax_diff,
                    cmap="RdBu",
                )

                toolbox.generate_plot_with_profiles(
                    dem=self.diff_after if isinstance(self.diff_after, Raster) else self.diff_after.dem,
                    title="Difference between Aligned and Reference elevation\n(after coregistration)",
                    file_path=self.outputs_folder / "plots" / "diff_elev_after_coreg_map.png",
                    vmin=vmin_diff,
                    vmax=vmax_diff,
                    cmap="RdBu",
                )

                if isinstance(self.to_be_aligned_elev, xdem.DEM):
                    self.diff_coreg_tba = aligned_elev.reproject(self.to_be_aligned_elev) - self.to_be_aligned_elev
                else:
                    self.diff_coreg_tba = (
                        aligned_elev.dem.reproject(self.to_be_aligned_elev.dem) - self.to_be_aligned_elev
                    )
                toolbox.generate_plot_with_profiles(
                    dem=self.diff_coreg_tba if isinstance(self.diff_coreg_tba, Raster) else self.diff_coreg_tba.dem,
                    title="Difference between Aligned and To-be-aligned elevation\n(after coregistration)",
                    file_path=self.outputs_folder / "plots" / "diff_elev_coreg_tba_map.png",
                    cmap="RdBu",
                )
        else:
            self.diff = self.to_be_aligned_elev - self.reference_elev

            self.stats = (
                self.diff.stats(stats_keys) if isinstance(self.diff, xdem.DEM) else self.diff.dem.stats(stats_keys)
            )

            vmin, vmax = -(self.stats["median"] + 3 * self.stats["nmad"]), self.stats["median"] + 3 * self.stats["nmad"]
            if self.level == 1:
                toolbox.generate_plot(
                    dem=self.diff if isinstance(self.diff, Raster) else self.diff.dem,
                    title="Difference between To-be-aligned and Reference elevation",
                    file_path=self.outputs_folder / "plots" / "diff_elev_without_coreg_map.png",
                    vmin=vmin,
                    vmax=vmax,
                    cmap="RdBu",
                )
            else:
                self.diff = self.diff.compute() if not isinstance(self.diff, xdem.DEM) else self.diff
                toolbox.generate_plot_with_profiles(
                    dem=self.diff if isinstance(self.diff, Raster) else self.diff.dem,
                    title="Difference between To-be-aligned and Reference elevation",
                    file_path=self.outputs_folder / "plots" / "diff_elev_without_coreg_map.png",
                    vmin=vmin,
                    vmax=vmax,
                    cmap="RdBu",
                )
        if self.compute_coreg:
            stat_items = [
                (self.reference_elev, "reference_elev", "Reference elevation", 2),
                (self.to_be_aligned_elev, "to_be_aligned_elev", "To-be-aligned elevation", 2),
                (aligned_elev, "aligned_elev", "Aligned elevation", 1),
                (
                    self.diff_before,
                    "diff_elev_before_coreg",
                    "Difference before coreg",
                    1,
                ),
                (
                    self.diff_after,
                    "diff_elev_after_coreg",
                    "Difference after coreg",
                    1,
                ),
            ]
        else:
            stat_items = [
                (self.reference_elev, "reference_elev", "Reference elevation", 2),
                (self.to_be_aligned_elev, "to_be_aligned_elev", "To-be-aligned elevation", 2),
                (self.diff, "diff_elev_without_coreg", "Elevation difference without coregistration", 2),
            ]

        if self.compute_coreg:
            computed_stats = {
                "diff_elev_before_coreg": self.stats_before,
                "diff_elev_after_coreg": self.stats_after,
            }
        else:
            computed_stats = {"diff_elev_without_coreg": self.stats}

        list_df_var = []
        for i, (data, fname, title, level) in enumerate(stat_items):
            if (level > self.level and self.compute_coreg) or self.config["statistics"] is None:
                continue
            requested = self.config["statistics"]
            raw_stats = computed_stats.get(fname)
            if raw_stats is None:
                logging.info(f"Computing statistics on {fname}: {requested}")
                raw_stats = data.stats(requested) if isinstance(data, Raster) else data.dem.stats(requested)
            stats = {_ALIAS.get(metric, metric): raw_stats[metric] for metric in requested}

            toolbox.save_stat_as_csv(stats, self.outputs_folder / "tables" / f"{fname}_stats.csv")  # type: ignore

            df = pd.DataFrame(data=stats, index=[i])
            df.insert(loc=0, column="Data", value=[title])
            list_df_var.append(df)

        if len(list_df_var) > 0:
            df_stats = pd.concat(list_df_var)
            df_stats.set_index("Data", inplace=True)
        else:
            df_stats = None
        self.df_stats = df_stats

        if self.compute_coreg:
            toolbox.compute_histogram(
                self.stats_before,
                self.stats_after,
                self.diff_before,
                self.diff_after,
                self.outputs_folder / "plots" / "elev_diff_histo.png",
            )
            if self.level > 1:
                toolbox.save_dem(self.diff_before, self.outputs_folder / "rasters" / "diff_elev_before_coreg_map.tif")
                toolbox.save_dem(self.diff_after, self.outputs_folder / "rasters" / "diff_elev_after_coreg_map.tif")
                toolbox.save_dem(self.diff_coreg_tba, self.outputs_folder / "rasters" / "diff_elev_coreg_tba_map.tif")
        else:
            if self.level > 1:
                toolbox.save_dem(self.diff, self.outputs_folder / "rasters" / "diff_elev_without_coreg_map.tif")

        t1 = time.time()
        self.elapsed = t1 - t0

        self.create_html(self.dico_to_show)
        if self.config["outputs"]["generate_pdf"]:
            toolbox.generate_pdf(self.outputs_folder / "report.html", self.outputs_folder / "report.pdf")

        # Remove empty folder
        for folder in self.outputs_folder.rglob("*"):
            if folder.is_dir():
                try:
                    folder.rmdir()
                except OSError:
                    pass

    def create_html(self, list_dict: list[tuple[str, dict[str, Any]]]) -> None:
        """
        Create HTML page from png files and table.

        :param list_dict: List containing tuples of title and various dictionaries.

        :return: None
        """
        html = "<html>\n<head><meta charset='UTF-8'><title>Qualify elevation results</title></head>\n<body>\n"

        # Title and version/date/time summary
        html += "<h1>Accuracy assessment report — xDEM</h1>\n"

        html += f"<p>xDEM version: {xdem.__version__}</p>"
        html += f"<p>Date: {datetime.now().strftime('%d/%m/%Y %H:%M:%S')}</p>"
        html += f"<p>Computing time: {self.elapsed:.2f} seconds</p>"

        # Plot input elevation data
        html += "<h2>Elevation inputs</h2>\n"
        html += "<img src='plots/inputs.png' alt='Image PNG' style='width: 100%; height: auto;'>\n"

        if (
            "path_to_mask" in self.config["inputs"]["reference_elev"]
            or "path_to_mask" in self.config["inputs"]["to_be_aligned_elev"]
        ):
            html += "<h2>Masked elevation data</h2>\n"
            html += "<img src='plots/masked_elev_map.png' alt='Image PNG' style='width: 100%; height: auto;'>\n"

        def format_values(val: Any) -> Any:
            """Format values for the dictionary."""
            if isinstance(val, float):
                return np.format_float_positional(val)
            elif callable(val):
                return val.__name__
            else:
                return str(val)

        def print_dict(title: str, dictionary: dict[str, Any]) -> str:
            div_html = "<div style='clear: both; margin-bottom: 30px;'>\n"
            div_html += f"<h2>{title}</h2>\n"
            div_html += "<table border='1' cellspacing='0' cellpadding='5'>\n"
            div_html += "<tr><th>Information</th><th>Value</th></tr>\n"
            for key, value in dictionary.items():
                if isinstance(value, dict):
                    value = {k: format_values(v) for k, v in value.items()}
                div_html += f"<tr><td>{key}</td><td>{value}</td></tr>\n"
            div_html += "</table>\n"
            div_html += "</div>\n"
            return div_html

        def print_png(title: str, width: int = 100) -> str:
            return (
                f"<img src='plots/{title}.png' alt='Image PNG' style='width: {width}%; "
                f"height: auto; justify-content: center'>\n"
            )

        # Metadata: Inputs
        inputs_information = list_dict[0]
        html += print_dict(inputs_information[0], inputs_information[1])

        # Plot preprocessed data if did
        if "sampling_grid" in self.config["inputs"] and self.config["inputs"]["sampling_grid"] is not None:
            if self.config["inputs"]["sampling_grid"] == "reference_elev":
                preprocessed_data = "preprocessed_to_be_aligned_elev_map"
            else:
                preprocessed_data = "preprocessed_reference_elev_map"

            html += "<h2>Preprocessed elevation data</h2>\n"
            html += print_png(preprocessed_data)

        # Metadata: Inputs
        for title, dictionary in list_dict[1:]:  # type: ignore
            html += print_dict(title, dictionary)

        if self.compute_coreg and self.level > 1:
            html += print_png("diff_elev_coreg_tba_map")

        # Statistics table:
        if self.df_stats is not None:
            html += "<h2>Statistics</h2>\n"
            html += "<table border='1' cellspacing='0' cellpadding='5'>\n"
            # Plot one stat by row
            df_cols = "".join([f'<td style="font-weight:bold">{col}</td>' for col in self.df_stats.T.columns])
            html += f'<tr><td style="font-weight:bold">Data</td>{df_cols}</tr>\n'
            for key, value in self.df_stats.T.iterrows():
                df_values = "".join([f"<td>{toolbox.format_values(val, key)}</td>" for val in value.values])
                html += f"<tr><td>{key}</td>{df_values}</tr>\n"
            html += "</table>\n"

        # Coregistration: Add elevation difference plot and histograms before/after
        if self.compute_coreg:
            html += "<h2>Elevation differences</h2>\n"
            if self.level == 1:
                html += print_png("diff_elev_diff_coreg_map")
            else:
                html += print_png("diff_elev_before_coreg_map")
                html += print_png("diff_elev_after_coreg_map")

            html += "<h2>Differences histogram</h2>\n"
            html += print_png("elev_diff_histo")

        else:
            html += "<h2>Elevation differences</h2>\n"
            html += print_png("diff_elev_without_coreg_map")

        html += """
         </body>
         </html>
         """

        with open(self.outputs_folder / "report.html", "w", encoding="utf-8") as f:
            f.write(html)

        logging.info("Report generated in " + str(self.outputs_folder / "report.html"))
