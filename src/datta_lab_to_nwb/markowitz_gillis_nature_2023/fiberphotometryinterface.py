"""Primary class for converting fiber photometry data (dLight fluorescence)."""

from typing import Union

import pandas as pd
import numpy as np

from pynwb.file import NWBFile
from pynwb.ophys import RoiResponseSeries
from hdmf.common import DynamicTable
from neuroconv.tools import nwb_helpers
from neuroconv.utils import FilePathType
from hdmf.backends.hdf5.h5_utils import H5DataIO

from .rawfiberphotometryinterface import RawFiberPhotometryInterface


class FiberPhotometryInterface(RawFiberPhotometryInterface):
    def __init__(
        self,
        file_path: str,
        session_uuid: str,
        session_id: str,
        session_metadata_path: str,
        subject_metadata_path: str,
        tdt_path: Union[FilePathType, None] = None,
        tdt_metadata_path: Union[FilePathType, None] = None,
        alignment_path: str = None,
        depth_timestamp_path: str = None,
    ):
        # This should load the data lazily and prepare variables you need
        columns = (
            "uuid",
            "timestamp",
            "signal_dff",
            "reference_dff",
            "uv_reference_fit",
            "reference_dff_fit",
        )
        super().__init__(
            file_path=file_path,
            tdt_path=tdt_path,
            tdt_metadata_path=tdt_metadata_path,
            depth_timestamp_path=depth_timestamp_path,
            session_uuid=session_uuid,
            session_id=session_id,
            columns=columns,
            session_metadata_path=session_metadata_path,
            subject_metadata_path=subject_metadata_path,
            alignment_path=alignment_path,
        )

    def get_original_timestamps(self) -> np.ndarray:
        session_df = pd.read_parquet(
            self.source_data["file_path"],
            columns=["timestamp", "uuid"],
            filters=[("uuid", "==", self.source_data["session_uuid"])],
        )
        return np.sort(session_df["timestamp"].to_numpy(), kind="stable")

    def align_processed_timestamps(self, metadata: dict) -> np.ndarray:
        timestamps = self.get_original_timestamps()
        self.set_aligned_timestamps(aligned_timestamps=timestamps)
        if self.source_data["alignment_path"] is not None:
            aligned_starting_time = (
                metadata["Alignment"]["bias"] / metadata["Constants"]["DEMODULATED_PHOTOMETRY_SAMPLING_RATE"]
            )
            self.set_aligned_starting_time(aligned_starting_time=aligned_starting_time)
        return self.aligned_timestamps

    def add_to_nwbfile(self, nwbfile: NWBFile, metadata: dict) -> None:
        super().add_to_nwbfile(nwbfile, metadata)
        timestamps = self.align_processed_timestamps(metadata)
        session_df = pd.read_parquet(
            self.source_data["file_path"],
            columns=self.source_data["columns"],
            filters=[("uuid", "==", self.source_data["session_uuid"])],
        ).sort_values("timestamp", kind="stable", ignore_index=True)
        notnan = pd.notnull(session_df.signal_dff)

        if not any(notnan):
            return

        signal_series = RoiResponseSeries(
            name="SignalDfOverF",
            description="The ΔF/F from the blue light excitation (470nm) corresponding to the dopamine signal.",
            data=H5DataIO(session_df.signal_dff.to_numpy()[notnan], compression=True),
            unit="a.u.",
            timestamps=H5DataIO(timestamps[notnan], compression=True),
            rois=self.fibers_ref,
        )
        reference_series = RoiResponseSeries(
            name="ReferenceDfOverF",
            description="The ∆F/F from the isosbestic UV excitation (405nm) corresponding to the reference signal.",
            data=H5DataIO(session_df.reference_dff.to_numpy()[notnan], compression=True),
            unit="a.u.",
            timestamps=signal_series.timestamps,
            rois=self.fibers_ref,
        )
        reference_fit_series = RoiResponseSeries(
            name="ReferenceDfOverFSmoothed",
            description=(
                "The ∆F/F from the isosbestic UV excitation (405nm) that has been smoothed "
                "(See Methods: Photometry Active Referencing)."
            ),
            data=H5DataIO(session_df.reference_dff_fit.to_numpy()[notnan], compression=True),
            unit="a.u.",
            timestamps=signal_series.timestamps,
            rois=self.fibers_ref,
        )
        uv_reference_fit_series = RoiResponseSeries(
            name="UVReferenceFSmoothed",
            description=(
                "Raw fluorescence (F) from the isosbestic UV excitation (405nm) that has been smoothed "
                "(See Methods: Photometry Active Referencing)."
            ),
            data=H5DataIO(session_df.uv_reference_fit.to_numpy()[notnan], compression=True),
            unit="n.a.",
            timestamps=signal_series.timestamps,
            rois=self.fibers_ref,
        )
        ophys_module = nwb_helpers.get_module(nwbfile, name="ophys", description="Fiber photometry data")
        ophys_module.add(signal_series)
        ophys_module.add(reference_series)
        ophys_module.add(reference_fit_series)
        ophys_module.add(uv_reference_fit_series)

        quality_metrics = DynamicTable(
            name="PhotometryQualityMetrics",
            description="The lab's quality metrics of this session's dLight recording.",
        )
        quality_metric_descriptions = dict(
            signal_max="Maximum dF/F of the dLight (470 nm) signal, in percent.",
            reference_max="Maximum dF/F of the isosbestic (405 nm) reference, in percent.",
            signal_reference_corr="Correlation between the dLight signal and the reference.",
            snr="Signal-to-noise ratio of the dLight signal.",
        )
        for name, description in quality_metric_descriptions.items():
            quality_metrics.add_column(name=name, description=description)
        quality_metrics.add_row(**{name: metadata["FiberPhotometry"][name] for name in quality_metric_descriptions})
        ophys_module.add(quality_metrics)
