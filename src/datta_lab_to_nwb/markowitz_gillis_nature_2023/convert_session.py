"""Primary script to run to convert an entire session for of data using the NWBConverter."""

import math
import traceback
from pathlib import Path
from typing import Union, Literal

from neuroconv.utils import dict_deep_update, load_dict_from_file

from datta_lab_to_nwb.markowitz_gillis_nature_2023.nwbconverter import DattaNWBConverter

# Photometry quality criteria (Methods): maximum dF/F above 1.5% and dLight-reference correlation below 0.6.
MIN_SIGNAL_MAX = 1.5
MAX_SIGNAL_REFERENCE_CORR = 0.6


def _safe_session_to_nwb(
    *,
    session_uuid: str,
    processed_path: Union[str, Path],
    raw_path: Union[str, Path, None],
    nwbfile_path: Union[str, Path],
    experiment_type: Literal["reinforcement", "photometry", "reinforcement-photometry", "velocity-modulation"],
    log_file_path: Path,
    processed_only: bool = False,
    published_videos: Union[dict, None] = None,
):
    try:
        session_to_nwb(
            session_uuid=session_uuid,
            processed_path=processed_path,
            raw_path=raw_path,
            nwbfile_path=nwbfile_path,
            experiment_type=experiment_type,
            processed_only=processed_only,
            published_videos=published_videos,
        )
    except Exception as exception:
        with open(file=log_file_path, mode="w") as io:
            io.write(f"{type(exception)}: {str(exception)}\n\n{traceback.format_exc()}")


def session_to_nwb(
    session_uuid: str,
    processed_path: Union[str, Path],
    raw_path: Union[str, Path, None],
    nwbfile_path: Union[str, Path],
    experiment_type: Literal["reinforcement", "photometry", "reinforcement-photometry", "velocity-modulation"],
    processed_only: bool = False,
    published_videos: Union[dict, None] = None,
):
    """
    published_videos maps a video name ("depth_video", "ir_video") to the path, relative to the NWB file, of that
    session's video already on DANDI; it is used when the video file is not in the raw folder.
    """
    published_videos = published_videos or {}
    processed_path = Path(processed_path)
    nwbfile_path = Path(nwbfile_path)
    if nwbfile_path.exists():
        return
    nwbfile_path.parent.mkdir(parents=True, exist_ok=True)
    session_id = f"{experiment_type}-{session_uuid}"

    photometry_path = processed_path / "dlight_raw_data/dlight_photometry_processed_full.parquet"
    if experiment_type == "velocity-modulation":
        optoda_path = processed_path / "optoda_raw_data/closed_loop_behavior_velocity_conditioned.parquet"
    else:
        optoda_path = processed_path / "optoda_raw_data/closed_loop_behavior.parquet"
    metadata_path = processed_path / "metadata"
    session_metadata_path = metadata_path / f"{experiment_type}-session-metadata.yaml"
    subject_metadata_path = metadata_path / f"{experiment_type}-subject-metadata.yaml"
    session_metadata = load_dict_from_file(session_metadata_path)
    session_metadata = session_metadata[session_uuid]
    common_source_data = dict(
        session_metadata_path=str(session_metadata_path),
        subject_metadata_path=str(subject_metadata_path),
        session_uuid=session_uuid,
        session_id=session_id,
    )
    has_reinforcement = "reinforcement" in session_metadata.keys()
    has_photometry = "photometry" in session_metadata.keys()

    source_data = dict(BehavioralSyllable=dict(**common_source_data))
    conversion_options = dict(BehavioralSyllable={})
    if has_reinforcement:
        source_data["Optogenetic"] = dict(file_path=str(optoda_path), **common_source_data)
        behavioral_syllable_path = optoda_path
    if has_photometry:
        source_data["FiberPhotometry"] = dict(file_path=str(photometry_path), **common_source_data)
        conversion_options["FiberPhotometry"] = {}
        # Note: if photometry and optogenetics are both present
        # photometry is used for syllable data bc it is quicker to load
        behavioral_syllable_path = photometry_path
    source_data["BehavioralSyllable"]["file_path"] = str(behavioral_syllable_path)
    if experiment_type == "velocity-modulation":
        conversion_options["BehavioralSyllable"] = dict(velocity_modulation=True)
        conversion_options["Optogenetic"] = dict(velocity_modulation=True)

    if raw_path is not None:
        raw_path = Path(raw_path)
        depth_ts_path = str(raw_path / "depth_ts.txt")
        alignment_path = str(raw_path / "alignment_df.parquet")
        if has_photometry:
            source_data["BehavioralSyllable"]["alignment_path"] = alignment_path
            source_data["FiberPhotometry"]["alignment_path"] = alignment_path
            source_data["FiberPhotometry"]["depth_timestamp_path"] = depth_ts_path
            tdt_paths = list(raw_path.glob("tdt_data*.dat"))
            if any(tdt_paths):
                source_data["FiberPhotometry"].update(tdt_path=str(tdt_paths[0]))
            tdt_metadata_paths = list(raw_path.glob("tdt_data*.json"))
            if any(tdt_metadata_paths):
                source_data["FiberPhotometry"].update(tdt_metadata_path=str(tdt_metadata_paths[0]))
            if has_reinforcement:
                source_data["Optogenetic"]["alignment_path"] = alignment_path
        if not processed_only:
            photometry_alignment = dict(alignment_path=alignment_path) if has_photometry else {}
            source_data["MoseqExtract"] = dict(
                file_path=str(raw_path / "proc/results_00.h5"), **common_source_data, **photometry_alignment
            )
            source_data["DepthVideo"] = dict(
                data_path=str(raw_path / "depth.avi"),
                timestamp_path=depth_ts_path,
                **common_source_data,
                **photometry_alignment,
            )
            conversion_options["MoseqExtract"] = {}
            conversion_options["DepthVideo"] = {}
            if "depth_video" in published_videos:
                source_data["DepthVideo"]["external_file"] = published_videos["depth_video"]
            if has_photometry:
                source_data["IRVideo"] = dict(
                    data_path=str(raw_path / "ir.avi"),
                    timestamp_path=depth_ts_path,
                    **common_source_data,
                    alignment_path=alignment_path,
                )
                conversion_options["IRVideo"] = {}
                if "ir_video" in published_videos:
                    source_data["IRVideo"]["external_file"] = published_videos["ir_video"]

    converter = DattaNWBConverter(source_data=source_data)
    metadata = converter.get_metadata()

    # Update metadata
    paper_metadata_path = Path(__file__).parent / "markowitz_gillis_nature_2023_metadata.yaml"
    paper_metadata = load_dict_from_file(paper_metadata_path)
    metadata = dict_deep_update(metadata, paper_metadata)
    if "Optogenetic" in source_data and experiment_type != "velocity-modulation":
        session_types = converter.data_interface_objects["Optogenetic"].get_session_types()
        id2sorted_index = metadata["BehavioralSyllable"]["id2sorted_index"]
        target_types = sorted(
            (id2sorted_index[target_syllable], types) for target_syllable, types in session_types.items()
        )
        metadata["NWBFile"]["session_description"] = " ".join(
            [f"{metadata['NWBFile']['session_description'].strip()}."]
            + [f"Target syllable {target_index}: {' and '.join(types)}." for target_index, types in target_types]
        )

    exclusion_notes = []
    if has_photometry:
        if math.isnan(session_metadata["signal_max"]):
            exclusion_notes.append("Excluded from the paper's photometry analyses: no dLight data.")
        elif not (
            session_metadata["signal_max"] > MIN_SIGNAL_MAX
            and session_metadata["signal_reference_corr"] < MAX_SIGNAL_REFERENCE_CORR
        ):
            exclusion_notes.append(
                "Excluded from the paper's photometry analyses: fails the quality criteria (maximum dF/F at most "
                f"{MIN_SIGNAL_MAX}% or dLight-reference correlation at least {MAX_SIGNAL_REFERENCE_CORR})."
            )
    if experiment_type in ("reinforcement", "reinforcement-photometry") and session_metadata["exclude"]:
        exclusion_notes.append("Excluded from the paper's analyses (lab exclude flag).")
    if exclusion_notes:
        metadata["NWBFile"]["notes"] = " ".join(exclusion_notes)

    # Run conversion
    converter.run_conversion(
        metadata=metadata, nwbfile_path=nwbfile_path, conversion_options=conversion_options, overwrite=True
    )


if __name__ == "__main__":
    processed_path = Path("/Volumes/T7/CatalystNeuro/Datta/dopamine-reinforces-spontaneous-behavior")
    raw_path = Path(
        "/Volumes/T7/CatalystNeuro/Datta/_aggregate_results_arhmm_photometry_06/session_20211216131420-073334"
    )
    output_dir_path = Path("/Volumes/T7/CatalystNeuro/Datta/conversion_nwb")
    session_uuid = "cd6a419f-5fba-41bf-90ef-99eeceea37c2"
    experiment_type = "photometry"
    session_to_nwb(
        session_uuid=session_uuid,
        processed_path=processed_path,
        raw_path=raw_path,
        nwbfile_path=output_dir_path / f"{experiment_type}-{session_uuid}.nwb",
        experiment_type=experiment_type,
    )
