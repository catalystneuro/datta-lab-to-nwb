"""Primary script to run to convert an entire session for of data using the NWBConverter."""

import math
import shutil
import traceback
from pathlib import Path
from typing import Union, Literal

from neuroconv.utils import dict_deep_update, load_dict_from_file
from pynwb import NWBHDF5IO

from datta_lab_to_nwb.markowitz_gillis_nature_2023.nwbconverter import DattaNWBConverter

# Photometry quality criteria (Methods): maximum dF/F above 1.5% and dLight-reference correlation below 0.6.
MIN_SIGNAL_MAX = 1.5
MAX_SIGNAL_REFERENCE_CORR = 0.6


def _safe_session_to_nwb(
    *,
    session_uuid: str,
    processed_path: Union[str, Path],
    raw_path: Union[str, Path, None],
    output_dir_path: Union[str, Path],
    experiment_type: Literal["reinforcement", "photometry", "reinforcement-photometry", "velocity-modulation"],
    log_file_path: Path,
    processed_only: bool = False,
    stub_test: bool = False,
):
    try:
        session_to_nwb(
            session_uuid=session_uuid,
            processed_path=processed_path,
            raw_path=raw_path,
            output_dir_path=output_dir_path,
            experiment_type=experiment_type,
            processed_only=processed_only,
            stub_test=stub_test,
        )
    except Exception as exception:
        with open(file=log_file_path, mode="w") as io:
            io.write(f"{type(exception)}: {str(exception)}\n\n{traceback.format_exc()}")


def session_to_nwb(
    session_uuid: str,
    processed_path: Union[str, Path],
    raw_path: Union[str, Path, None],
    output_dir_path: Union[str, Path],
    experiment_type: Literal["reinforcement", "photometry", "reinforcement-photometry", "velocity-modulation"],
    processed_only: bool = False,
    stub_test: bool = False,
):
    processed_path = Path(processed_path)
    output_dir_path = Path(output_dir_path)
    if stub_test:
        output_dir_path = output_dir_path / "nwb_stub"
    output_dir_path.mkdir(parents=True, exist_ok=True)
    session_id = f"{experiment_type}-{session_uuid}"

    nwbfile_path = output_dir_path / f"{session_id}.nwb"
    if nwbfile_path.exists():
        return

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
            if has_photometry:
                source_data["IRVideo"] = dict(
                    data_path=str(raw_path / "ir.avi"),
                    timestamp_path=depth_ts_path,
                    **common_source_data,
                    alignment_path=alignment_path,
                )
                conversion_options["IRVideo"] = {}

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
    if has_reinforcement and session_metadata["exclude"]:
        exclusion_notes.append("Excluded from the paper's analyses (lab exclude flag).")
    if exclusion_notes:
        metadata["NWBFile"]["notes"] = " ".join(exclusion_notes)

    # Run conversion
    converter.run_conversion(
        metadata=metadata, nwbfile_path=nwbfile_path, conversion_options=conversion_options, overwrite=True
    )


if __name__ == "__main__":
    # Parameters for conversion
    processed_path = Path("/Volumes/T7/CatalystNeuro/NWB/Datta/dopamine-reinforces-spontaneous-behavior")
    raw_rp_path = Path("/Volumes/T7/CatalystNeuro/NWB/Datta/xtra_raw/session_20210215162554-455929")
    raw_velocity_path = Path("/Volumes/T7/CatalystNeuro/NWB/Datta/xtra_raw/velocity_modulation")
    output_dir_path = Path("/Volumes/T7/CatalystNeuro/NWB/Datta/conversion_nwb/")
    if output_dir_path.exists():
        shutil.rmtree(
            output_dir_path, ignore_errors=True
        )  # ignore errors due to MacOS race condition (https://github.com/python/cpython/issues/81441)
    stub_test = False

    # Example UUIDs
    dls_dlight_1_example = "18dc5ad5-13f0-4297-8b21-75d434770e57"
    photometry_examples = [dls_dlight_1_example]
    reinforcement_example = "dcf0767a-b75d-4c79-a242-84dd5b5cdd00"
    excitation_example = "380d4711-85a6-4672-ad48-76e91607c41f"
    excitation_pulsed_example = "be01945e-c6d0-4bca-bd56-4d4466d9d832"
    reinforcement_examples = [reinforcement_example, excitation_example, excitation_pulsed_example]
    figure1d_example = "2891f649-4fbd-4119-a807-b8ef507edfab"
    pulsed_photometry_example = "b8360fcd-acfd-4414-9e67-ba0dc5c979a8"
    excitation_photometry_example = "95bec433-2242-4276-b8a5-6d069afa3910"
    reinforcement_photometry_examples = [figure1d_example, pulsed_photometry_example, excitation_photometry_example]
    raw_rp_example = "b814a426-7ec9-440e-baaa-105ba27a5fa6"
    velocity_modulation_example = "c621e134-50ec-4e8b-8175-a8c023d92789"
    duplicated_session_example = "1c5441a6-aee8-44ff-999d-6f0787ad4632"

    experiment_type2example_sessions = {
        "reinforcement-photometry": [raw_rp_example],
        "velocity-modulation": [velocity_modulation_example],
        "reinforcement": [duplicated_session_example],
    }
    experiment_type2raw_path = {
        "reinforcement-photometry": raw_rp_path,
        "velocity-modulation": raw_velocity_path,
        "reinforcement": "",
    }
    for experiment_type, example_sessions in experiment_type2example_sessions.items():
        if experiment_type == "reinforcement":
            processed_only = True
        else:
            processed_only = False
        for example_session in example_sessions:
            session_to_nwb(
                session_uuid="0fc7bbac-adee-46d8-897a-213a56983ebe",
                processed_path=processed_path,
                raw_path=experiment_type2raw_path[experiment_type],
                output_dir_path=output_dir_path,
                experiment_type=experiment_type,
                processed_only=processed_only,
                stub_test=stub_test,
            )
    with NWBHDF5IO(output_dir_path / f"reinforcement-photometry-{raw_rp_example}.nwb", "r") as io:
        nwbfile = io.read()

    # nwbfile_path = output_dir_path / f"{figure1d_example}.nwb"
    # paper_metadata_path = Path(__file__).parent / "markowitz_gillis_nature_2023_metadata.yaml"
    # reproduce_figures.reproduce_fig1d(nwbfile_path, paper_metadata_path)
