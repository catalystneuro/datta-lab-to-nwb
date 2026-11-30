"""Convert the entire dataset.

Sessions already on DANDI:000559 are written to their published asset path inside the output folder, with links to
their videos on DANDI, so the folder can be uploaded over the published NWB files. Sessions not yet on DANDI are
written to a separate folder, to be named with `dandi organize`.
"""

import argparse
import json
from pathlib import Path
from typing import Union
from concurrent.futures import ProcessPoolExecutor, as_completed

import pandas as pd
import pyarrow.parquet as pq
from neuroconv.utils import load_dict_from_file
from tqdm import tqdm

from datta_lab_to_nwb.markowitz_gillis_nature_2023.convert_session import _safe_session_to_nwb

EXPERIMENT_TYPES = ("reinforcement", "reinforcement-photometry", "photometry", "velocity-modulation")
PUBLISHED_SESSIONS_PATH = Path(__file__).parent / "published_sessions.json"


def get_all_processed_uuids(*, processed_path: Path, cache_file_path: Path) -> set:
    if cache_file_path.exists():
        with open(file=cache_file_path, mode="r") as io:
            return set(json.load(fp=io))

    parquet_paths = [
        processed_path / "dlight_raw_data/dlight_photometry_processed_full.parquet",
        processed_path / "optoda_raw_data/closed_loop_behavior.parquet",
        processed_path / "optoda_raw_data/closed_loop_behavior_velocity_conditioned.parquet",
    ]
    all_processed_uuids = set()
    for parquet_path in parquet_paths:
        all_processed_uuids |= set(pd.read_parquet(parquet_path, columns=["uuid"])["uuid"])

    with open(file=cache_file_path, mode="w") as io:
        json.dump(obj=sorted(all_processed_uuids), fp=io, indent=4)
    return all_processed_uuids


def get_raw_folders(raw_dir_path: Path) -> dict:
    """Map each session uuid to its raw session folder."""
    raw_folders = {}
    for session_folder in raw_dir_path.glob("_aggregate_results_*/*"):
        results_file_path = session_folder / "proc" / "results_00.yaml"
        if results_file_path.exists():
            raw_folders[load_dict_from_file(results_file_path)["uuid"]] = session_folder
    return raw_folders


def has_usable_raw_folder(raw_path: Path) -> bool:
    """Sessions with an alignment file from before the lab stored the slope and bias are converted processed-only."""
    alignment_path = raw_path / "alignment_df.parquet"
    return not alignment_path.exists() or "slope" in pq.read_schema(alignment_path).names


def get_session_jobs(
    *,
    processed_path: Path,
    raw_dir_path: Path,
    output_dir_path: Path,
    new_sessions_dir_path: Path,
    log_dir_path: Path,
) -> list:
    """One set of _safe_session_to_nwb arguments per session in the metadata and the processed data."""
    with open(file=PUBLISHED_SESSIONS_PATH, mode="r") as io:
        published_sessions = json.load(fp=io)
    all_processed_uuids = get_all_processed_uuids(
        processed_path=processed_path, cache_file_path=log_dir_path / "all_processed_uuids.json"
    )
    raw_folders = get_raw_folders(raw_dir_path)

    jobs = []
    for experiment_type in EXPERIMENT_TYPES:
        session_metadata = load_dict_from_file(processed_path / "metadata" / f"{experiment_type}-session-metadata.yaml")
        for session_uuid in session_metadata:
            if session_uuid not in all_processed_uuids:
                continue
            # 17 reinforcement-photometry sessions have no rows in the photometry parquet and no quality metrics.
            if experiment_type == "reinforcement-photometry" and "signal_max" not in session_metadata[session_uuid]:
                continue
            session_id = f"{experiment_type}-{session_uuid}"
            if session_id in published_sessions:
                nwbfile_path = output_dir_path / published_sessions[session_id]["path"]
                published_videos = published_sessions[session_id]["videos"]
            else:
                nwbfile_path = new_sessions_dir_path / f"{session_id}.nwb"
                published_videos = {}
            raw_path = raw_folders.get(session_uuid)
            if raw_path is not None and not has_usable_raw_folder(raw_path):
                raw_path = None
            processed_only = raw_path is None
            jobs.append(
                dict(
                    session_uuid=session_uuid,
                    experiment_type=experiment_type,
                    processed_path=processed_path,
                    raw_path=raw_path,
                    nwbfile_path=nwbfile_path,
                    processed_only=processed_only,
                    published_videos=published_videos,
                    log_file_path=log_dir_path / f"{session_id}.txt",
                )
            )
    return jobs


def dataset_to_nwb(
    *,
    processed_path: Union[str, Path],
    raw_dir_path: Union[str, Path],
    output_dir_path: Union[str, Path],
    new_sessions_dir_path: Union[str, Path],
    log_dir_path: Union[str, Path],
    number_of_jobs: int = 1,
):
    log_dir_path = Path(log_dir_path)
    log_dir_path.mkdir(parents=True, exist_ok=True)
    jobs = get_session_jobs(
        processed_path=Path(processed_path),
        raw_dir_path=Path(raw_dir_path),
        output_dir_path=Path(output_dir_path),
        new_sessions_dir_path=Path(new_sessions_dir_path),
        log_dir_path=log_dir_path,
    )
    with ProcessPoolExecutor(max_workers=number_of_jobs) as executor:
        futures = [executor.submit(_safe_session_to_nwb, **job) for job in jobs]
        for _ in tqdm(as_completed(futures), total=len(futures), desc="Converting sessions"):
            pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--processed-path", required=True, help="The dopamine-reinforces-spontaneous-behavior folder.")
    parser.add_argument("--raw-dir-path", required=True, help="The folder holding the _aggregate_results_* folders.")
    parser.add_argument("--output-dir-path", required=True, help="Local DANDI:000559 folder for published sessions.")
    parser.add_argument("--new-sessions-dir-path", required=True, help="Folder for sessions not yet on DANDI.")
    parser.add_argument("--log-dir-path", required=True, help="Folder for one error log per failed session.")
    parser.add_argument("--number-of-jobs", type=int, default=1)
    arguments = parser.parse_args()
    dataset_to_nwb(
        processed_path=arguments.processed_path,
        raw_dir_path=arguments.raw_dir_path,
        output_dir_path=arguments.output_dir_path,
        new_sessions_dir_path=arguments.new_sessions_dir_path,
        log_dir_path=arguments.log_dir_path,
        number_of_jobs=arguments.number_of_jobs,
    )
