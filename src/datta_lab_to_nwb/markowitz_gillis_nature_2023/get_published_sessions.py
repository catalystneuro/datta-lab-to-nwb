"""Record the asset path and video links of every session already published on DANDI:000559.

Writes published_sessions.json, which convert_dataset.py reads to write each re-converted session to its published
path with links to its videos on DANDI. Reads the draft version; requires remfile.
"""

import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import h5py
import remfile
import requests

DANDI_API_URL = "https://api.dandiarchive.org/api"
SESSION_PATH_PATTERN = re.compile(
    r"_ses-((?:reinforcement-photometry|reinforcement|photometry|velocity-modulation)-[0-9a-f-]{36})_[a-z+]+\.nwb$"
)


def get_draft_assets() -> list:
    url = f"{DANDI_API_URL}/dandisets/000559/versions/draft/assets/?page_size=1000"
    assets = []
    while url is not None:
        response = requests.get(url)
        response.raise_for_status()
        page = response.json()
        assets.extend(page["results"])
        url = page["next"]
    return assets


def get_video_links(asset_id: str) -> dict:
    with h5py.File(remfile.File(f"{DANDI_API_URL}/assets/{asset_id}/download/"), "r") as file:
        return {
            name: group["external_file"][0].decode().replace("\\", "/")
            for name, group in file["acquisition"].items()
            if "external_file" in group
        }


def main():
    session_assets = {}
    for asset in get_draft_assets():
        match = SESSION_PATH_PATTERN.search(asset["path"])
        if match is not None:
            session_assets[match.group(1)] = asset
    with ThreadPoolExecutor(max_workers=4) as executor:
        video_links = dict(
            zip(session_assets, executor.map(lambda asset: get_video_links(asset["asset_id"]), session_assets.values()))
        )
    published_sessions = {
        session_id: dict(path=asset["path"], videos=video_links[session_id])
        for session_id, asset in sorted(session_assets.items())
    }
    output_path = Path(__file__).parent / "published_sessions.json"
    with open(file=output_path, mode="w") as io:
        json.dump(obj=published_sessions, fp=io, indent=1)
        io.write("\n")


if __name__ == "__main__":
    main()
