"""Where the data, checkpoints and SonoBase code live. Set these environment variables before running.

SONOBASE_RESEARCH  folder that holds sonobase/ (the SonoBase code), checkpoints/, downloads/ and work/
                   (default: a folder named sonobase_research next to this repository)
ECHONET_DIR        the EchoNet-Dynamic download (FileList.csv, VolumeTracings.csv, Videos/)
                   (default: SONOBASE_RESEARCH/../datasets/EchoNet-Dynamic)
"""
import os
import pathlib

_REPO = pathlib.Path(__file__).resolve().parents[1]
BASE = pathlib.Path(os.environ.get("SONOBASE_RESEARCH", _REPO.parent / "sonobase_research"))
WORK = BASE / "work"
ECHONET = pathlib.Path(os.environ.get("ECHONET_DIR", BASE.parent / "datasets" / "EchoNet-Dynamic"))
