from pathlib import Path
import configparser
import os
from typing import Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIG_FILE = os.environ.get("FLOW_BOOST_CONFIG", str(REPO_ROOT / "config.cfg"))


def load_config(file_path: Optional[str] = None) -> configparser.ConfigParser:
    """Load configuration when available, otherwise return an empty ConfigParser."""
    config = configparser.ConfigParser()
    target = file_path or CONFIG_FILE
    if target and os.path.exists(target):
        config.read(target, encoding="utf8")
    return config


cfg = load_config()