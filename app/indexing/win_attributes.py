"""Windows file-attribute helpers (e.g., OneDrive cloud-placeholder detection)."""

from __future__ import annotations

import os
import stat
from pathlib import Path

# Windows attributes indicating cloud-backed placeholder files not materialized locally.
_FILE_ATTRIBUTE_OFFLINE = getattr(stat, "FILE_ATTRIBUTE_OFFLINE", 0x1000)
_FILE_ATTRIBUTE_RECALL_ON_OPEN = getattr(stat, "FILE_ATTRIBUTE_RECALL_ON_OPEN", 0x40000)
_FILE_ATTRIBUTE_RECALL_ON_DATA_ACCESS = getattr(
    stat, "FILE_ATTRIBUTE_RECALL_ON_DATA_ACCESS", 0x400000
)
_CLOUD_MASK = (
    _FILE_ATTRIBUTE_OFFLINE
    | _FILE_ATTRIBUTE_RECALL_ON_OPEN
    | _FILE_ATTRIBUTE_RECALL_ON_DATA_ACCESS
)


def is_cloud_placeholder(path: Path) -> bool:
    """Return True if a Windows file is a cloud-only placeholder (avoids triggering downloads)."""
    try:
        st = os.lstat(path)
    except OSError:
        return False
    attrs = getattr(st, "st_file_attributes", 0)
    return bool(attrs & _CLOUD_MASK)
