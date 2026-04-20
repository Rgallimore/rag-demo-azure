"""
extractors/__init__.py — Public API for the extractors package.

Import SourcePage and dispatch_bytes from here rather than from the
internal modules so that the package's internal structure can change
without affecting callers.
"""

from ._base import SourcePage
from ._dispatch import SUPPORTED_EXTENSIONS, dispatch_bytes

__all__ = ["SourcePage", "dispatch_bytes", "SUPPORTED_EXTENSIONS"]
