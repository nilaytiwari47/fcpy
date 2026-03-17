"""Configuration settings for pytest."""

from pathlib import Path

import pytest


def _get_output_path(request) -> Path:
    """Helper to compute your 'output' directory logic."""
    current_path = request.path
    target_path = current_path.parent / "output" / current_path.stem
    target_path.mkdir(parents=True, exist_ok=True)
    return Path(target_path)


@pytest.fixture(scope="module")
def original_datadir(request) -> Path:
    """The source directory for reference/expected files."""
    return _get_output_path(request)


# @pytest.fixture(scope="module")
# def lazy_datadir(request) -> Path:
#     """The directory used to write 'obtained' files during the test."""
#     return _get_output_path(request)
