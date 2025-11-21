"""Provide access to resource files distributed with rsatoolbox 
"""
from __future__ import annotations
from typing import TYPE_CHECKING
try:
    from importlib.resources import files, as_file
except ImportError:
    from importlib_resources import files, as_file
if TYPE_CHECKING:
    from pathlib import Path


def get_style() ->Path:
    """Returns the location of the mplstyle file for rsatoolbox
    """
    resource = files('rsatoolbox').joinpath('rsatoolbox.mplstyle')
    with as_file(resource) as style_path:
        return style_path
