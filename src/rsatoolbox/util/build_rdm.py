#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""helper methods to create RDMs at the end of calculations"""

from __future__ import annotations
from typing import TYPE_CHECKING, Optional
from copy import deepcopy
import numpy as np
from rsatoolbox.rdm.rdms import RDMs
from rsatoolbox.data import average_dataset_by

if TYPE_CHECKING:
    from rsatoolbox.data.base import DatasetBase
    from numpy.typing import NDArray


def _build_rdms(utv: NDArray, ds: DatasetBase, method: str, obs_desc_name:
    (str | None), obs_desc_vals: Optional[NDArray]=None, cv: Optional[
    NDArray]=None, noise: Optional[NDArray]=None) ->RDMs:
    """Build RDMs from the given data and parameters
    
    Args:
        utv: The data array from which to compute dissimilarities
        ds: The dataset containing descriptors
        method: The method used to compute dissimilarities
        obs_desc_name: Name of the observation descriptor to use for averaging
        obs_desc_vals: Values of the observation descriptor after averaging
        cv: Cross-validation information (optional)
        noise: Noise information (optional)
    
    Returns:
        RDMs: The constructed representational dissimilarity matrices
    """
    # Handle averaging if it occurred
    if _averaging_occurred(ds, obs_desc_name, obs_desc_vals):
        # Create averaged dataset if averaging occurred
        ds_avg = average_dataset_by(ds, obs_desc_name)
        descriptors = deepcopy(ds_avg.descriptors)
        obs_descriptors = deepcopy(ds_avg.obs_descriptors)
        pattern_descriptors = deepcopy(ds_avg.pattern_descriptors)
    else:
        descriptors = deepcopy(ds.descriptors)
        obs_descriptors = deepcopy(ds.obs_descriptors)
        pattern_descriptors = deepcopy(ds.pattern_descriptors)
    
    # Create the RDMs object
    rdms = RDMs(
        dissimilarities=utv,
        dissimilarity_measure=method,
        descriptors=descriptors,
        rdm_descriptors=obs_descriptors,
        pattern_descriptors=pattern_descriptors
    )
    
    # Add optional parameters if provided
    if cv is not None:
        rdms.rdm_descriptors['cv'] = cv
    if noise is not None:
        rdms.rdm_descriptors['noise'] = noise
    
    return rdms


def _averaging_occurred(
            ds: DatasetBase,
            obs_desc_name: str | None,
            obs_desc_vals: NDArray | None
        ) -> bool:
    if obs_desc_name is None:
        return False
    orig_obs_desc_vals = ds.obs_descriptors[obs_desc_name]
    return len(obs_desc_vals) != len(orig_obs_desc_vals)
