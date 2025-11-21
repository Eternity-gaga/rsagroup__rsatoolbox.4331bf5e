"""Functions operating on a set of related RDMs objects
"""
from __future__ import annotations
from copy import deepcopy
from typing import TYPE_CHECKING, List, Optional, Tuple
import numpy as np
from numpy import sqrt, nan, inf, ndarray
from scipy.spatial.distance import squareform
import rsatoolbox.rdm.rdms
if TYPE_CHECKING:
    from rsatoolbox.rdm.rdms import RDMs


def from_partials(list_of_rdms: List[RDMs], all_patterns: Optional[List[str
    ]]=None, descriptor: str='conds') ->RDMs:
    """Make larger RDMs with missing values where needed

    Any object-level descriptors will be turned into rdm_descriptors
    if they do not match across objects.

    Args:
        list_of_rdms (list): List of RDMs objects
        all_patterns (list, optional): The full list of pattern
            descriptors. Defaults to None, in which case the full
            list is the union of all input rdms' values for the
            pattern descriptor chosen.
        descriptor (str, optional): The pattern descriptor on the basis
            of which to expand. Defaults to 'conds'.

    Returns:
        RDMs: Object containing all input rdms on the larger scale,
            with missing values where required
    """
    if not list_of_rdms:
        raise ValueError("list_of_rdms cannot be empty")
    
    # Get all patterns if not provided
    if all_patterns is None:
        all_patterns = set()
        for rdm in list_of_rdms:
            if descriptor in rdm.pattern_descriptors:
                all_patterns.update(rdm.pattern_descriptors[descriptor])
        all_patterns = sorted(all_patterns)
    
    n_patterns = len(all_patterns)
    pattern_indices = {p: i for i, p in enumerate(all_patterns)}
    
    # Process each RDM
    expanded_dissimilarities = []
    rdm_descriptors = []
    pattern_descriptors = None
    
    # Check and handle object-level descriptors
    common_descriptors = {}
    if list_of_rdms[0].descriptors:
        common_descriptors = deepcopy(list_of_rdms[0].descriptors)
    
    for rdm in list_of_rdms:
        # Check if object descriptors match
        for key in common_descriptors:
            if key not in rdm.descriptors or rdm.descriptors[key] != common_descriptors[key]:
                # Move to rdm descriptors if not matching
                if key not in rdm.rdm_descriptors:
                    rdm.rdm_descriptors[key] = [rdm.descriptors.get(key)] * rdm.n_rdm
                common_descriptors.pop(key)
    
    for rdm in list_of_rdms:
        # Create new dissimilarity matrix with NaN for missing patterns
        new_diss = np.full((rdm.n_rdm, n_patterns * (n_patterns - 1) // 2), np.nan)
        
        if descriptor in rdm.pattern_descriptors:
            rdm_patterns = rdm.pattern_descriptors[descriptor]
            rdm_indices = [pattern_indices[p] for p in rdm_patterns]
            
            # For each RDM in the RDMs object
            for i_rdm in range(rdm.n_rdm):
                # Get the original dissimilarities
                orig_diss = rdm.dissimilarities[i_rdm]
                orig_matrix = squareform(orig_diss)
                
                # Create new matrix
                new_matrix = np.full((n_patterns, n_patterns), np.nan)
                for i, idx_i in enumerate(rdm_indices):
                    for j, idx_j in enumerate(rdm_indices):
                        if idx_i < idx_j:  # Upper triangle
                            new_matrix[idx_i, idx_j] = orig_matrix[i, j]
                
                # Convert back to vector
                new_diss[i_rdm] = squareform(new_matrix)
        
        expanded_dissimilarities.append(new_diss)
        
        # Collect rdm descriptors
        rdm_descriptors.append(rdm.rdm_descriptors)
        
        # Use the first valid pattern descriptors
        if pattern_descriptors is None and rdm.pattern_descriptors:
            pattern_descriptors = deepcopy(rdm.pattern_descriptors)
            if descriptor in pattern_descriptors:
                pattern_descriptors[descriptor] = all_patterns
    
    # Combine all dissimilarities
    combined_diss = np.concatenate(expanded_dissimilarities, axis=0)
    
    # Combine rdm descriptors
    combined_rdm_desc = {}
    for key in rdm_descriptors[0]:
        combined_rdm_desc[key] = []
        for desc in rdm_descriptors:
            combined_rdm_desc[key].extend(desc[key])
    
    return rsatoolbox.rdm.rdms.RDMs(
        dissimilarities=combined_diss,
        dissimilarity_measure=list_of_rdms[0].dissimilarity_measure,
        descriptors=common_descriptors,
        rdm_descriptors=combined_rdm_desc,
        pattern_descriptors=pattern_descriptors
    )


def rescale(rdms, method: str = 'evidence', threshold=1e-8):
    """Bring RDMs closer together

    Iteratively scales RDMs based on pairs in-common.
    Also adds an RDM descriptor with the weights used.

    Args:
        method (str, optional): One of 'evidence', 'setsize' or
            'simple'. Defaults to 'evidence'.
        threshold (float): Stop iterating when the sum of squares 
            difference between iterations is smaller than this value.
            A smaller value means more iterations, but the algorithm
            may not always converge.

    Returns:
        RDMs: RDMs object with the aligned RDMs
    """
    aligned, weights = _rescale(rdms.dissimilarities, method, threshold)
    rdm_descriptors = deepcopy(rdms.rdm_descriptors)
    if weights is not None:
        rdm_descriptors['rescalingWeights'] = weights
    return rsatoolbox.rdm.rdms.RDMs(
        dissimilarities=aligned,
        dissimilarity_measure=rdms.dissimilarity_measure,
        descriptors=deepcopy(rdms.descriptors),
        rdm_descriptors=rdm_descriptors,
        pattern_descriptors=deepcopy(rdms.pattern_descriptors)
    )


def _mean(vectors: ndarray, weights: ndarray = None) -> ndarray:
    """Weighted mean of RDM vectors, ignores nans

    See :meth:`rsatoolbox.rdm.rdms.RDMs.mean`

    Args:
        vectors (ndarray): dissimilarity vectors of shape (nrdms, nconds)
        weights (ndarray, optional): Same shape as vectors.

    Returns:
        ndarray: Average vector of shape (nconds,)
    """
    if weights is None:
        weights = np.ones(vectors.shape)
        weights[np.isnan(vectors)] = np.nan
    weighted_sum = np.nansum(vectors * weights, axis=0)
    return weighted_sum / np.nansum(weights, axis=0)


def _ss(vectors: ndarray) -> ndarray:
    """Sum of squares on the last dimension

    Args:
        vectors (ndarray): 1- or 2-dimensional data

    Returns:
        ndarray: the sum of squares, with an extra empty dimension
    """
    summed_squares = np.nansum(vectors ** 2, axis=vectors.ndim-1)
    return np.expand_dims(summed_squares, axis=vectors.ndim-1)


def _scale(vectors: ndarray) -> ndarray:
    """Divide by the root sum of squares

    Args:
        vectors (ndarray): 1- or 2-dimensional data

    Returns:
        ndarray: input scaled
    """
    return vectors / sqrt(_ss(vectors))


def _rescale(dissim: ndarray, method: str, threshold=1e-8) -> Tuple[ndarray, ndarray]:
    """Rescale RDM vectors

    See :meth:`rsatoolbox.rdm.combine.rescale`

    Args:
        dissim (ndarray): dissimilarity vectors, shape = (rdms, conds)
        method (str): one of 'evidence', 'setsize' or 'simple'.

    Returns:
        (ndarray, ndarray): Tuple of the aligned dissimilarity vectors
            and the weights used
    """
    n_rdms, n_conds = dissim.shape
    if method == 'evidence':
        weights = (dissim ** 2).clip(0.2 ** 2)
    elif method == 'setsize':
        setsize = np.isfinite(dissim).sum(axis=1)
        weights = np.tile(1 / setsize, [n_conds, 1]).T
    else:
        weights = np.ones(dissim.shape)
    weights[np.isnan(dissim)] = np.nan

    current_estimate = _scale(_mean(dissim))
    prev_estimate = np.full([n_conds, ], -inf)
    while _ss(current_estimate - prev_estimate) > threshold:
        prev_estimate = current_estimate.copy()
        tiled_estimate = np.tile(current_estimate, [n_rdms, 1])
        tiled_estimate[np.isnan(dissim)] = nan
        aligned = _scale(dissim) * sqrt(_ss(tiled_estimate))
        current_estimate = _scale(_mean(aligned, weights))

    return aligned, weights
