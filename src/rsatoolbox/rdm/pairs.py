"""Functions to select pairs
"""
# pylint: disable=redefined-builtin
from __future__ import annotations
from typing import TYPE_CHECKING
from pandas import DataFrame
import numpy
from scipy.stats import rankdata
if TYPE_CHECKING:
    from rsatoolbox.rdm.rdms import RDMs


def pairs_by_percentile(rdms: RDMs, min: float=0, max: float=100, **kwargs
    ) ->DataFrame:
    """Select pairs within a percentile range.

    Filter pairs first by providing the `with_pattern` argument.

    Args:
        rdms (RDMs): RDMs object
        min (float, optional): Lower percentile bound. Defaults to 0.
        max (float, optional): Upper percentile bound. Defaults to 100.
        kwargs: Pattern Descriptor value to match.

    Returns:
        DataFrame: Wide form DataFrame where each row represents a pair.
    """
    # Get the dissimilarity matrix
    dissimilarities = rdms.get_vectors()
    
    # Calculate percentiles for each dissimilarity value
    ranks = rankdata(dissimilarities, method='average')
    percentiles = (ranks - 1) / (len(ranks) - 1) * 100
    
    # Find indices where percentiles are within the specified range
    mask = (percentiles >= min) & (percentiles <= max)
    
    # Get the pattern pairs
    pattern_pairs = rdms.pattern_pairs
    
    # Create DataFrame with selected pairs and their dissimilarities
    result = DataFrame({
        'pattern_x': pattern_pairs[:, 0],
        'pattern_y': pattern_pairs[:, 1],
        'dissimilarity': dissimilarities,
        'percentile': percentiles
    })
    
    # Apply the percentile filter
    result = result[mask]
    
    # Apply additional filters from kwargs if provided
    if 'with_pattern' in kwargs:
        pattern_value = kwargs['with_pattern']
        pattern_descriptor = kwargs.get('descriptor', 'pattern')
        patterns = rdms.pattern_descriptors[pattern_descriptor]
        result = result[
            (result['pattern_x'] == pattern_value) | 
            (result['pattern_y'] == pattern_value)
        ]
    
    return result
