#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Calculation of RDMs from unbalanced datasets, i.e. datasets with different
channels or numbers of measurements per dissimilarity

@author: heiko
"""
from __future__ import annotations
from typing import TYPE_CHECKING, Tuple, Union, List
from collections.abc import Iterable
from copy import deepcopy
import warnings
import numpy as np
from rsatoolbox.rdm.rdms import RDMs
from rsatoolbox.rdm.rdms import concat
from rsatoolbox.util.data_utils import get_unique_inverse
from rsatoolbox.util.matrix import row_col_indicator_rdm
from rsatoolbox.util.build_rdm import _build_rdms
from rsatoolbox.cengine.similarity import calc_one, calc
if TYPE_CHECKING:
    from rsatoolbox.data.base import DatasetBase
    from numpy.typing import NDArray
    SingleOrMultiDataset = Union[DatasetBase, List[DatasetBase]]


def calc_rdm_unbalanced(dataset: SingleOrMultiDataset, method='euclidean',
    descriptor=None, noise=None, cv_descriptor=None, prior_lambda=1,
    prior_weight=0.1, weighting='number', enforce_same=False) ->RDMs:
    """
    calculate a RDM from an input dataset for unbalanced datasets.

    Args:
        dataset (rsatoolbox.data.dataset.DatasetBase):
            The dataset the RDM is computed from
        method (String):
            a description of the dissimilarity measure (e.g. 'Euclidean')
        descriptor (String):
            obs_descriptor used to define the rows/columns of the RDM
        noise (numpy.ndarray):
            dataset.n_channel x dataset.n_channel
            precision matrix used to calculate the RDM
            used only for Mahalanobis and Crossnobis estimators
            defaults to an identity matrix, i.e. euclidean distance

    Returns:
        rsatoolbox.rdm.rdms.RDMs: RDMs object with the one RDM

    """
    if not isinstance(dataset, Iterable):
        dataset = [dataset]
    if descriptor is None:
        patterns = np.arange(len(dataset))
    else:
        patterns = [d.obs_descriptors[descriptor] for d in dataset]
    unique_patterns, pattern_indices = get_unique_inverse(patterns)
    n_pattern = len(unique_patterns)
    rdm = np.zeros((n_pattern, n_pattern))
    weight = np.zeros((n_pattern, n_pattern))
    
    for i in range(n_pattern):
        for j in range(i+1, n_pattern):
            idx_i = np.where(pattern_indices == i)[0]
            idx_j = np.where(pattern_indices == j)[0]
            for ii in idx_i:
                for jj in idx_j:
                    data_i = dataset[ii]
                    data_j = dataset[jj]
                    cv_desc_i = data_i.obs_descriptors[cv_descriptor] if cv_descriptor is not None else None
                    cv_desc_j = data_j.obs_descriptors[cv_descriptor] if cv_descriptor is not None else None
                    val, w = calc_one_similarity(
                        data_i, data_j, cv_desc_i, cv_desc_j,
                        method=method, noise=noise, weighting=weighting,
                        prior_lambda=prior_lambda, prior_weight=prior_weight)
                    rdm[i,j] += val * w
                    weight[i,j] += w
                    rdm[j,i] = rdm[i,j]
                    weight[j,i] = weight[i,j]
    
    # Normalize by weights
    mask = weight > 0
    rdm[mask] = rdm[mask] / weight[mask]
    
    # Create RDMs object
    rdm_obj = RDMs(
        dissimilarities=rdm[np.newaxis, :, :],
        dissimilarity_measure=method,
        descriptors=None,
        rdm_descriptors=None,
        pattern_descriptors={descriptor: unique_patterns} if descriptor is not None else None
    )
    return rdm_obj


def calc_one_similarity(data_i: DatasetBase, data_j: DatasetBase,
                        cv_desc_i: NDArray, cv_desc_j: NDArray,
                        method='euclidean',
                        noise=None, weighting='number',
                        prior_lambda=1, prior_weight=0.1
                        ) -> Tuple[NDArray, NDArray]:
    """
    finds all pairs of vectors to be compared and calculates one distance

    Args:
        data_i (rsatoolbox.data.DatasetBase):
            dataset for condition i
        data_j (rsatoolbox.data.DatasetBase):
            dataset for condition j
        cv_desc_i(numpy.ndarray):
            crossvalidation descriptor for condition i
        cv_desc_j(numpy.ndarray):
            crossvalidation descriptor for condition j
        method (string):
            which dissimilarity to compute
        noise : numpy.ndarray (n_channels x n_channels), optional
            the covariance or precision matrix over channels
            necessary for calculation of mahalanobis distances

    Returns:
        (np.ndarray, np.ndarray) : (value, weight)
            value is the dissimilarity
            weight is the weight of the samples

    """
    if method == 'euclidean':
        method_idx = 1
    elif method == 'correlation':
        method_idx = 2
    elif method in ['mahalanobis', 'crossnobis']:
        method_idx = 3
    elif method in ['poisson', 'poisson_cv']:
        method_idx = 4
    else:
        raise ValueError(f'Unknown method: {method}')
    if weighting == 'equal':
        weight_idx = 0
    else:
        weight_idx = 1
    return calc_one(
        ensure_double(data_i.measurements),
        ensure_double(data_j.measurements),
        cv_desc_i, cv_desc_j,
        data_i.n_obs, data_j.n_obs,
        method_idx, noise=noise,
        prior_lambda=prior_lambda, prior_weight=prior_weight,
        weighting=weight_idx)


def ensure_double(a: NDArray) -> NDArray[np.float64]:
    """If required, will convert the array datatype to Float64

    This ensures compatibility with the underlying c type "double".
    If the array is already compatible, it will pass through.
    If it is an integer, a converted copy will be made.

    Args:
        a (NDArray): Numeric numpy array

    Returns:
        NDArray[np.float64]: The float64 version of the array
    """
    return a.astype(np.float64)
