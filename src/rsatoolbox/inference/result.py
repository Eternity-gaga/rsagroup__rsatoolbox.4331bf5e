#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Result object definition
"""

import numpy as np
import scipy.stats
import rsatoolbox.model
from rsatoolbox.io.hdf5 import read_dict_hdf5, write_dict_hdf5
from rsatoolbox.io.pkl import read_dict_pkl, write_dict_pkl
from rsatoolbox.util.file_io import remove_file
from rsatoolbox.util.inference_util import extract_variances
from rsatoolbox.util.inference_util import all_tests, pair_tests, nc_tests, zero_tests


class Result:
    """ Result class storing results for a set of models with the models,
    the results matrix and the noise ceiling

    Args:
        models(list of rsatoolbox.model.Model):
            the evaluated models
        evaluations(numpy.ndarray):
            evaluations of the models over bootstrap/crossvalidation
            format: bootstrap_samples x models x crossval & others
            such that np.mean(evaluations[i,j]) is a valid evaluation for the
            jth model on the ith bootstrap-sample
        method(String):
            the evaluation method
        cv_method(String):
            crossvalidation specification
        noise_ceiling(numpy.ndarray):
            noise ceiling such that np.mean(noise_ceiling[0]) is the lower
            bound and np.mean(noise_ceiling[1]) is the higher one.

    Attributes:
        as inputs

    """

    def __init__(self, models, evaluations, method, cv_method,
        noise_ceiling, variances=None, dof=1, fitter=None, n_rdm=None,
        n_pattern=None):
        self.models = models
        self.evaluations = evaluations
        self.method = method
        self.cv_method = cv_method
        self.noise_ceiling = noise_ceiling
        self.variances = variances
        self.dof = dof
        self.fitter = fitter
        self.n_rdm = n_rdm
        self.n_pattern = n_pattern

    def __repr__(self):
        return (f"Result(models={len(self.models)}, "
                f"evaluations={self.evaluations.shape}, "
                f"method='{self.method}', "
                f"cv_method='{self.cv_method}')")

    def __str__(self):
        means = self.get_means()
        noise_ceil = self.get_noise_ceil()
        return (f"Result with {len(self.models)} models\n"
                f"Evaluation method: {self.method}\n"
                f"Cross-validation: {self.cv_method}\n"
                f"Model means: {means}\n"
                f"Noise ceiling: {noise_ceil}")

    def summary(self, test_type='t-test'):
        means = self.get_means()
        sem = self.get_sem()
        noise_ceil = self.get_noise_ceil()
        p_pair, p_zero, p_noise = self.test_all(test_type=test_type)
        
        summary_str = (f"Result summary:\n"
                      f"Number of models: {len(self.models)}\n"
                      f"Evaluation method: {self.method}\n"
                      f"Cross-validation: {self.cv_method}\n\n"
                      f"Model means ± SEM:\n")
        
        for i, (mean, err) in enumerate(zip(means, sem)):
            summary_str += f"Model {i}: {mean:.3f} ± {err:.3f}\n"
            
        summary_str += (f"\nNoise ceiling (lower, upper): "
                       f"{noise_ceil[0]:.3f}, {noise_ceil[1]:.3f}\n\n"
                       f"Pairwise p-values:\n{p_pair}\n\n"
                       f"Zero-test p-values:\n{p_zero}\n\n"
                       f"Noise-ceiling test p-values:\n{p_noise}\n")
        
        return summary_str

    def save(self, filename, file_type='hdf5', overwrite=False):
        if overwrite:
            remove_file(filename)
        data_dict = self.to_dict()
        if file_type == 'hdf5':
            write_dict_hdf5(filename, data_dict)
        elif file_type == 'pkl':
            write_dict_pkl(filename, data_dict)
        else:
            raise ValueError('filetype not understood')

    def to_dict(self):
        model_dict = {}
        for i, model in enumerate(self.models):
            model_dict[f'model_{i}'] = model.to_dict()
        result_dict = {
            'models': model_dict,
            'evaluations': self.evaluations,
            'method': self.method,
            'cv_method': self.cv_method,
            'noise_ceiling': self.noise_ceiling,
            'variances': self.variances,
            'dof': self.dof,
            'n_rdm': self.n_rdm,
            'n_pattern': self.n_pattern
        }
        if self.fitter is not None:
            result_dict['fitter'] = self.fitter
        return result_dict

    def test_all(self, test_type='t-test'):
        p_pair = self.test_pairwise(test_type=test_type)
        p_zero = self.test_zero(test_type=test_type)
        p_noise = self.test_noise(test_type=test_type)
        return p_pair, p_zero, p_noise

    def test_pairwise(self, test_type='t-test'):
        return pair_tests(self.evaluations, test_type=test_type)

    def test_zero(self, test_type='t-test'):
        return zero_tests(self.evaluations, test_type=test_type)

    def test_noise(self, test_type='t-test'):
        return nc_tests(self.evaluations, self.noise_ceiling, test_type=test_type)

    def get_means(self):
        return np.mean(self.evaluations, axis=0)

    def get_sem(self):
        return scipy.stats.sem(self.evaluations, axis=0)

    def get_ci(self, ci_percent, test_type='t-test'):
        alpha = 1 - ci_percent / 100
        means = self.get_means()
        if test_type == 't-test':
            ci = scipy.stats.t.interval(1 - alpha, 
                                      len(self.evaluations) - 1, 
                                      loc=means, 
                                      scale=self.get_sem())
        else:
            raise ValueError('Only t-test CI implemented')
        return np.array(ci)

    def get_errorbars(self, eb_type='sem', test_type='t-test'):
        if eb_type == 'sem':
            return self.get_sem()
        elif eb_type == 'ci':
            return self.get_ci(95, test_type=test_type)
        else:
            raise ValueError('eb_type not understood')

    def get_model_var(self):
        return np.var(self.evaluations, axis=0)

    def get_noise_ceil(self):
        return np.mean(self.noise_ceiling, axis=1)


def load_results(filename, file_type=None):
    """ loads a Result object from disc

    Args:
        filename(String): path to the filelocation

    """
    if file_type is None:
        if isinstance(filename, str):
            if filename[-4:] == '.pkl':
                file_type = 'pkl'
            elif filename[-3:] == '.h5' or filename[-4:] == 'hdf5':
                file_type = 'hdf5'
    if file_type == 'hdf5':
        data_dict = read_dict_hdf5(filename)
    elif file_type == 'pkl':
        data_dict = read_dict_pkl(filename)
    else:
        raise ValueError('filetype not understood')
    return result_from_dict(data_dict)


def result_from_dict(result_dict):
    """ recreate Results object from dictionary

    Args:
        result_dict(dict): dictionary to regenerate

    Returns:
        result(Result): the recreated object

    """
    if 'variances' in result_dict.keys():
        variances = result_dict['variances']
    else:
        variances = None
    if 'dof' in result_dict.keys():
        dof = result_dict['dof']
    else:
        dof = None
    evaluations = result_dict['evaluations']
    method = result_dict['method']
    cv_method = result_dict['cv_method']
    noise_ceiling = result_dict['noise_ceiling']
    models = [None] * len(result_dict['models'])
    for i_model in range(len(result_dict['models'])):
        key = 'model_%d' % i_model
        models[i_model] = rsatoolbox.model.model_from_dict(
            result_dict['models'][key])
    n_rdm = result_dict['n_rdm']
    n_pattern = result_dict['n_pattern']
    return Result(models, evaluations, method, cv_method, noise_ceiling,
                  variances=variances, dof=dof, n_rdm=n_rdm, n_pattern=n_pattern)
