# -*- coding: utf-8 -*-
"""
Created on Thu Sep 17 17:09:00 2020
"""

import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm
import scipy.spatial.distance as ssd
import scipy.stats as sst
from tqdm import trange

from rsatoolbox.util.inference_util import get_errorbars, all_tests
from rsatoolbox.util.rdm_utils import batch_to_vectors

fs_small, fs, fs_large = 12, 18, 22
fig_width, dpi = 10, 300

# from matplotlib import rc
# rc('font',**{'family':'sans-serif','sans-serif':['Helvetica']})
# rc('font',**{'family':'serif','serif':['Times']})
# rc('text', usetex=True)


def map_model_comparison(result, rdms_data=None, colors=None, alpha=0.01,
    test_type='t-test', test_pair_comparisons=True, bias_correction=True,
    multiple_pair_testing='fdr', test_above_0=True, test_below_noise_ceil=
    True, error_bars='ci99', label_orientation='tangential', fliplr=False,
    verbose=0):
    """ Maps the model RDMs around the data RDM to reveal the pairwise
    similarities among the model-predicted RDMs along with each
    model-predicted RDM's similarity to the data RDM. The model map
    additionally contains inferential information, indicating significant
    differences among models in terms of their ability to explain the data and
    significant deviations of the models from the data (noise floor).
    """
    # Parse input parameters
    n_models = len(result.models)
    names = [m.name for m in result.models]
    
    # Compute RDM distances
    if result.method in ['corr', 'cosine']:
        rdm_dists = np.zeros((n_models + 1, n_models + 1))
        rdm_dists[0, 1:] = result.evaluations[:, 0]
        rdm_dists[1:, 0] = result.evaluations[:, 0]
        
        # Compute model-model distances
        for i in range(n_models):
            for j in range(i+1, n_models):
                dist = np.sqrt(2 - 2 * result.model_comparisons[i, j])
                rdm_dists[i+1, j+1] = dist
                rdm_dists[j+1, i+1] = dist
    
    # Apply bias correction if requested
    if bias_correction:
        correction = _correct_model_dist(rdms_data, result.method)
        rdm_dists[0, 1:] *= correction
        rdm_dists[1:, 0] *= correction
    
    # Perform MDS to get 2D coordinates
    locs2d = custom_MDS(rdm_dists, verbose=verbose)
    
    # Flip left-right if requested
    if fliplr:
        locs2d[:, 0] = -locs2d[:, 0]
    
    # Get error bars
    eb_low_high = get_errorbars(result, error_bars)
    
    # Perform statistical tests
    significant = None
    model_significant = None
    model_below_lower_bound = None
    
    if test_pair_comparisons:
        significant = all_tests(result, test_type, multiple_pair_testing, alpha)
    
    if test_above_0:
        model_significant = np.zeros(n_models, dtype=bool)
        for i in range(n_models):
            p = result.p_values[i]
            model_significant[i] = p < (alpha / n_models)  # Bonferroni correction
    
    if test_below_noise_ceil and hasattr(result, 'noise_ceiling'):
        model_below_lower_bound = np.zeros(n_models, dtype=bool)
        for i in range(n_models):
            p = result.p_values_noise_ceiling[i]
            model_below_lower_bound[i] = p < (alpha / n_models)  # Bonferroni correction
    
    # Get noise halo radius (lower bound of noise ceiling)
    noise_halo_rad = 0
    if hasattr(result, 'noise_ceiling'):
        noise_halo_rad = result.noise_ceiling[0]
        if bias_correction:
            noise_halo_rad *= correction
    
    # Create scale bar information
    scalebar_length = np.median(rdm_dists[0, 1:]) * 0.5
    qnts = np.quantile(rdm_dists[1:, 1:].flatten(), [0.25, 0.75])
    scalebar_descr = 'RDM distance'
    
    # Create the plot
    plt.figure(figsize=(fig_width, fig_width), dpi=dpi)
    plot_model_map(locs2d, significant, model_significant, model_below_lower_bound,
                  eb_low_high, noise_halo_rad, scalebar_length, scalebar_descr, qnts,
                  colors=colors, label_orientation=label_orientation, names=names)
    
    # Add description of analysis parameters
    n_tests = n_models * (n_models - 1) // 2 if test_pair_comparisons else 0
    n_bootstraps = result.n_bootstrap if hasattr(result, 'n_bootstrap') else 0
    cv_method = result.cv_method if hasattr(result, 'cv_method') else None
    
    inference_descr = _get_description(
        test_pair_comparisons, multiple_pair_testing, error_bars,
        test_above_0, test_below_noise_ceil, cv_method, result.method,
        alpha, n_tests, n_models, n_bootstraps)
    
    plt.figtext(0.5, 0.01, inference_descr, ha='center', va='bottom', fontsize=fs_small)
    
    plt.tight_layout()


def plot_model_map(locs2d, significant, model_significant, model_below_lower_bound,
                   eb_low_high, noise_halo_rad, scalebar_length, scalebar_descr, qnts,
                   colors=None, label_orientation='tangential', names=None):
    """ Plots the model map result illustration """
    n_models = locs2d.shape[0] - 1
    # Define the model colors
    colors = _parse_colors(colors, n_models)
    # Draw the map with error bars
    rdm_dot_size = 200  # size of dots representing RDMs [pt]
    noise_halo_col = [0.7, 0.7, 0.7, 1]  # color of the noise halo
    orbit_col = [0.85, 0.85, 0.85, 0.4]   # color of the orbits
    ns_lw = 6  # line width for non-significance cords and rays
    ns_col = [0, 0, 0, 0.15]  # color for non-significance cords and rays

    # prepare axes for map
    l, b, w, h = 0.15, 0.15, 0.85, 0.85
    ax = plt.axes((l, b, w, h))
    r_max = np.max(np.sqrt(np.sum(np.array(locs2d)**2, axis=1)))
    clearance_fac = 1.08  # factor by which the maximum radius is multiplied
    # to determine the inner edge of the model labels...
    rng = r_max * clearance_fac  # ...and minimum extent shown in the axes.
    # plt.axis([-rng, rng, -rng, rng])
    # ensure axes shows the largest orbit completely
    plt.scatter([-rng, 0, rng, 0], [0, rng, 0, -rng], c='none')

    # plot non-significance arches
    if significant is not None:
        for i in range(n_models - 1):
            for j in range(i + 1, n_models):
                if not significant[i, j]:
                    # draw non-significance arch
                    xi, yi = np.array(locs2d[i + 1]).squeeze()
                    xj, yj = np.array(locs2d[j + 1]).squeeze()
                    rad_i, rad_j = np.sqrt(xi**2 + yi**2), np.sqrt(xj**2 + yj**2)
                    angle_i, angle_j = np.arctan2(xi, yi), np.arctan2(xj, yj)
                    angle_diff = angle_j - angle_i  # pos if angle_j is greater
                    if (angle_diff > 0 and abs(angle_diff) <= np.pi) or \
                       (angle_diff <= 0 and abs(angle_diff) > np.pi):
                        # clockwise from i to j is shorter
                        angles = np.linspace(
                            angle_i,
                            angle_i + min(
                                abs(angle_diff),
                                2 * np.pi - abs(angle_diff)),
                            360)
                        radii = np.linspace(rad_i, rad_j, 360)
                    else:
                        # clockwise from j to i is shorter
                        angles = np.linspace(
                            angle_j, angle_j + min(
                                abs(angle_diff),
                                2 * np.pi - abs(angle_diff)),
                            360)
                        radii = np.linspace(rad_j, rad_i, 360)
                    xx, yy = np.sin(angles) * radii, np.cos(angles) * radii
                    plt.plot(xx, yy, color=ns_col, linewidth=ns_lw)

    # plot orbits, relatedness and distinctness tests, error bars, and model
    # labels
    for model_i in range(n_models):
        # orbits
        v = locs2d[model_i + 1]
        rad = np.sqrt(v * v.T)
        orbit = plt.Circle((0, 0), rad, color='none', ec=orbit_col, lw=1, zorder=12)
        ax.add_artist(orbit)
        # plt.plot(v[0, 0], v[0, 1], ms=200, color='r')

        # indicate whether model RDM is significantly related to data RDM
        if model_significant is not None:
            if not model_significant[model_i]:
                x0, y0 = locs2d[model_i + 1, 0], locs2d[model_i + 1, 1]
                x1, y1 = np.array((x0, y0)) / np.sqrt(np.sum(
                    x0**2 + y0**2)) * r_max * clearance_fac * 0.98
                # plot outer non-significance ray
                plt.plot([x0, x1], [y0, y1], color=ns_col, linewidth=ns_lw)

        # indicate whether model RDM is significantly distinct from data RDM
        if model_below_lower_bound is not None:
            if not model_below_lower_bound[model_i]:
                x, y = locs2d[model_i + 1, 0], locs2d[model_i + 1, 1]
                # plot outer non-significance ray
                plt.plot([0, x], [0, y], color=ns_col, linewidth=ns_lw)

        # error bars
        vn = v / rad
        edlx = vn[0, 0] * eb_low_high[:, model_i]
        edly = vn[0, 1] * eb_low_high[:, model_i]
        plt.plot(edlx, edly, color=colors[model_i], zorder=15)

        # model labels
        if names is not None:
            tx = vn[0, 0] * r_max * clearance_fac
            ty = vn[0, 1] * r_max * clearance_fac
            if label_orientation == 'tangential':
                angle_deg = (np.arctan2(vn[0, 1], vn[0, 0]) /
                             np.pi * 180) % 180 - 90  # tangential
                horAlign = 'center'
                verAlign = 'bottom' if ty > 0 else 'top'
            elif label_orientation == 'radial':
                angle_deg = (np.arctan2(vn[0, 1], vn[0, 0]) /
                             np.pi * 180 - 90) % 180 - 90  # radial
                horAlign = 'right' if tx <= 1e-5 else 'left'
                verAlign = 'center'
            plt.text(tx, ty, names[model_i], va=verAlign, ha=horAlign,
                     rotation_mode='anchor', family='sans-serif', size=fs,
                     rotation=angle_deg)

    # plot the data RDM with its noise halo
    noise_halo = plt.Circle((0, 0), noise_halo_rad,
                            color=noise_halo_col, zorder=5)
    ax.add_artist(noise_halo)
    plt.scatter(0, 0, s=rdm_dot_size, c='k', zorder=20)

    # plot the model RDMs
    x, y = np.array(locs2d[1:, 0]).squeeze(), np.array(locs2d[1:, 1]).squeeze()
    plt.scatter(x, y, s=rdm_dot_size, c=colors, zorder=15)

    # add a scalebar
    plt.plot([-rng, -rng + scalebar_length],
             [-rng, -rng], color='k', linewidth=6)
    plt.plot([-rng + scalebar_length * qnts[0], -rng + scalebar_length * qnts[1]], [-rng, -rng],
             color=[0.5, 0.5, 0.5], linewidth=2)
    plt.text(-rng + 0.5 * scalebar_length, -rng * 1.02, scalebar_descr, va='top', ha='center',
             family='sans-serif', size=fs_small)
    plt.axis('equal')
    plt.axis('off')


def _parse_colors(colors, n_models):
    """ parses a color argument into an array of RGB values
    """
    if colors is None:  # no color passed...
        colors = np.array([0, 0.4, 0.9, 1])[None, :]  # use default blue
    elif isinstance(colors, cm.colors.LinearSegmentedColormap):
        cmap = cm.get_cmap(colors)
        colors = cmap(np.linspace(0, 1, 100))[np.newaxis, :, :3].squeeze()
    colors = np.array([np.array(col) for col in colors])
    if colors.ndim == 1:  # one color passed...
        n_col, n_chan = 1, colors.shape[0]
        colors = colors.reshape(n_col, n_chan)
    elif colors.ndim == 2 and colors.shape[0] == 1:
        n_col, n_chan = colors.shape
    else:  # multiple colors passed...
        n_col, n_chan = colors.shape
        if n_col == n_models:  # one color passed for each model...
            cols2 = colors
        else:  # number of colors passed does not match number of models...
            # interpolate colors to define a color for each model
            cols2 = np.empty((n_models, n_chan))
            for c in range(n_chan):
                cols2[:, c] = np.interp(np.arange(n_models),
                                        np.arange(n_col) /
                                        (n_col - 1) * (n_models - 1),
                                        colors[:, c])
        colors = cols2
    # if there is no alpha channel, make opaque
    if colors.shape[1] == 3:
        colors = np.concatenate((colors, np.ones((colors.shape[0], 1))),
                                axis=1)
    if colors.shape[0] == 1:
        colors = np.tile(colors, (n_models, 1))
    return colors


def _get_description(test_pair_comparisons, multiple_pair_testing, error_bars,
                     test_above_0, test_below_noise_ceil,
                     cv_method, method,
                     alpha, n_tests, n_models, n_bootstraps):
    inference_descr = ''
    if test_pair_comparisons:
        inference_descr += 'Model comparisons: two-tailed, '
    if multiple_pair_testing.lower() == 'bonferroni' or \
       multiple_pair_testing.lower() == 'fwer':
        inference_descr += ('p < {:<.5g}'.format(alpha) +
                            ', Bonferroni-corrected for ' +
                            str(n_tests) +
                            ' model-pair comparisons')
    elif multiple_pair_testing.lower() == 'fdr':
        inference_descr += ('FDR q < {:<.5g}'.format(alpha) +
                            ' (' + str(n_tests) +
                            ' model-pair comparisons)')
    else:
        inference_descr = (inference_descr +
                           'p < {:<.5g}'.format(alpha) +
                           ', uncorrected (' + str(n_tests) +
                           ' model-pair comparisons)')
    if cv_method in ['bootstrap_rdm', 'bootstrap_pattern', 'bootstrap_crossval']:
        inference_descr = inference_descr + \
            '\nInference by bootstrap resampling ' + \
            '({:<,.0f}'.format(n_bootstraps) + ' bootstrap samples) of '
    if cv_method == 'bootstrap_rdm':
        inference_descr = inference_descr + 'subjects. '
    elif cv_method == 'bootstrap_pattern':
        inference_descr = inference_descr + 'experimental conditions. '
    elif cv_method in ['bootstrap', 'bootstrap_crossval']:
        inference_descr = inference_descr + \
            'subjects and experimental conditions. '

    # Print description of inferential methods
    inference_descr += '\nError bars indicate the'
    if error_bars[0:2].lower() == 'ci':
        if len(error_bars) == 2:
            CI_percent = 95.0
        else:
            CI_percent = float(error_bars[2:])
        inference_descr += ' ' + str(CI_percent) + '% confidence interval.'
    elif error_bars.lower() == 'sem':
        inference_descr += ' standard error of the mean.'
    if test_above_0 or test_below_noise_ceil:
        inference_descr += '\nOne-sided comparisons of each model performance '
    if test_above_0:
        inference_descr += 'against 0 '
    if test_above_0 and test_below_noise_ceil:
        inference_descr += 'and '
    if test_below_noise_ceil:
        inference_descr += 'against the lower-bound estimate of the noise ceiling '
    if test_above_0 or test_below_noise_ceil:
        inference_descr += ('are Bonferroni-corrected for ' +
                            str(n_models) + ' models.\n')
    inference_descr += 'Inter-RDM distances were measured by the '
    if method == 'corr':
        inference_descr += (
            'Pearson correlation distance '
            + '(proportional to squared Euclidean distance'
            + ' after RDM centering and divisive normalization).')
    elif method == 'cosine':
        inference_descr += (
            'cosine distance '
            + '(proportional to squared Euclidean distance after RDM divisive normalizaton). ')
    else:
        raise Exception('rsatoolbox.vis.map_model_comparison: result.method ' +
                        method + ' not yet handled.')
    inference_descr += 'Inter-RDM distances are mapped as '
    inference_descr += (
        'Euclidean distance '
        + '(proportional to the square root of correlation or cosine distance'
        + ' if RDMs were appropriately normalized).')
    return inference_descr


def custom_MDS(rdm_dists, n_init=100, n_iter=500, verbose=0):
    """ Custom multidimensional scaling

    Performs multidimensional scaling (MDS) using the metric stress cost
    function (sum of squared distance deviations) for the intermodel RDM
    distances while exactly preserving the model-data RDM distances.
    Assumes that the data RDM has index 0 in the passed vectorized matrix of
    RDM distances (second-order distances). The data RDM is placed at the
    origin. The best fitting model is placed straight above it at the exact
    RDM distance. Since the remaining models must be placed at radii exactly
    matching the model-data RDM distances, only the angles are free parameters.
    The remaining model-RDMs are placed in random order. Each is placed
    by line search to minimize the sum of squared deviations from the RDM-
    distance to the already placed models. After this initial round of
    placements, each model (except the best one, which remains in its initial
    position) is re-placed in random order. Models are adjusted until
    convergence in random order. The entire process, including the
    initialization, is repeated n_init times. The best arrangement (the one
    with minimum sum of squared deviations) is returned.

    """
    # Preparations
    n_models = rdm_dists.shape[0] - 1
    best_model_i = np.argmin(rdm_dists[0, 1:])
    other_model_is = [i for i in range(0, n_models) if i != best_model_i]
    print(rdm_dists.shape)
    rdm_dists_vec = ssd.squareform(rdm_dists)
    ssqd_min = np.inf
    two = 2  # minimizes sum(abs(errors)**two)

    # Run repeatedly with random initialization
    if verbose > 0:
        iterator = trange(n_init)
    else:
        iterator = range(n_init)
    for _ in iterator:
        locs2d = np.full((n_models + 1, 2), np.NaN)
        # place data RDM at the origin and the best model straight above it
        locs2d[0] = 0, 0
        # ...and best model straight above it
        locs2d[best_model_i + 1] = 0, rdm_dists[0, best_model_i + 1]
        # Initialize by locally optimal placing of each of the remaining models
        # in random order
        rand_perm_other_model_is = np.random.permutation(other_model_is)
        for model_i in rand_perm_other_model_is:
            locs2d[model_i + 1,
                   :] = place_model(model_i, locs2d, rdm_dists, 1, two)
        # Initialize by placing the remaining models at random angles
        # (This random-angle approach is less reliable than the random-order initialization above.)
        # for model_i in other_model_is:
        #     angle = np.random.rand() * 2 * np.pi
        #     rad = rdm_dists[0, model_i+1]
        #     locs2d[model_i+1, :] = np.sin(angle) * rad, np.cos(angle) * rad

        # Adjust each model (except the best) in random order
        n_scales, n_scales_max = 1, 2
        for iter_i in range(n_iter):
            locs2d_prev = locs2d.copy()
            rand_perm_other_model_is = np.random.permutation(other_model_is)
            for model_i in rand_perm_other_model_is:
                locs2d[model_i + 1,
                       :] = place_model(model_i, locs2d, rdm_dists, n_scales, two)
            if np.max(abs(locs2d_prev - locs2d)) < 1e-8:
                if verbose > 0:
                    print('MDS converged after {:.0f} iterations using {:.0f} scales.'.format(
                        iter_i, n_scales))
                n_scales += 1
                if n_scales > n_scales_max:
                    break
        dists_2d = ssd.pdist(locs2d, metric='euclidean')
        ssqd = np.sum(abs(rdm_dists_vec - dists_2d)**two)
        if ssqd < ssqd_min:
            ssqd_min = ssqd
            # r = np.corrcoef(rdm_dists_vec, dists_2d)[0, 1]
            r_0fixed = np.sum(rdm_dists_vec * dists_2d) \
                / (np.sum(rdm_dists_vec ** 2) + np.sum(dists_2d ** 2))
            locs2d_best = locs2d.copy()
            if verbose > 0:
                print(' SSQD: {:.4f}, corr_0fixed(RDM dist, map dist): {:.4f}'.format(
                    ssqd, r_0fixed))
        if iter_i == n_iter - 1:
            print(' MDS did not converge. Doubling number of iterations.')
            n_iter *= 2
    return np.matrix(locs2d_best)


def place_model(model_i, locs2d, rdm_dists, n_scales=3, two=2):
    """ place a model

    Args:
        model_i : int
            which model to update.
        locs2d : np.array
            The current positions in 2D space.
        rdm_dists : np.array
            The desired distances between models.
        n_scales : int, optional
            How many scales to test at. The default is 3.
        two : TYPE, optional
            Exponent for the error weighting. The default is 2.

    """
    n_angles = 180
    n_models = rdm_dists.shape[0] - 1
    radius = rdm_dists[0, model_i + 1]
    start, stop = 0, 2 * np.pi

    for _ in range(n_scales):
        angles = np.linspace(start, stop, n_angles)
        cand_locs = np.concatenate([np.sin(angles)[:, None], np.cos(angles)[:, None]], axis=1) \
            * radius
        dists_2d = np.sqrt(np.sum(
            (cand_locs.reshape(n_angles, 1, 2) -
             locs2d.reshape(1, n_models + 1, 2)) ** 2,
            axis=2))
        ssqd = np.nansum(abs(
            dists_2d - rdm_dists[model_i + 1, :].reshape(1, n_models + 1)) ** two, axis=1)
        best_angle_i = np.argmin(ssqd)
        start, stop = angles[(best_angle_i + np.array([-1, 1])) % n_angles]
        n_angles = int(n_angles / 3)

    return cand_locs[best_angle_i, :]


def plot_model_map_elastic(locs2d, rdm_dists, names, colors=None):
    """ Plots the models with an indiciation how strongly their distances were
    distorted.
    """
    # parsing input
    n_models = locs2d.shape[0] - 1
    dists_2d_vec = ssd.pdist(locs2d, metric='euclidean')
    dists_2d = ssd.squareform(dists_2d_vec)
    rdm_dists_vec = ssd.squareform(rdm_dists)
    # Define the model colors
    colors = _parse_colors(colors, n_models)
    # distance-distortion plot
    r_max = np.max(np.sqrt(np.sum(np.array(locs2d)**2, axis=1)))
    rng = r_max * 1.2  # ...and minimum extent shown in the axes.
    # plt.axis([-rng, rng, -rng, rng])
    # ensure axes shows the largest orbit completely
    plt.scatter([-rng, 0, rng, 0], [0, rng, 0, -rng], c='none')

    # model labels
    clearance_fac = 1.05  # factor by which the maximum radius is multiplied
    for model_i in range(n_models):
        v = locs2d[model_i + 1]
        rad = np.sqrt(v * v.T)
        vn = v / rad
        tx = vn[0, 0] * r_max * clearance_fac
        ty = vn[0, 1] * r_max * clearance_fac
        angle_deg = (np.arctan2(vn[0, 1], vn[0, 0]) /
                     np.pi * 180) % 180 - 90  # tangential
        horAlign = 'center'
        verAlign = 'bottom' if ty > 0 else 'top'
        plt.text(tx, ty, names[model_i], va=verAlign, ha=horAlign,
                 rotation_mode='anchor', family='sans-serif',
                 size=fs, rotation=angle_deg)

    # plot the data RDM
    rdm_dot_size = 50
    plt.scatter(0, 0, s=rdm_dot_size, c='k', zorder=20)

    # plot the distortion-indicating rubberbands
    stretched_col = np.array([0, 0.5, 1])
    squeezed_col = np.array([0.8, 0, 0])
    correct_col = np.array([0.5, 0.5, 0.5])
    lw_undistorted = 3

    # slackstringplot(rdm_dists)
    for i in range(n_models - 1):
        for j in range(i + 1, n_models):
            distortion = dists_2d[i + 1, j + 1] - rdm_dists[i + 1, j + 1]
            w = abs(distortion) / np.max(abs(dists_2d_vec - rdm_dists_vec))
            if distortion <= 0:
                col = w * squeezed_col + (1 - w) * correct_col
            else:
                col = w * stretched_col + (1 - w) * correct_col
            # if abs(distortion) < 0.1:
            #     col = correct_col
            # else:
            #     col = stretched_col if distortion > 0 else squeezed_col
            lw = lw_undistorted / dists_2d[i +
                                           1, j + 1] * rdm_dists[i + 1, j + 1]
            plt.plot(locs2d[[i + 1, j + 1], 0], locs2d[[i + 1, j + 1], 1],
                     color=col, linewidth=lw, solid_capstyle='round')

    # plot the model RDMs
    x, y = np.array(locs2d[1:, 0]).squeeze(), np.array(locs2d[1:, 1]).squeeze()
    plt.scatter(x, y, s=rdm_dot_size, c=colors, zorder=10)

    plt.title('Rubberband plot of inter-RDM-distance distortions\n' +
              '(thin & blue: stretched, thick & red: squeezed)', fontsize=fs_large)
    plt.axis('equal')
    plt.axis('off')


def show_Shepard_plot(locs2d, rdm_dists, colors=None):
    """ Show shepard plot """
    rdm_dists_vec = ssd.squareform(rdm_dists)
    n_models = locs2d.shape[0] - 1
    dists_2d_vec = ssd.pdist(locs2d, metric='euclidean')
    mx = max(dists_2d_vec)
    # Define the model colors
    colors = _parse_colors(colors, n_models)

    r = np.corrcoef(rdm_dists_vec, dists_2d_vec)[0, 1]
    r_model_data = np.corrcoef(
        rdm_dists_vec[:n_models], dists_2d_vec[:n_models])[0, 1]
    Spearman_r_model_data = sst.spearmanr(rdm_dists_vec[:n_models],
                                          dists_2d_vec[:n_models]).correlation

    # Shepard plot
    plt.figure(figsize=(fig_width, fig_width), dpi=dpi)
    plt.plot((0, mx), (0, mx), color=[0.5, 0.5, 0.5, 0.5])
    plt.plot(rdm_dists_vec, dists_2d_vec, '.', color=[0, 0, 0, 0.8],
             mec=[1, 1, 1], ms=20, label='model-model distances')
    plt.plot(rdm_dists_vec[:n_models], dists_2d_vec[:n_models], '.',
             color=[0.8, 0, 0], mec=[1, 1, 1, 1], ms=20, label='model-data distances')
    plt.title('Shepard plot\n(Pearson r: {:.3f}, Pearson r for model-data dists: {:.1f})'.format(
        r, r_model_data), fontsize=fs_large)
    plt.xlabel('distance between RDMs', fontsize=fs)
    plt.ylabel('2d distance', fontsize=fs)
    plt.xticks(fontsize=fs_small)
    plt.yticks(fontsize=fs_small)
    plt.axis([0, mx, 0, mx])
    plt.gca().set_aspect('equal', adjustable='box')
    plt.legend(fontsize=fs)

    # plot distortion factor range
    approx_frac_of_max = 0.15
    distortion_facs = dists_2d_vec / rdm_dists_vec
    percent_covered = 100
    prop_cut = (1 - percent_covered / 100) / 2
    qnts = np.quantile(distortion_facs, [prop_cut, 1 - prop_cut], axis=0)
    dist_2d_max = np.max(dists_2d_vec)
    scalebar_length = round(approx_frac_of_max * dist_2d_max * 10) / 10
    plt.plot([0, mx], [0, mx * qnts[0]],
             color=[0.5, 0.5, 0.5, 0.2], linewidth=1)
    plt.plot([0, mx], [0, mx * qnts[1]],
             color=[0.5, 0.5, 0.5, 0.2], linewidth=1)
    plt.plot([scalebar_length, scalebar_length], [0, scalebar_length],
             color=[0, 0, 0, 0.7], linewidth=6)
    plt.plot([scalebar_length, scalebar_length],
             [scalebar_length * qnts[0], scalebar_length * qnts[1]],
             color=[0.5, 0.5, 0.5], linewidth=2)
    return r, r_model_data, Spearman_r_model_data


def _correct_model_dist(rdms_data, method='corr'):
    if rdms_data is None:
        print('No data RDMs passed. Omitting noise correction.'
              + ' Data-model RDM distances will be positively biased.')
        return 1
    N = rdms_data.n_rdm
    if method in ['corr', 'cosine']:
        rdms = rdms_data.dissimilarities
        if method == 'corr':
            rdms -= rdms.mean(axis=1, keepdims=True)
        rdms /= np.sqrt(np.einsum('ij,ij->i', rdms, rdms))[:, None]
        mean_rdm = rdms.mean(axis=0, keepdims=True)
        mean_rdm /= np.sqrt(np.sum(mean_rdm**2))
        dist = np.sum((rdms - mean_rdm)**2) / (N-1)
        print(
            '\nFormula-based average distance: {:.4f}'.format(dist))
        correction = 2 / (2 - dist)
    else:
        raise Exception(
            'rsatoolbox.vis.map_model_comparison:'
            + ' RDM comparison method must be "corr" or "cosine" for current implementation.')
    return correction
