"""Lineplot of dissimilarity over time

See demo_meg_mne for an example.
"""
# pylint: disable=too-many-statements,unused-argument,too-many-locals
from __future__ import annotations
from typing import TYPE_CHECKING, Tuple, List, Optional, Dict
import matplotlib.pyplot as plt
import numpy as np
if TYPE_CHECKING:
    from rsatoolbox.rdm.rdms import RDMs
    from matplotlib.axes._axes import Axes
    from matplotlib.figure import Figure
    from numpy.typing import NDArray


def plot_timecourse(rdms_data: RDMs, descriptor: str, n_t_display: int=20,
    fig_width: Optional[int]=None, timecourse_plot_rel_height: Optional[int
    ]=None, time_formatted: Optional[List[str]]=None, colored_conditions:
    Optional[list]=None, plot_individual_dissimilarities: Optional[bool]=None
    ) ->Tuple[Figure, List[Axes]]:
    """ plots the RDM movie for a given descriptor

    Args:
        rdms_data (rsatoolbox.rdm.RDMs): rdm movie
        descriptor (str): name of the descriptor that created the rdm movie
        n_t_display (int, optional): number of RDM time points to display. Defaults to 20.
        fig_width (int, optional):  width of the figure (in inches). Defaults to None.
        timecourse_plot_rel_height (int, optional): height of the timecourse plot (relative to
            the rdm movie row).
        time_formatted (List[str], optional): time points formatted as strings.
            Defaults to None (i.e., rdms_data.time_descriptors['time'] is considered to
            be in seconds)
        colored_condiitons (list, optional): vector of pattern condition names to dissimilarities
        according to a categorical model on colored_conditions Defaults to None.
        plot_individual_dissimilarities (bool, optional): whether to plot the individual
            dissimilarities. Defaults to None (i.e., False if colored_conditions is not
            None, True otherwise).

    Returns:
        Tuple[matplotlib.figure.Figure, npt.ArrayLike, collections.defaultdict]:

        Tuple of
            - Handle to created figure
            - Subplot axis handles from plt.subplots.
    """
    # Determine time points to display
    n_time = rdms_data.n_cond
    if n_time > n_t_display:
        step = n_time // n_t_display
        time_indices = np.arange(0, n_time, step)
    else:
        time_indices = np.arange(n_time)
    
    # Get dissimilarity data for selected time points
    dissimilarities = rdms_data.dissimilarities[time_indices, :]
    
    # Get time labels
    if time_formatted is None:
        if 'time' in rdms_data.time_descriptors:
            time_points = rdms_data.time_descriptors['time'][time_indices]
            time_formatted = [f'{t:.2f}s' for t in time_points]
        else:
            time_formatted = [str(i) for i in time_indices]
    
    # Handle color mapping
    plot_individual, color_index = _map_colors(
        colored_conditions, plot_individual_dissimilarities, rdms_data)
    
    # Create figure
    if fig_width is None:
        fig_width = 10
    if timecourse_plot_rel_height is None:
        timecourse_plot_rel_height = 1
    
    fig, ax = plt.subplots(figsize=(fig_width, timecourse_plot_rel_height * 2))
    
    # Plot data
    for label, mask in color_index.items():
        if plot_individual:
            # Plot individual dissimilarities
            for i in np.where(mask)[0]:
                ax.plot(time_formatted, dissimilarities[:, i], 
                       color='gray' if len(color_index) > 1 else 'black',
                       alpha=0.3, linewidth=0.5)
        # Plot mean
        mean_dissim = np.mean(dissimilarities[:, mask], axis=1)
        ax.plot(time_formatted, mean_dissim, label=label, linewidth=2)
    
    # Format plot
    ax.set_xlabel('Time')
    ax.set_ylabel('Dissimilarity')
    ax.set_title(f'Dissimilarity Time Course - {descriptor}')
    if len(color_index) > 1:
        ax.legend()
    
    # Rotate x-axis labels if many time points
    if len(time_formatted) > 10:
        plt.setp(ax.get_xticklabels(), rotation=45, ha='right')
    
    plt.tight_layout()
    return fig, [ax]


def unsquareform(a: NDArray) -> NDArray:
    """Helper function; convert squareform to vector
    """
    return a[np.nonzero(np.triu(a, k=1))]


def _map_colors(
        colored_conditions: Optional[list],
        plot_individual_dissimilarities: Optional[bool],
        rdms: RDMs
    ) -> Tuple[bool, Dict[str, NDArray]]:
    n_dissimilarity_elements = rdms.dissimilarities.shape[1]
    # color mapping from colored conditions
    if colored_conditions is not None:
        if plot_individual_dissimilarities is None:
            plot_individual_dissimilarities = False
        sf_conds = [[{c1, c2} for c1 in colored_conditions] for c2 in colored_conditions]
        pairwise_conds = unsquareform(np.array(sf_conds))
        pairwise_conds_unique = np.unique(pairwise_conds)
        color_index = {}
        for x in pairwise_conds_unique:
            if len(list(x))==2:
                key = f'{list(x)[0]} vs {list(x)[1]}'
            else:
                key = f'{list(x)[0]} vs {list(x)[0]}'
            color_index[key] = pairwise_conds==x
    else:
        color_index = {'': np.array([True]*n_dissimilarity_elements)}
        plot_individual_dissimilarities = True
    return plot_individual_dissimilarities, color_index
