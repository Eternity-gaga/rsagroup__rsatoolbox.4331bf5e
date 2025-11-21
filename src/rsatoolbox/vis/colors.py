"""
Classic colormap ported from matlab rsatoolbox

@author: iancharest
"""
from __future__ import annotations
import numpy as np
from skimage.color import rgb2hsv, hsv2rgb
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from scipy.interpolate import interp1d


def color_scale(n_cols: int, anchor_cols=None, monitor=False):
    """ linearly interpolates between a set of given
    anchor colours to give n_cols and displays them
    if monitor is set

    Args:
        n_cols (int): number of colors for the colormap
        anchor_cols (numpy.ndarray, optional): what color space to
            interpolate. Defaults to None.
        monitor (boolean, optional): quick visualisation of the
            resulting colormap. Defaults to False.

    Returns:
        numpy.ndarray: n_cols x 3 RGB array.

    """
    if anchor_cols is None:
        # Default colormap if none provided
        anchor_cols = np.array([
            [0, 0, 1],   # Blue
            [0, 1, 1],   # Cyan
            [0.5, 0.5, 0.5],  # Gray
            [1, 0, 0],   # Red
            [1, 1, 0]    # Yellow
        ])
    
    # Create interpolation points along the colormap
    x = np.linspace(0, 1, len(anchor_cols))
    x_new = np.linspace(0, 1, n_cols)
    
    # Interpolate each RGB channel separately
    cols = np.zeros((n_cols, 3))
    for i in range(3):
        interp_func = interp1d(x, anchor_cols[:, i], kind='linear')
        cols[:, i] = interp_func(x_new)
    
    # Clip values to ensure they're within [0, 1] range
    cols = np.clip(cols, 0, 1)
    
    if monitor:
        # Display the colormap
        plt.figure(figsize=(8, 2))
        plt.imshow(cols[np.newaxis, :, :], aspect='auto')
        plt.axis('off')
        plt.title('Color Scale Preview')
        plt.show()
    
    return cols


def rdm_colormap_classic(n_cols: int = 256, monitor: bool = False):
    """this function provides a convenient colormap for visualizing
    dissimilarity matrices. it goes from blue to yellow and has grey for
    intermediate values.

    Args:
        n_cols (int, optional): precision of the colormap.
        Defaults to 256.

    Returns:
        [matplotlib ListedColormap]: this matplotlib color object can be
        used as a cmap in any plot.

    Example:
        .. code-block:: python

            import numpy as np
            import matplotlib.pyplot as plt
            from rsatoolbox.vis.colors import rdm_colormap_classic
            plt.imshow(np.random.rand(10,10),cmap=rdm_colormap_classic())
            plt.colorbar()
            plt.show()

    (ported from Niko Kriegeskorte's RDMcolormap.m)
    """

    # blue-cyan-gray-red-yellow with increasing V (BCGRYincV)
    anchor_cols = np.array([
        [0, 0, 1],
        [0, 1, 1],
        [.5, .5, .5],
        [1, 0, 0],
        [1, 1, 0],
    ])

    # skimage rgb2hsv is intended for 3d images (RGB)
    # here we add a new axis to our 2d anchorCols to satisfy
    # skimage, and then squeeze
    anchor_cols_hsv = rgb2hsv(anchor_cols[np.newaxis, :]).squeeze()

    inc_v_weight = 1
    anchor_cols_hsv[:, 2] = (1 - inc_v_weight) * anchor_cols_hsv[:, 2] + \
        inc_v_weight * np.linspace(0.5, 1, anchor_cols.shape[0]).T

    # anchorCols = brightness(anchorCols)
    anchor_cols = hsv2rgb(anchor_cols_hsv[np.newaxis, :]).squeeze()

    cols = color_scale(n_cols, anchor_cols, monitor)

    cmap = ListedColormap(cols)
    cmap.set_bad('white')

    return cmap
