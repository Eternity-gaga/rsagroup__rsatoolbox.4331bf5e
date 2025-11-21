#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
icon object which can be plotted into an axis
"""

import os
import matplotlib.pyplot as plt
import matplotlib
from matplotlib.offsetbox import OffsetImage, AnnotationBbox, DrawingArea
import numpy as np
import PIL
import PIL.ImageOps
import PIL.ImageFilter
from PIL import UnidentifiedImageError
from rsatoolbox.rdm import RDMs
from rsatoolbox.util.pooling import pool_rdm
if hasattr(matplotlib.colormaps, 'get_cmap'):
    mpl_get_cmap = matplotlib.colormaps.get_cmap
else:
    mpl_get_cmap = matplotlib.cm.get_cmap  # drop:py37


class Icon:
    """
    Icon object, i.e. an object which can be plotted into an axis or as
    an axis label.

    Args:
        image (np.ndarray or PIL.Image or RDMs or Icon)
            the image to use as an icon
            arrays and images should give the image directly
            RDMs takes the average RDM from the object
            If an Icon is passed its image property is used

        string (String)
            string to place on the icon

        color (color definition)
            background / border color
            default: None -> no border or background

        marker (matplotlib markertype)
            sets what kind of symbol to plot

        cmap (color map)
            color map applied to the image

        border_type (String)

            - None : default, puts the color as a background
              where the alpha of the image is not 0

            - 'pad' : pads the image with the border color -> square border

            - 'conv' : extends the area by convolving with a circle

        border_width (integer)
            width of the border

        make_square (bool)
            if set to true the image is first reshaped into a square

        circ_cut (flag)
            sets how the icon is cut into circular shape:

            - None : default, no cutting

            - 'cut' : sets alpha to 0 out of a circular aperture

            - 'cosine' : sets alpha to a raised cosine window

            - a number between 0 and 1 : a tukey window with the flat proportion
              of the aperture given by the number. For 0 this corresponds
              to the cosine window, for 1 it corresponds to 'cut'.

        resolution (one or two numbers):
            sets a resolution for the icon to which the image is resized
            prior to all processing. If only one number is provided,
            the image is resized to a square with that size

        marker_front (bool):
            switches whether the marker is plotted in front or behind the
            image. If True the marker is plotted unfilled in front
            If False the marker is plotted behind the image filled.

            default = True

        font_size (float)
            size of any annotation text

        font_name (str):
            annotation font

        font_color (np.ndarray)
            font color for annotations

    """

    def __init__(
            self, image=None, string=None, color=None, marker=None,
            cmap=None, border_type=None, border_width=2, make_square=False,
            circ_cut=None, resolution=None, marker_front=True,
            markeredgewidth=2, font_size=None, font_name=None,
            font_color=None):
        self.final_image = None
        self.font_size = font_size
        self.font_name = font_name
        self.string = string
        self.font_color = font_color
        self.marker = marker
        self.marker_front = marker_front
        self.markeredgewidth = markeredgewidth
        self._make_square = make_square
        self._border_width = border_width
        self._border_type = border_type
        self._cmap = cmap
        self._color = color
        self._circ_cut = None
        self._resolution = None
        self.image = image
        if resolution is not None:
            self.resolution = resolution
        self.circ_cut = circ_cut

    @property
    def image(self):
        return self._image

    @image.setter
    def image(self, image):
        """ interprets image/converts it into an image"""
        if isinstance(image, Icon):
            self._image = image.image
        elif isinstance(image, RDMs):
            avg_rdm = pool_rdm(image)
            image = avg_rdm.get_matrices()[0]
            self._image = image / np.max(image)
            if self.resolution is None:
                self._resolution = np.array(100)
        elif image is not None:
            self._image = image
        else:
            self._image = None
        self.recompute_final_image()

    @property
    def string(self):
        return self._string

    @string.setter
    def string(self, string):
        if string is None or isinstance(string, str):
            self._string = string
        else:
            raise ValueError("String must be a string")

    @property
    def color(self):
        return self._color

    @color.setter
    def color(self, color):
        self._color = color
        self.recompute_final_image()

    @property
    def cmap(self):
        return self._cmap

    @cmap.setter
    def cmap(self, cmap):
        self._cmap = cmap
        self.recompute_final_image()

    @property
    def make_square(self):
        return self._make_square

    @make_square.setter
    def make_square(self, make_square):
        self._make_square = make_square
        self.recompute_final_image()

    @property
    def border_width(self):
        return self._border_width

    @border_width.setter
    def border_width(self, border_width):
        self._border_width = border_width
        self.recompute_final_image()

    @property
    def border_type(self):
        return self._border_type

    @border_type.setter
    def border_type(self, border_type):
        self._border_type = border_type
        self.recompute_final_image()

    @property
    def resolution(self):
        return self._resolution

    @resolution.setter
    def resolution(self, resolution):
        if resolution is not None:
            self._resolution = np.array(resolution)
        else:
            self._resolution = None
        self.recompute_final_image()

    @property
    def circ_cut(self):
        return self._circ_cut

    @circ_cut.setter
    def circ_cut(self, circ_cut):
        if circ_cut is None:
            self._circ_cut = None
        elif circ_cut == "cut":
            self._circ_cut = 1
        elif circ_cut == "cosine":
            self._circ_cut = 0
        elif 0 <= circ_cut <= 1:
            self._circ_cut = circ_cut
        else:
            raise ValueError("circ_cut must be in [0,1]")
        self.recompute_final_image()

    def recompute_final_image(self):
        """ computes the icon image from the parameters

        This function handles most of the image processing and must be run
        again if any properties are changed. If you use set to change
        properties this is automatically run.
        """
        if self.image is None:
            self.final_image = None
            return

        # Convert numpy array to PIL Image if needed
        if isinstance(self.image, np.ndarray):
            if self.image.ndim == 2:
                if self._cmap is not None:
                    cmap = mpl_get_cmap(self._cmap)
                    norm_image = (self.image - np.min(self.image)) / (np.max(self.image) - np.min(self.image))
                    rgba_image = cmap(norm_image)
                    image = PIL.Image.fromarray((rgba_image * 255).astype(np.uint8))
                else:
                    norm_image = (self.image * 255).astype(np.uint8)
                    image = PIL.Image.fromarray(norm_image)
            elif self.image.ndim == 3:
                image = PIL.Image.fromarray(self.image.astype(np.uint8))
            else:
                raise ValueError("Image array must be 2D or 3D")
        else:
            image = self.image.copy()

        # Apply resolution scaling
        if self.resolution is not None:
            if len(self.resolution) == 1:
                size = (int(self.resolution[0]), int(self.resolution[0]))
            else:
                size = (int(self.resolution[0]), int(self.resolution[1]))
            image = image.resize(size, PIL.Image.Resampling.LANCZOS)

        # Make square if requested
        if self.make_square:
            width, height = image.size
            if width != height:
                size = max(width, height)
                new_image = PIL.Image.new('RGBA', (size, size), (0, 0, 0, 0))
                new_image.paste(image, ((size - width) // 2, (size - height) // 2))
                image = new_image

        # Apply circular cut if specified
        if self._circ_cut is not None:
            width, height = image.size
            mask = PIL.Image.new('L', (width, height), 0)
            draw = PIL.ImageDraw.Draw(mask)
        
            if self._circ_cut == 1:  # Hard cut
                draw.ellipse((0, 0, width, height), fill=255)
                image.putalpha(mask)
            else:  # Tukey window
                # Create distance map
                x = np.linspace(-1, 1, width)
                y = np.linspace(-1, 1, height)
                xx, yy = np.meshgrid(x, y)
                distance = np.sqrt(xx**2 + yy**2)
            
                # Apply window function
                if self._circ_cut == 0:  # Cosine
                    window = 0.5 * (1 + np.cos(np.pi * distance))
                    window[distance > 1] = 0
                else:  # Tukey
                    r = self._circ_cut
                    window = np.ones_like(distance)
                    mask = (distance > r) & (distance <= 1)
                    window[mask] = 0.5 * (1 + np.cos(np.pi * (distance[mask] - r) / (1 - r)))
                    window[distance > 1] = 0
            
                # Apply to alpha channel
                if image.mode != 'RGBA':
                    image = image.convert('RGBA')
                alpha = np.array(image.split()[-1])
                alpha = (alpha * window).astype(np.uint8)
                image.putalpha(PIL.Image.fromarray(alpha))

        # Apply border effects
        if self._color is not None and self._border_type is not None:
            if self._border_type == 'pad':
                # Add padding with border color
                width, height = image.size
                new_size = (width + 2*self._border_width, height + 2*self._border_width)
                new_image = PIL.Image.new('RGBA', new_size, (*self._color[:3], 255))
                new_image.paste(image, (self._border_width, self._border_width), image)
                image = new_image
            elif self._border_type == 'conv':
                # Create border by convolving with circle
                if image.mode != 'RGBA':
                    image = image.convert('RGBA')
                alpha = np.array(image.split()[-1])
                alpha[alpha > 0] = 255  # Binarize alpha
            
                # Create circular kernel
                kernel_size = 2 * self._border_width + 1
                y, x = np.ogrid[-self._border_width:kernel_size-self._border_width, 
                               -self._border_width:kernel_size-self._border_width]
                kernel = (x*x + y*y <= self._border_width**2).astype(np.uint8)
            
                # Apply convolution
                from scipy.ndimage import convolve
                border = convolve(alpha, kernel, mode='constant', cval=0)
                border = (border > 0).astype(np.uint8) * 255
                border[alpha > 0] = 0  # Remove overlap with original image
            
                # Create new image with border
                r, g, b, a = image.split()
                border_image = PIL.Image.new('RGBA', image.size, (*self._color[:3], 0))
                border_image.putalpha(PIL.Image.fromarray(border))
                image = PIL.Image.alpha_composite(border_image, image)
            else:
                # Default border (background)
                if image.mode != 'RGBA':
                    image = image.convert('RGBA')
                background = PIL.Image.new('RGBA', image.size, (*self._color[:3], 255))
                image = PIL.Image.alpha_composite(background, image)

        self.final_image = image

    def plot(self, x, y, ax=None, size=None):
        """ plots the icon into an axis

        Args:
            x (float)
                x-position
            y (float)
                y-position
            ax (matplotlib axis)
                the axis to plot in
            size : float
                size of the icon scaling the image

        """
        if ax is None:
            ax = plt.gca()
        if size is None:
            size = 1
        if self.final_image is not None:
            imagebox = OffsetImage(self.final_image, zoom=size)
            ab = AnnotationBbox(imagebox, (x, y), frameon=False, pad=0)
            ax.add_artist(ab)
            zorder = ab.zorder
        else:
            zorder = 0
        if self.marker:
            if self.final_image is not None:
                markersize = max(self.final_image.size)
            else:
                markersize = 50
            markersize = markersize * size
            if self.marker_front:
                plt.plot(
                    x,
                    y,
                    marker=self.marker,
                    markeredgecolor=self.color,
                    markerfacecolor=(0, 0, 0, 0),
                    markersize=markersize,
                    zorder=zorder + 0.1,
                    markeredgewidth=self.markeredgewidth,
                )
            else:
                plt.plot(
                    x,
                    y,
                    marker=self.marker,
                    markeredgecolor=self.color,
                    markerfacecolor=self.color,
                    markersize=markersize,
                    zorder=zorder - 0.1,
                    markeredgewidth=self.markeredgewidth,
                )
        if self.string is not None:
            ax.annotate(
                self.string,
                (x, y),
                horizontalalignment="center",
                verticalalignment="center",
                zorder=zorder + 0.2,
                fontsize=self.font_size,
                fontname=self.font_name,
                color=self.font_color,
            )

    def _tick_label(
        self,
        x,
        y,
        size,
        ax=None,
        linewidth=None,
        xybox=None,
        xycoords=None,
        box_alignment=None,
        horizontalalignment=None,
        verticalalignment=None,
        rotation=None,
    ):
        """
        uses the icon as a ticklabel at location x

        Args:
            x (float)
                the horizontal position of the tick
            y (float)
                the vertical position of the tick
            size (float)
                scaling the size of the icon
            ax (matplotlib axis)
                the axis to put the label on

        """
        ret_val = {}
        if ax is None:
            ax = plt.gca()
        tickline_color = self.color
        # np.any chokes on str input so need to test for this first
        if not (isinstance(tickline_color, str) or np.any(tickline_color)):
            tickline_color = [0.8, 0.8, 0.8]
        if self.final_image is not None:
            imagebox = OffsetImage(self.final_image, zoom=size, dpi_cor=True)
            ret_val['image'] = AnnotationBbox(
                imagebox,
                (x, y),
                xybox=xybox,
                xycoords=xycoords,
                box_alignment=box_alignment,
                boxcoords="offset points",
                bboxprops={"edgecolor": "none", "facecolor": "none"},
                arrowprops={
                    "linewidth": linewidth,
                    "color": tickline_color,
                    "arrowstyle": "-",
                    "shrinkA": 0,
                    "shrinkB": 1,
                },
                pad=0.0,
                annotation_clip=False,
            )
            zorder = ret_val['image'].zorder
            ax.add_artist(ret_val['image'])
        else:
            zorder = 0
        if self.marker:
            if self.final_image is not None:
                markersize = max(self.final_image.size)
            else:
                markersize = 50
            markersize = markersize * size
            d = DrawingArea(markersize, markersize)
            if self.marker_front:
                zorder_marker = zorder + 0.1
            else:
                zorder_marker = zorder - 0.1
            d.set_zorder(zorder_marker)
            d.set_alpha(0)
            if self.marker_front:
                d.add_artist(
                    plt.Line2D(
                        [markersize / 2],
                        [markersize / 2],
                        marker=self.marker,
                        markeredgecolor=self.color,
                        markerfacecolor=(0, 0, 0, 0),
                        markersize=markersize,
                        markeredgewidth=self.markeredgewidth,
                        transform=d.get_transform(),
                        zorder=zorder_marker,
                    )
                )
            else:
                d.add_artist(
                    plt.Line2D(
                        [markersize / 2],
                        [markersize / 2],
                        marker=self.marker,
                        markeredgecolor=self.color,
                        markerfacecolor=self.color,
                        markersize=markersize,
                        markeredgewidth=self.markeredgewidth,
                        transform=d.get_transform(),
                        zorder=zorder_marker,
                    )
                )
            ret_val['marker'] = AnnotationBbox(
                d,
                (x, y),
                xybox=xybox,
                xycoords=xycoords,
                box_alignment=box_alignment,
                boxcoords="offset points",
                bboxprops={"edgecolor": "none", "facecolor": "none"},
                arrowprops={
                    "linewidth": linewidth,
                    "color": tickline_color,
                    "arrowstyle": "-",
                    "shrinkA": 0,
                    "shrinkB": 1,
                },
                pad=0.0,
                annotation_clip=False,
            )
            ret_val['marker'].set_zorder(zorder_marker)
            ret_val['marker'].set_alpha(0)
            ax.add_artist(ret_val['marker'])
        if self.string is not None:
            ret_val['string'] = ax.annotate(
                    self.string,
                    (x, y),
                    xytext=xybox,
                    xycoords=xycoords,
                    textcoords="offset points",
                    horizontalalignment=horizontalalignment,
                    verticalalignment=verticalalignment,
                    arrowprops={
                        "linewidth": linewidth,
                        "color": tickline_color,
                        "arrowstyle": "-",
                        "shrinkA": 0,
                        "shrinkB": 1,
                        },
                    zorder=zorder + 0.2,
                    fontsize=self.font_size,
                    fontname=self.font_name,
                    color=self.font_color,
                    rotation=rotation,
                    )
        return ret_val

    def x_tick_label(self, x, size, offset, **kwarg):
        """
        uses the icon as a ticklabel at location x

        Args:
            x (float)
                the position of the tick
            size (float)
                scaling the size of the icon
            offset (integer)
                how far the icon should be from the axis in axis units
            ax (matplotlib axis)
                the axis to put the label on

        """
        return self._tick_label(
            x=x,
            y=0,
            size=size,
            xybox=(0, -offset),
            xycoords=("data", "axes fraction"),
            box_alignment=(0.5, 1),
            horizontalalignment="center",
            verticalalignment="bottom",
            rotation=90,
            **kwarg
        )

    def y_tick_label(self, y, size, offset, **kwarg):
        """
        uses the icon as a ticklabel at location x

        Args:
            y (float)
                the position of the tick
            size (float)
                scaling the size of the icon
            offset (integer)
                how far the icon should be from the axis in axis units
            ax (matplotlib axis)
                the axis to put the label on

        """
        return self._tick_label(
            x=0,
            y=y,
            size=size,
            xybox=(-offset, 0),
            xycoords=("axes fraction", "data"),
            box_alignment=(1, 0.5),
            horizontalalignment="right",
            verticalalignment="center",
            rotation=0,
            **kwarg
        )


def icons_from_folder(
    folder,
    resolution=None,
    color=None,
    cmap=None,
    border_type=None,
    border_width=2,
    make_square=False,
    circ_cut=None,
):
    """ generates a dictionary of Icons for all images in a folder

    """
    icons = dict()
    for filename in os.listdir(folder):
        try:
            im = PIL.Image.open(filename)
            icons[filename] = Icon(
                image=im,
                color=color,
                resolution=resolution,
                cmap=cmap,
                border_type=border_type,
                border_width=border_width,
                make_square=make_square,
                circ_cut=circ_cut,
            )
        except (
            FileNotFoundError,
            UnidentifiedImageError,
            IsADirectoryError,
            PermissionError,
        ):
            pass
    return icons
