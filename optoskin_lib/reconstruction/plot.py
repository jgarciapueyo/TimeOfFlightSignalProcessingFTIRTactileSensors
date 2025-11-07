import math
from typing import List, Tuple

import matplotlib.pyplot as plt
import matplotlib.animation as animation
import numpy as np
import numpy.typing as npt

from optoskin_lib.experiment_setup import ToF, ToFInfo, Surface
from optoskin_lib.reconstruction import backprojection


def plot_reconstruction(
    reconstruction: npt.NDArray[np.float64], 
    tof_info: ToFInfo,
    surface: Surface,
    finger_width: float = None, finger_depth: float = None,
    resolution_multiplier: float = 1,
    filename = ""
):
    corrected_bin_resolution = tof_info.bin_resolution / surface.ior
    # Number of pixels in width and depth (just enough resolution according to bin resolution of tof)
    resolution_width = int(resolution_multiplier * (surface.width / corrected_bin_resolution)) 
    resolution_depth = int(resolution_multiplier * (surface.depth / corrected_bin_resolution))
    
    # Create the plot
    fig, ax = plt.subplots(1, 1)
    
    # Add the img
    im = ax.pcolormesh(reconstruction, cmap='viridis')

    if finger_width is not None and finger_depth is not None:
        # Add the circle for finger groundtruth position
        f_x = int(round((finger_width/surface.width)*resolution_width,0))
        f_y = int(round((finger_depth/surface.depth)*resolution_depth,0))
        #circle = plt.Circle((f_x, f_y), radius=int(resolution_x/30), color='red', fill=True)
        circle = plt.Circle((f_x, f_y), radius=1, color='red', fill=True)
        ax.add_patch(circle)

    # Set axis
    ax.set_aspect('equal')
    ax.get_xaxis().set_visible(False)
    ax.get_yaxis().set_visible(False)
    # Set the colorbar
    fig.colorbar(im, ax=ax)
    #plt.show()
    if(filename != ""):
        plt.savefig(filename) 


def reconstruction_animation(
    data: List[Tuple[npt.NDArray[np.float64], ToF]], 
    surface: Surface,
    finger_position: List[Tuple[float]] = None,
    resolution_multiplier: float = 1,
):
    # check that finger position is either None or has the same same dimensions as data
    # TODO:

    min_value, max_value = None, None
    reconstructions = []
    for (touch_data_processed, tof) in data:
        # accumulate over vertical fov
        touch_data_processed = np.mean(touch_data_processed, axis=2)
        min_value_local = np.min(touch_data_processed)
        max_value_local = np.max(touch_data_processed)

        reconstruction = backprojection.backprojection(
            data=touch_data_processed[0],
            tof=tof,
            surface=surface,
            resolution_multiplier=resolution_multiplier
        )
        reconstructions.append(reconstruction)

        if min_value is not None:
            min_value = np.minimum(min_value, min_value_local)
            max_value = np.maximum(max_value, max_value_local)
        else:
            min_value = min_value_local
            max_value = max_value_local
    reconstructions = np.array(reconstructions)
    reconstruction = np.sum(reconstructions, axis=0)

    fig, ax = plt.subplots()

    # Set axis
    ax.set_aspect('equal')
    ax.get_xaxis().set_visible(False)
    ax.get_yaxis().set_visible(False)

    # Add the img
    # im = ax.pcolormesh(reconstruction, cmap='viridis', vmin=min_value, vmax=max_value)
    im = ax.pcolormesh(reconstruction, cmap='viridis', vmin=min_value, vmax=max_value)

    
    # Set the colorbar
    fig.colorbar(im, ax=ax)

    def update(frame):
        reconstructions = []
        for (touch_data_processed, tof) in data:
            # accumulate over vertical fov
            touch_data_processed = np.mean(touch_data_processed, axis=2)
            min_value_local = np.min(touch_data_processed)
            max_value_local = np.max(touch_data_processed)

            reconstruction = backprojection.backprojection(
                data=touch_data_processed[frame],
                tof=tof,
                surface=surface,
                resolution_multiplier=resolution_multiplier
            )
            reconstructions.append(reconstruction)

        reconstructions = np.array(reconstructions)
        reconstruction = np.sum(reconstructions, axis=0)
        im.set_array(reconstruction)
        return im
    
    number_of_snapshots = int(data[0][0].shape[0])
    ani = animation.FuncAnimation(fig, update, interval=1, frames=number_of_snapshots)
    return ani