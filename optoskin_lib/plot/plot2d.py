import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt

from optoskin_lib.experiment_setup import ToFInfo, Surface


def histogram2D(data: npt.NDArray[np.float64], tof_info: ToFInfo, surface: Surface, ticks: npt.NDArray[np.float64] = None):
    """
    Plots a 2D histogram for a single zone measurement for a given number of snapshots. The width of the pixels in the 2D histogram corresponds to real measurement in meters of bin resolution.
        data: of the experiment. Numpy array with shape [n_snapshots, n_bins]
        tof_info: information about the ToF sensor model
        surface: information of surface lightguide material used in the experiment
        ticks: X axis ticks values to describe the distance (n_bins)
    """
    n_snapshots, n_bins = data.shape

    # take into account the index of refraction so that measurements are in real meters
    bin_width = tof_info.bin_resolution / surface.ior

    ax = plt.matshow(data)
    plt.ylabel("snapshot")
    plt.xlabel("bin")
    v2 = plt.twiny()
    v2.set_xlabel("distance")
    v2.set_xlim(0, bin_width * n_bins)
    v2.set_xticks(np.arange(0, bin_width * n_bins, bin_width*4))
    plt.show()


def tactilemap_wofovcorrection(data: npt.NDArray[np.float64], tof_info: ToFInfo, surface: Surface):
    """
    Plots a 2D tactile map for all the width zones (without taking into account the FoV/FoI of the ToF sensor).
        data: of the experiment. Numpy array with shape [n_width_zones, n_bins]
        tof_info: information about the ToF sensor model
        surface: information of surface lightguide material used in the experiment
    """
    n_width_zones, n_bins = data.shape

    # take into account the index of refraction so that measurements are in real meters
    bin_width = tof_info.bin_resolution / surface.ior

    ax = plt.matshow(data)
    plt.ylabel("width_zone")
    plt.xlabel("bin")

    """ 
    # TODO: fix: For now, the distance axis is not working and creates incorrect ticks
    v2 = plt.twiny()
    v2.set_xlabel("distance")
    v2.set_xlim(0, bin_width * n_bins)
    v2.set_xticks(np.arange(0, bin_width * n_bins, bin_width*4))
    """
    plt.show()


def tactilemap_wofovcorrection_animation(data: npt.NDArray[np.float64], tof_info: ToFInfo, surface: Surface):
    raise NotImplementedError  # TODO