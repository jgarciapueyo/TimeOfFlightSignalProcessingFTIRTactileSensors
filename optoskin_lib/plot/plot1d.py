import matplotlib.animation as animation
import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt

from optoskin_lib.experiment_setup import ToFInfo, Surface


def histogram(data: npt.NDArray[np.float64], tof_info: ToFInfo, surface: Surface, color: str, label: str, ticks: npt.NDArray[np.float64] = None, show: bool = True):
    """
    Plots an histogram of a single zone measurement. The width of the bars corresponds to real measurement in meters of bin resolution.
        data: of the experiment. Numpy array with shape [time_bins]
        tof_info: information about the ToF sensor model
        surface: information of surface lightguide material used in the experiment
        color: color of the data in the graph
        label: label of the data in the graph
        ticks: X axis ticks values
        show: true if need to show the plot or false if keep adding information to the plot
    """
    # take into account the index of refraction so that measurements are in real meters
    bin_width = tof_info.bin_resolution / surface.ior

    t = np.arange(0, bin_width*data.size, bin_width)
    plt.yscale("log")
    plt.bar(t, data.T, width=bin_width, align='edge', color=color, label=label, alpha=0.5)
    plt.xlabel('Distance (m)')
    plt.legend()
    
    if ticks:
        plt.xticks(ticks)

    if show:
        plt.show()


def histogram_animation(data: npt.NDArray[np.float64], tof_info: ToFInfo, surface: Surface, color: str, label: str, ticks: npt.NDArray[np.float64] = None) -> animation.FuncAnimation:
    """
    Creates an animation of the histogram of a single zone measurement over snapshots. The width of the bars corresponds to real measurement in meters oof bin resolution.
        data: of the experiment. Numpy array with shape [n_snapshots, time_bins]
        tof_info: information about the ToF sensor model
        surface: information of surface lightguide material used in the experiment
        color: color of the data in the graph
        label: label of the data in the graph
        ticks: X axis ticks values
    """
    # take into account the index of refraction so that measurements are in real meters
    bin_width = tof_info.bin_resolution / surface.ior

    fig, ax = plt.subplots()
    t = np.arange(0, bin_width*data.shape[1], bin_width)

    barcollection = ax.bar(t, data[0].T, width=bin_width, align='edge', color=color, label=label, alpha=0.5, log=True)
    ax.set_ylim(bottom=data.min(), top=data.max())

    def update(frame):
        for i, bar in enumerate(barcollection):
            bar.set_height(data[frame][i])

    ani = animation.FuncAnimation(fig, update, interval=100, frames=int(data.shape[0]))
    return ani
