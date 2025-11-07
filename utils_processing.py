import sys
import time
sys.path.insert(0, "../")

import matplotlib.pyplot as plt
import numpy as np

import optoskin_lib
from optoskin_lib.reconstruction import backprojection


def define_sensors(plot=False):
    """
    Define the positions and orientations of the sensors in the setup.
    
    Returns:
        sensors (np.ndarray): An array of shape (num_sensors, 4) where each row contains
                              [x_position, y_position, x_direction, y_direction] of a sensor.
    """
    num_sensors = 6
    sensors = np.zeros((num_sensors, 4))
    sensors[0, :] = [33.5, 0, 0, 1]
    sensors[1, :] = [189, 0, 0, 1]
    sensors[2, :] = [300, 78, -1, 0]
    sensors[3, :] = [0, 222, 1, 0]
    sensors[4, :] = [111, 300, 0, -1]
    sensors[5, :] = [266.5, 300, 0, -1]
    sensors = sensors / 1000  # convert to meters from mm

    if plot:
        fig, axs = plt.subplots(1, 1)
        axs.scatter(sensors[:, 0], sensors[:, 1])
        axs.scatter(
            sensors[:, 0] + sensors[:, 2] * 10, sensors[:, 1] + sensors[:, 3] * 10
        )
        for i in range(sensors.shape[0]):
            axs.annotate(
                str(i),
                (sensors[i, 0] + sensors[i, 2] * 10, sensors[i, 1] + sensors[i, 3] * 10),
                textcoords="offset points",
                xytext=(0, 10),
                ha="center",
            )
        axs.add_patch(plt.Rectangle((0, 0), 0.3, 0.3, fill=False))
        axs.set_aspect("equal", "box")

    return sensors


def define_setup(mode, interpolation_multiplier = 1, reconstruction_multiplier = 2):
    """
    Define the experiment setup including sensors and surface. It also allows for different modes 
    of plotting depending on the interpolation and reconstructions multipliers.

    Parameters:
    -----------
    mode (str): The mode of the setup, either "4x4" or "1x7".
    interpolation_multiplier (int): Multiplier for interpolation of the sensor zones.
    reconstruction_multiplier (int): Multiplier for reconstruction resolution.

    Returns:
    --------
    tofs (list): List of ToF sensor objects.
    surface (Surface): The surface object representing the optical waveguide.
    """
    if mode == "4x4":
        # 1. Define the sensors
        sensors = define_sensors(plot=False)

        # 2. Define the experiment setup
        # 2.1 Define the sensors characteristics (TMF8828)
        tmf882x = optoskin_lib.experiment_setup.ToFInfo(
            n_zones=(4 * interpolation_multiplier, 4), bin_resolution=0.015 / interpolation_multiplier, fov=43, foi=43
        )
        # 2.2 Define the surface (optical waveguide)
        surface = optoskin_lib.experiment_setup.Surface(
            ior=1.4,
            width=0.3,
            depth=0.3,
            height=0.0025,
            tof_info=tmf882x,
            resolution_multiplier=reconstruction_multiplier,
        )
        # 2.3 Define each individual tof sensor
        tofs : list[optoskin_lib.experiment_setup.ToF] = []
        for i in range(sensors.shape[0]):
            tof = optoskin_lib.experiment_setup.ToF(
                tof_info=tmf882x,
                position=sensors[i, :2],
                target=sensors[i, :2] + sensors[i, 2:],
            )
            tofs.append(tof)
        return tofs, surface
    elif mode == "1x7":
        # 1. Define the sensors
        sensors = define_sensors(plot=False)

        # 2. Define the experiment setup
        # 2.1. Define the sensors characteristics (TMF8828)
        tmf882x = optoskin_lib.experiment_setup.ToFInfo(
            n_zones=(7 * interpolation_multiplier, 1), bin_resolution=0.015 / interpolation_multiplier, fov=43, foi=43
        )
        # 2.2. Define the surface (optical waveguide)
        surface = optoskin_lib.experiment_setup.Surface(
            ior=1.4,
            width=0.3,
            depth=0.3,
            height=0.0025,
            tof_info=tmf882x,
            resolution_multiplier=reconstruction_multiplier,
        )
        # 2.3. Define each individual tof sensor
        tofs : list[optoskin_lib.experiment_setup.ToF] = []
        for i in range(sensors.shape[0]):
            tof = optoskin_lib.experiment_setup.ToF(
                tof_info=tmf882x,
                position=sensors[i, :2],
                target=sensors[i, :2] + sensors[i, 2:],
            )
            tofs.append(tof)
        return tofs, surface
    else:
        raise ValueError("Invalid mode. Choose '4x4' or '1x7'.")


def reconstruct(tofs, surface, processed_data, correction_function=None):
    """
    Reconstruct the tactile image using backprojection for each ToF sensor and sum the results.
    
    Parameters:
    -----------
    tofs (list): List of ToF sensor objects.
    surface (Surface): The surface object representing the optical waveguide.
    processed_data (np.ndarray): Processed ToF data for reconstruction.
    correction_function (callable, optional): Function to apply corrections during backprojection.

    Returns:
    --------
    bp_sum (np.ndarray): The summed backprojection result.
    bp_list (list): List of individual backprojection results for each ToF sensor.
    """
    bp_list = []

    # start = time.time()
    for i, tof in enumerate(tofs):
        bp = backprojection.backprojection(
            processed_data[i, :],
            tof=tof,
            surface=surface,
            correction_function=correction_function
        )
        bp_list.append(bp)
    bp_sum = np.array(bp_list)
    bp_sum = np.sum(bp_sum, axis=0)
    # bp_sum = np.max(bp_sum, axis=0)
    # end = time.time()
    # print(f"Reconstruction time: {end - start:.2f} seconds")
    return bp_sum, bp_list


def move_starting_bin(data, starting_bin):
    """
    Move the starting bin of the data for each ToF sensor and zone based on the provided starting_bin array.
    This is needed because each tof sensor has a different starting bin depending on the synchronization it uses
    when acquiring the data.
    
    Parameters:
    -----------
    data (np.ndarray): The original data array of shape (n_tof, n_zones, n_time_bins).
    starting_bin (np.ndarray): An array of shape (n_tof, n_zones) indicating the starting bin for each ToF sensor and zone.

    Returns:
    --------
    data_starting_bin_all (np.ndarray): The modified data array with adjusted starting bins.
    """
    n_tof, n_zones, n_time_bins = data.shape

    assert starting_bin.shape == (n_tof, n_zones), f"starting_bin shape mismatch between data {(n_tof, n_zones)} and starting_bin {starting_bin.shape}"

    data_starting_bin_all = []
    for i in range(n_tof):
        data_starting_bin_tof_sensor = []
        for j in range(n_zones):
            starting_bin_individual = starting_bin[i, j]
            data_starting_bin = data[i, j, starting_bin_individual:starting_bin_individual + 45]
            data_starting_bin_tof_sensor.append(data_starting_bin)
        data_starting_bin_tof_sensor = np.array(data_starting_bin_tof_sensor)
        data_starting_bin_all.append(data_starting_bin_tof_sensor)
    data_starting_bin_all = np.array(data_starting_bin_all)

    return data_starting_bin_all