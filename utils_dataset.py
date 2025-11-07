from typing import Literal

import h5py as h5
import matplotlib.pyplot as plt
import numpy as np


def load_data(folder: str, filename: str) -> h5.File:
    """
    Load an HDF5 file from the specified folder and filename.

    Parameters
    ----------
    folder : str
        The path to the folder containing the HDF5 file.
    filename : str
        The name of the HDF5 file to load.
    
    Returns
    -------
    The opened HDF5 file object.
    """
    file = h5.File(folder + filename, "r")
    return file


def get_list_of_keys(file: h5.File) -> list:
    """
    Get a sorted list of keys from the given HDF5 file.

    Parameters
    ----------
    file : h5.File
        The HDF5 file object from which to retrieve the keys.

    Returns
    -------
    A sorted list of keys from the HDF5 file.
    """
    l = list(file.keys())
    l.sort()
    return l


def get_sensors_and_timestamps(keys: list) -> dict[int, set[int]]:
    """
    Parse the list of keys to extract sensor indices and the corresponding timestamps for each
     of the measurements of each sensor.
    
    Parameters
    ----------
    keys : list
        List of keys from the HDF5 file.

    Returns
    -------
    dict[int, set[int]]
        A dictionary where each key is a sensor index and the value is a set of timestamps
        corresponding to the measurements taken by that sensor.
    """
    sensors = dict()

    splitted = [entry_name.split("_") for entry_name in keys]
    for timestamp, sensor_idx, zone in splitted:
        sensor_idx = int(sensor_idx)
        timestamp = int(timestamp)
        if sensor_idx not in sensors:
            sensors[sensor_idx] = set()
        sensors[sensor_idx].add(timestamp)

    return sensors


def print_sensors_and_timestamps(keys: list) -> None:
    """
    Print the number of timestamps for each sensor based on the provided list of keys.

    Parameters
    ----------
    keys : list
        List of keys from the HDF5 file.
    """
    sensors_and_timestamps = get_sensors_and_timestamps(keys)

    for sensor, timestamps in sensors_and_timestamps.items():
        print(f"Sensor {sensor} has {len(timestamps)} number of timestamps")


def plot_sensors_and_timestamps(sensors_and_timestamps: dict[int, set[int]]):
    """
    Plot the timestamps of measurements for each sensor.
    
    Parameters
    ----------
    sensors_and_timestamps : dict[int, set[int]]
        A dictionary where each key is a sensor index and the value is a set of timestamps
        corresponding to the measurements taken by that sensor. The parameter can be obtained
        using the `get_sensors_and_timestamps` function.
    """
    plt.figure(figsize=(4, 3))
    for sensor_idx, timestamps in sensors_and_timestamps.items():
        n_measurements = len(timestamps)
        plt.scatter(list(timestamps), np.ones(n_measurements) * sensor_idx)
    plt.show()


def verify_data(file: h5.File) -> None:
    """
    Verify the correctness of the data in the HDF5 file by checking that the 
    stored in each group matches the information encoded in the group's key.

    Parameters
    ----------
    file : h5.File
        The HDF5 file object to verify.
    """

    keys = get_list_of_keys(file)

    for key in keys:
        [timestamp, sensor_idx, zone] = key.split("_")
        file_group = file[key]
        ch_num = file_group["ch_num"][()]
        timestamp_group = file_group["timestamp"][()]
        h_number = file_group["h_number"][()]
        arr_rows = file_group["arr_rows"][()]
        arr_cols = file_group["arr_cols"][()]

        assert int(timestamp) == int(timestamp_group), f"Timestamp mismatch in {key}: {timestamp} != {timestamp_group}"
        assert int(sensor_idx) == int(ch_num), f"Sensor index mismatch in {key}: {sensor_idx} != {ch_num}"
        assert int(zone) == int(h_number), f"Zone mismatch in {key}: {zone} != {h_number}"
        print(f"Verified {key}: timestamp={timestamp}, sensor_idx={sensor_idx}, zone={zone} - timestamp_group={timestamp_group}, ch_num={ch_num}, h_number={h_number}, arr_rows={arr_rows}, arr_cols={arr_cols}")


def print_packet_hdf5(file_group: h5.Group) -> None:
    """
    Print the contents of a packet stored in an HDF5 group.

    Parameters
    ----------
    file_group : h5.Group
        The HDF5 group representing the packet to print.
    """
    print("lop:       ", file_group["lop"][()])
    print("signature: ", file_group["signature"][()])
    print("mode:      ", file_group["mode"][()])
    print("error:     ", file_group["error"][()])
    print("ch_num:    ", file_group["ch_num"][()])
    print("timestamp: ", file_group["timestamp"][()])
    print("h_number:  ", file_group["h_number"][()])
    print("arr_rows:  ", file_group["arr_rows"][()])
    print("arr_cols:  ", file_group["arr_cols"][()])
    print("histograms: ", file_group["histograms"][()].shape)


def process_4x4(file: h5.File) -> np.ndarray:
    """
    Process the data from a HDF5 file containing measurements from 6 ToF sensors in 4x4 histogram format.

    Parameters
    ----------
    file : h5.File
        The HDF5 file object containing the measurement data.

    Returns
    -------
    np.ndarray
        A 5D NumPy array with shape (number_of_sensors, minimum_number_of_timestamps_for_all_sensors, 4(rows), 4(columns), 64),
        where number_of_sensors is 6, and minimum_number_of_timestamps_for_all_sensors is the minimum number of timestamps across all sensors.  
    """
    keys = get_list_of_keys(file)
    keys.sort()
    sensors_and_timestamps = get_sensors_and_timestamps(keys)

    number_of_sensors = len(sensors_and_timestamps)  # should be 6 ToF sensors
    assert number_of_sensors == 6, f"Expected 6 sensors, but found {number_of_sensors}"

    # initialize the data array
    # 6 sensors, minimum number of timestamps for all sensors, 4x4 histogram, 64 channels
    # However, because each packet of data contains the data of 4 horizontal zones, we need to initialize only the rows (a single for loop of 4)
    data = []
    for i in range(number_of_sensors):
        data.append([])
        for j in range(4):
            data[i].append([])
    map_sensors = {0: 0, 1: 1, 2: 2, 6: 3, 7: 4, 8: 5}

    #fill the data array
    for key in keys:
        [timestamp, sensor_idx, zone] = key.split("_")
        histograms = file[key]["histograms"][()]
        data[map_sensors[int(sensor_idx)]][int(zone)].append(histograms)

    minimum_number_of_timestamps_for_all_sensors = 10000
    for i, d in enumerate(data):
        for j, d2 in enumerate(d):
            minimum_number_of_timestamps_for_all_sensors = min(minimum_number_of_timestamps_for_all_sensors, len(d2))

    # now, the data is inhomogeneous because of different number of timestamps for each sensor. we will take the minimum number of timestamps for all sensors
    for i in range(number_of_sensors):
        for j in range(4):
            data[i][j] = data[i][j][:minimum_number_of_timestamps_for_all_sensors]

    data_array = np.array(data)  # this will create a 5D array of shape (number_of_sensors, 4(rows), minimum_number_of_timestamps_for_all_sensors, 4(columns), 64)
    data_processed = data_array.swapaxes(1, 2)  # now, the shape is (number_of_sensors, minimum_number_of_timestamps_for_all_sensors, 4(rows), 4(columns), 64)
    return data_processed


def process_1x7(file: h5.File, type : Literal["7x1A", "7x1C", "7x1UZ"]) -> np.ndarray:
    """
    Process the data from a HDF5 file containing measurements from 6 ToF sensors in 1x7 histogram format.

    Parameters
    ----------
    file : h5.File
        The HDF5 file object containing the measurement data.
    type : Literal["7x1A", "7x1C", "7x1UZ"]
        The type of 1x7 measurement format. It can be "7x1A", "7x1C", or "7x1UZ".

    Returns
    -------
    np.ndarray
        A 4D NumPy array with shape (number_of_sensors, minimum_number_of_timestamps_for_all_sensors, 7, 64),
        where number_of_sensors is 6, and minimum_number_of_timestamps_for_all_sensors is the minimum number of timestamps across all sensors.
    """
    # the data of 1x7 mode is encoded as a 3x4 where we need to convert from 3x4 to 1x12 and from those 12 zones:
    # 0, 1, 2 (keep), 3 (remove), 4, 5, 6 (keep), 7 (remove) 8 (keep), 9, 10, 11 (remove)

    keys = get_list_of_keys(file)
    keys.sort()
    sensors_and_timestamps = get_sensors_and_timestamps(keys)

    number_of_sensors = len(sensors_and_timestamps)  # should be 6 ToF sensors
    assert number_of_sensors == 6, f"Expected 6 sensors, but found {number_of_sensors}"

    # initialize the data array
    # 6 sensors, minimum number of timestamps for all sensors, 4x4 histogram, 64 channels
    # However, because each packet of data contains the data of 4 horizontal zones, we need to initialize only the rows (a single for loop of 4)
    data = []
    for i in range(number_of_sensors):
        data.append([])
        for j in range(3):
            data[i].append([])
    map_sensors = {0: 0, 1: 1, 2: 2, 6: 3, 7: 4, 8: 5}

    #fill the data array
    for key in keys:
        [timestamp, sensor_idx, zone] = key.split("_")
        if zone == '10':
            histograms = np.ones((4, 64)) * 5000
        else:
            histograms = file[key]["histograms"][()]
        data[map_sensors[int(sensor_idx)]][int(zone)].append(histograms)

    minimum_number_of_timestamps_for_all_sensors = 10000
    for i, d in enumerate(data):
        for j, d2 in enumerate(d):
            # print(f"Sensor {i}, zone {j}: {len(d2)} timestamps")
            minimum_number_of_timestamps_for_all_sensors = min(minimum_number_of_timestamps_for_all_sensors, len(d2))

    # now, the data is inhomogeneous because of different number of timestamps for each sensor. we will take the minimum number of timestamps for all sensors
    for i in range(number_of_sensors):
        for j in range(3):
            data[i][j] = data[i][j][:minimum_number_of_timestamps_for_all_sensors]

    data_array = np.array(data)  # this will create a 5D array of shape (number_of_sensors, 3(rows), minimum_number_of_timestamps_for_all_sensors, 4(columns), 64)
    data_processed = data_array.swapaxes(1, 2)  # now, the shape is (number_of_sensors, minimum_number_of_timestamps_for_all_sensors, 3(rows), 4(columns), 64)
    if type == "7x1A" or type == "7x1C":
        data_processed = np.delete(data_processed, axis=3, obj=3)  # remove the 4th column because it is all zeros (not used)
    if type == "7x1C":
        data_processed = np.transpose(data_processed, axes=(0, 1, 3, 2, 4))  # for measurements types C, it is transposed (do not know why)
    data_reshaped = data_processed.reshape((number_of_sensors, minimum_number_of_timestamps_for_all_sensors, 9, 64))  # flatten the 3x3 into 9
    data_reshaped = np.delete(data_reshaped, axis=2, obj=[7, 8])  # remove the last two measurements (7 and 8) because they are not used

    return data_reshaped