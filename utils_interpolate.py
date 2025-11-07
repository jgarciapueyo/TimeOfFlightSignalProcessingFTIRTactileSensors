import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import RegularGridInterpolator


def interpolate_tof_data(data, interpolation_multiplier=2, method="cubic", plot=False):
    n_tofs, width_zones, time_bins = data.shape
    x = np.linspace(0, width_zones - 1, width_zones)
    y = np.linspace(0, time_bins - 1, time_bins)
    original_points = (x, y)

    # Define new grid with higher resolution
    new_x = np.linspace(0, width_zones - 1, width_zones * interpolation_multiplier)
    new_y = np.linspace(0, time_bins - 1, time_bins * interpolation_multiplier)
    new_points = np.array(np.meshgrid(new_x, new_y, indexing="xy")).T.reshape(-1, 2)

    # Interpolate for each slice along the first dimension
    interpolated_data = []
    for i in range(n_tofs):
        values = data[i]
        interp = RegularGridInterpolator(original_points, values)
        interpolated_values = interp(new_points)
        interpolated_data.append(
            interpolated_values.reshape(
                (
                    width_zones * interpolation_multiplier,
                    time_bins * interpolation_multiplier,
                )
            )
        )

    interpolated_data = np.array(interpolated_data)

    if plot:
        for i in range(n_tofs):
            plt.subplot(n_tofs, 2, i * 2 + 1)
            plt.imshow(data[i], aspect="auto")
            plt.colorbar()
            plt.subplot(n_tofs, 2, i * 2 + 2)
            plt.imshow(interpolated_data[i], aspect="auto")
            plt.colorbar()
        plt.show()

    return interpolated_data


def interpolate_tof_data_padded(
    data, interpolation_multiplier=2, method="cubic", padding=1, plot=False
):
    n_tofs, width_zones, time_bins = data.shape
    padded_width_zones = width_zones + padding * 2
    x = np.linspace(0, padded_width_zones - 1, padded_width_zones)
    y = np.linspace(0, time_bins - 1, time_bins)
    original_points = (x, y)

    # Define new grid with higher resolution
    new_x = np.linspace(
        0, padded_width_zones - 1, padded_width_zones * interpolation_multiplier
    )
    new_y = np.linspace(0, time_bins - 1, time_bins * interpolation_multiplier)
    new_points = np.array(np.meshgrid(new_x, new_y, indexing="xy")).T.reshape(-1, 2)

    # Interpolate for each slice along the first dimension
    interpolated_data = []
    for i in range(n_tofs):
        values = data[i]
        padded_values = np.pad(
            values, ((padding, padding), (0, 0)), mode="constant", constant_values=0
        )
        interp = RegularGridInterpolator(original_points, padded_values)
        interpolated_values = interp(new_points)
        interpolated_data.append(
            interpolated_values.reshape(
                (
                    padded_width_zones * interpolation_multiplier,
                    time_bins * interpolation_multiplier,
                )
            )
        )

    interpolated_data = np.array(interpolated_data)

    if plot:
        for i in range(n_tofs):
            plt.subplot(n_tofs, 2, i * 2 + 1)
            plt.imshow(data[i], aspect="auto")
            plt.colorbar()
            plt.subplot(n_tofs, 2, i * 2 + 2)
            plt.imshow(interpolated_data[i], aspect="auto")
            plt.colorbar()
        plt.show()

    return interpolated_data
