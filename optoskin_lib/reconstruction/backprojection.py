import math
from typing import Callable

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt

from optoskin_lib.experiment_setup import ToF, Surface


def __no_correction(value: float, distance: float) -> float:
    return value


def backprojection(
        data: npt.NDArray[np.float64], 
        tof: ToF,
        surface: Surface,
        correction_function: Callable[[float, float], float] = None,
        interpolation_multiplier: float = 1,
    ) -> np.array:
    """
    Performs the backprojection algorithm to represent in a 2D slab the finger pressing the sheet
    given the radiance along time.

    Args:
        data: of the experiment. Numpy array with shape [n_snapshots, n_bins]
        tof: position and information of Time-of-Flight sensor
        surface: information of surface used in the experiment
        finger_width: width position of the finger in meters
        finger_depth: depth position of the finger in meters
        origin_tof: coordinates (in meters) of the time-of-flight sensor in the sheet
        target_tof: coordinates (in meters) where the time-of-flight sensor is looking at
    """
    # Size in meters of each pixel in width and depth axes
    width_pixel_size = surface.width / surface.resolution_width
    depth_pixel_size = surface.depth / surface.resolution_depth

    #Corrected fov and foi, taking into account ior
    corrected_tof_fov = np.arcsin(np.sin(np.radians(tof.info.fov))/surface.ior)
    corrected_tof_foi = np.arcsin(np.sin(np.radians(tof.info.foi))/surface.ior)
    corrected_tof_fovfoi = np.min([corrected_tof_fov, corrected_tof_foi])

    # Choose correction function depending on distance. Default is no correction
    correction_function = __no_correction if correction_function is None else correction_function

    img = np.zeros((surface.resolution_depth, surface.resolution_width))

    # print(f"Surface resolution: {surface.resolution_width} x {surface.resolution_depth}")
    # print(f"Surface size: {surface.width} x {surface.depth}")
    # print(f"Pixel size: {width_pixel_size} x {depth_pixel_size}")
    
    # Loop checking all the pixels
    for width_pixel in range(0, surface.resolution_width):
        for depth_pixel in range(0, surface.resolution_depth):
            
            # 1. Identify pixel in meter coordinates
            x_meter = (width_pixel + 0.5) * width_pixel_size  # width in meter of that pixel (corresponding to x dimension in 3D)
            y_meter = (depth_pixel + 0.5) * depth_pixel_size  # depth in meter of that pixel (corresponding to z dimension in 3D)
            point = np.array([x_meter, y_meter])

            # 2. Compute if that pixel point (in meters) is inside or not the fov and foi of the tof
            #    If it is inside, it computes the width zone and the distance from the tof position to the point
            is_inside, zone, distance = select_width_zone(point, tof, corrected_tof_fovfoi)
            if not is_inside:
                continue
            # 3. Compute corresponding bin
            corresponding_bin = int(distance / surface.corrected_bin_resolution)
            """
            if correction_function is not None:
                img[depth_pixel, width_pixel] += correction_function(data[zone, corresponding_bin], corresponding_bin * surface.corrected_bin_resolution)
            else:
                img[depth_pixel, width_pixel] += data[zone, corresponding_bin]
            """
            img[depth_pixel, width_pixel] += correction_function(data[zone, corresponding_bin], corresponding_bin * surface.corrected_bin_resolution)
            # img[depth_pixel, width_pixel] += data[zone, corresponding_bin]
            # img[depth_pixel, width_pixel] = zone+1

    return img


def select_width_zone(point: npt.NDArray[np.float64], tof: ToF, corrected_tof_fovfoi: float):
    # print("point: ", point, "tof: ", tof.position, "tof look_at: ", tof.look_at_direction)
    # assert point.shape == (2,), f"point expected to have shape (2,) but has shape {point.shape}"
    vector_to_point = point - tof.position
    distace_to_point = np.linalg.norm(vector_to_point)
    vector_to_point_normalized = vector_to_point / distace_to_point
    # print("vector_to_point: ", vector_to_point, "distance to point: ", distace_to_point)

    # compute angle between look_at direction and position-point direction
    a = vector_to_point_normalized
    b = tof.look_at_direction
    angle = np.atan2(a[0]*b[1] - a[1]*b[0], a[0]*b[0] + a[1]*b[1])
    # print("angle: ", angle)
    # print()

    # check if angle between vectors is inside the fov/foi (whichever is smaller)
    half = corrected_tof_fovfoi / 2
    if np.abs(angle) > half:
        return False, -1, distace_to_point
    
    # check the zone that corresponds to the vector
    angle_per_zone = corrected_tof_fovfoi / tof.info.width_zones
    # print("angle_per_zone: ", angle_per_zone)
    corrected_angle = angle + half  # this makes the angle be in the positive range (if it is inside the fov/foi)
    zone = math.floor(corrected_angle / angle_per_zone)
    return True, zone, distace_to_point
