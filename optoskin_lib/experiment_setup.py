from typing import Optional, Tuple

import numpy as np
import numpy.typing as npt


class ToFInfo:
    """Represents the information necessary to represent the model of a time-of-flight (ToF) sensor.

    Attributes:
        n_zones: [n_width_zones, n_height_zones] representing the multizone resolution of the ToF
        bin_resolution: representing the resolution (in meters) of the width of each bin of the histogram returned by the ToF
        fov: field-of-view of the ToF
        foi: field-of-illumination of the ToF
    """

    def __init__(
        self, n_zones: Tuple[int, int], bin_resolution: float, fov: float, foi: float
    ):
        """
        Args:
            n_zones: [n_width_zones, n_height_zones] representing the multizone resolution of the ToF
            bin_resolution: representing the resolution (in meters) of the width of each bin of the histogram returned by the ToF
            fov: field-of-view of the ToF
            foi: field-of-illumination of the ToF
        """
        n_zones_temp = np.array(n_zones)
        assert n_zones_temp.shape == (
            2,
        ), "n_zones expected shape to be (2,) but found shape {n_zones_temp.shape}"
        self.n_zones = n_zones
        self.bin_resolution = bin_resolution
        self.fov = fov
        self.foi = foi

    @property
    def width_zones(self) -> int:
        return self.n_zones[0]

    @property
    def height_zones(self) -> int:
        return self.n_zones[1]


class Surface:
    """Represents the shape of the lightguide material used in the Optoskin demo setup.

    Attributes:
        ior: index of refraction of the lightguide material
        width: of the shape (corresponds to the x direction in 3D)
        depth: of the shape (corresponds to the y direction in 3D)
        height: of the shape (corresponds to the z direction in 3D)
    """

    def __init__(
        self, ior: float, width: float, depth: float, height: float, tof_info: ToFInfo, resolution_multiplier: float = 1
    ):
        """
        Args:
            ior: index of refraction of the lightguide material
            width: of the shape (corresponds to the x direction in 3D)
            depth: of the shape (corresponds to the y direction in 3D)
            height: of the shape (corresponds to the z direction in 3D)
        """
        self.ior = ior
        self.width = width
        self.depth = depth
        self.height = height
        self.corrected_bin_resolution = tof_info.bin_resolution / ior
        self.corrected_tof_fov = np.arcsin(np.sin(np.radians(tof_info.fov))/ior)
        self.corrected_tof_foi = np.arcsin(np.sin(np.radians(tof_info.foi))/ior)
        self.resolution_width = int(resolution_multiplier * (width / self.corrected_bin_resolution))
        self.resolution_depth = int(resolution_multiplier * (depth / self.corrected_bin_resolution))

        # print(f"Width: {width}, Depth: {depth}, Height: {height}")
        # print(f"Resolution width: {self.resolution_width}, Resolution depth: {self.resolution_depth}")
        # print(f"Width zones: {tof_info.width_zones}, Height zones: {tof_info.height_zones}")
        # print(f"Bin resolution: {tof_info.bin_resolution}, Corrected bin resolution: {self.corrected_bin_resolution}")
        # print(f"Resolution multiplier: {resolution_multiplier}")


class ToF:
    """Represents the instance of a single ToF sensor in an Optoskin demo setup.

    Attributes:
        info: information about the ToF sensor model
        position: 2D coordinates of the position of the ToF sensor
        target: 2D coordinates of where the ToF sensor is 'looking at'. Needed to compute the 'normal' of the ToF sensor
        look_at_direction: 2D vector representing the 'normal of the ToF sensor
    """

    def __init__(
        self,
        tof_info: ToFInfo,
        position: npt.NDArray[np.float64],
        target: npt.NDArray[np.float64],
        starting_bin: float = 0,
        data: npt.NDArray[np.float64] = None,
    ):
        """
        Args:
            info: information about the ToF sensor model
            position: 2D coordinates of the position of the ToF sensor
            target: 2D coordinates of where the ToF sensor is 'looking at'. Needed to compute the 'normal' of the ToF sensor
        """
        self.info = tof_info

        position_temp = np.array(position)
        assert position_temp.shape == (
            2,
        ), f"position expected to have shape (2,) but has shape {position_temp.shape}"
        self.position = position_temp

        target_temp = np.array(target)
        assert target_temp.shape == (
            2,
        ), f"Point expected to have shape (2,) but has shape {target_temp.shape}"
        self.target = target_temp

        self.look_at_direction = self.target - self.position
        self.look_at_direction = self.look_at_direction / np.linalg.norm(
            self.look_at_direction
        )

        self.starting_bin = starting_bin

        if data is not None:
            assert len(data.shape) == 2, f"[ToF] Data expected to have 2 dimensions but has {len(data.shape)}"
            self.data = data


class ToFData:
    """Represents the data output of a single ToF in the Optoskin demo setup.

    Attributes:
        tof_info: information about the ToF sensor model
        data: 4D general representation of the data output of the ToF sensor with shape [n_snapshots, n_width_zones, n_height_zones, time_bins]
    """

    def __init__(self, data: npt.NDArray[np.float64], tof_info: ToFInfo):
        self.tof_info = tof_info

        # Check that data has the correct shape [n_snapshots, n_width_zones, n_height_zones, n_bins]
        data_dimensions = data.ndim
        assert (
            data_dimensions == 4
        ), f"Expected shape of data to be: [n_snapshots, n_width_zones, n_height_zones, time_bins] but data has {data_dimensions} dimensions."
        assert (
            data.shape[1] == tof_info.width_zones
        ), f"zone_width dimension of data ({data.shape[1]}) is not the same as zone_width dimension of ToF ({tof_info.n_width_zones})."
        assert (
            data.shape[2] == tof_info.height_zones
        ), f"zone_height dimension of data ({data.shape[2]}) is not the same as zone_height dimension of ToF ({tof_info.n_height_zones})."
        self.data = data

    def average_accross_snapshots(self) -> npt.NDArray[np.float64]:
        """Computes the average of the signal accross snapshots.

        Useful to compute an average baseline signal
        """
        return self.data.mean(axis=0)

    @property
    def shape(self):
        return self.data.shape

    @property
    def size(self):
        return self.data.size

    def __getitem__(self, key):
        return self.data[key]

    def __sub__(self, other):
        return self.data - other

    def __add__(self, other):
        return self.data + other
