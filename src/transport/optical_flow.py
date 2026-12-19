"""Optical flow between neighboring frames, a baseline for the transport GP."""

import torch
from skimage.registration import optical_flow_ilk

from .samples import VelocitySample


class OpticalFlow:
    """Turn a scalar sample into a velocity sample by matching neighboring frames.

    The method is the iterative Lucas-Kanade of scikit-image. Every grid point gets the
    displacement that best matches the window around it to the next frame, and the same
    for the previous frame. Each displacement is divided by the time between the two
    frames, and the velocity is the mean of the two. The first and last frames have only
    one neighbor.

    `radius` is half the width of the window, in the length units of the points. A larger
    window gives a smoother velocity. The scalar must be on a regular grid. After `fit`,
    `velocity` is the estimate at every point of the scalar.
    """

    def __init__(self, scalar, radius):
        if scalar.values.isnan().any():
            raise ValueError("The scalar contains NaN values.")
        if scalar.points.grid is None:
            raise ValueError("The scalar must be on a regular grid to be used as images.")
        if scalar.points.grid[0] < 2:
            raise ValueError("The scalar must have at least two times.")
        self.scalar = scalar
        self.radius = radius

    def fit(self):
        """Match every frame to its neighbors in time."""
        points = self.scalar.points
        n_times = points.grid[0]
        TXY = points.TXY.unflatten(0, points.grid)
        T = TXY[:, 0, 0, 0]
        # The steps keep their signs, since y can run from top to bottom.
        x_step = TXY[0, 0, 1, 1] - TXY[0, 0, 0, 1]
        y_step = TXY[0, 1, 0, 2] - TXY[0, 0, 0, 2]
        radius = max(1, round(self.radius / x_step.abs().item()))

        Z = self.scalar.values
        Z = (Z - Z.mean()) / Z.std()
        images = Z.unflatten(0, points.grid).numpy()

        frames = []
        for frame in range(n_times):
            estimates = []
            for neighbor in (frame - 1, frame + 1):
                if neighbor < 0 or neighbor >= n_times:
                    continue
                # The displacements are in grid points, along the rows and the columns.
                rows, columns = optical_flow_ilk(images[frame], images[neighbor], radius=radius)
                gap = T[neighbor] - T[frame]
                u = torch.from_numpy(columns) * x_step / gap
                v = torch.from_numpy(rows) * y_step / gap
                estimates.append(torch.stack((u, v), dim=-1))
            frames.append(torch.stack(estimates).mean(dim=0))
        UV = torch.stack(frames).flatten(0, 2)
        self.velocity = VelocitySample(points, UV, points.velocity_units)
