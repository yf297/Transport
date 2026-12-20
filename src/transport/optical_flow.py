"""Optical flow between neighboring frames, a baseline for the transport GP."""

import torch
from skimage.registration import optical_flow_tvl1

from .samples import VelocitySample


class OpticalFlow:
    """Turn a scalar sample into a velocity sample by matching pairs of frames.

    The method is TV-L1 from scikit-image, used as in Yanovsky et al. (2023). Every frame
    is matched to the one before it. TV-L1 finds the displacement of the whole frame at
    once, as the one that best balances matching the two frames against being smooth. The
    velocity is the displacement divided by the time between the frames. The first frame
    has none before it, so it gets no estimate.

    `attachment` is the weight of matching the frames, so a smaller value gives a smoother
    velocity. Its effect depends on the grid, since displacements are in grid points. The
    scalar must be on a regular grid. After `fit`, `velocity` is the estimate at every
    point of the scalar from the second frame on.
    """

    def __init__(self, scalar, attachment=15):
        if scalar.values.isnan().any():
            raise ValueError("The scalar contains NaN values.")
        if scalar.points.grid is None:
            raise ValueError("The scalar must be on a regular grid to be used as images.")
        if scalar.points.grid[0] < 2:
            raise ValueError("The scalar must have at least two times.")
        self.scalar = scalar
        self.attachment = attachment

    def fit(self):
        """Match every frame to the one before it."""
        points = self.scalar.points
        n_times = points.grid[0]
        TXY = points.TXY.unflatten(0, points.grid)
        T = TXY[:, 0, 0, 0]
        # The steps keep their signs, since y can run from top to bottom.
        x_step = TXY[0, 0, 1, 1] - TXY[0, 0, 0, 1]
        y_step = TXY[0, 1, 0, 2] - TXY[0, 0, 0, 2]

        Z = self.scalar.values
        # The usual values of `attachment` are meant for images between 0 and 1.
        Z = (Z - Z.min()) / (Z.max() - Z.min())
        images = Z.unflatten(0, points.grid).numpy()

        frames = []
        for frame in range(1, n_times):
            # For each point of this frame, where its value was in the previous frame. The
            # displacements are in grid points, along the rows and the columns.
            rows, columns = optical_flow_tvl1(
                images[frame],
                images[frame - 1],
                attachment=self.attachment,
            )
            # The step is negative, since the displacements lead back in time.
            t_step = T[frame - 1] - T[frame]
            u = torch.from_numpy(columns) * x_step / t_step
            v = torch.from_numpy(rows) * y_step / t_step
            frames.append(torch.stack((u, v), dim=-1))
        UV = torch.stack(frames).flatten(0, 2)
        later_points = points.frames(range(1, n_times))
        self.velocity = VelocitySample(later_points, UV, points.velocity_units)
