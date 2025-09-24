# src/models/gp_flow.py
import gpytorch.constraints
import torch
import gpytorch.likelihoods
import gpytorch.means
import gpytorch.kernels
import gpytorch.distributions
import torch.nn as nn
import torch.nn.functional as F
from gpytorch.lazy import NonLazyTensor
import models.neural_flow

class TransportKernel(gpytorch.kernels.Kernel):
    def __init__(self, flow):
        super().__init__()
        self.kernel = gpytorch.kernels.MaternKernel(
            nu = 2.5,
            ard_num_dims = 3,
            active_dims = (0,1,2)
        )
        self.kernel.lengthscale = torch.tensor([1.5, 0.5, 0.5])
    def forward(self, TA1, TA2, **kwargs):
        return self.kernel(TA1, TA2, **kwargs)



class TransportGP(gpytorch.models.ExactGP):
    def __init__(self, flow):
        likelihood = gpytorch.likelihoods.GaussianLikelihood(noise_constraint=gpytorch.constraints.GreaterThan(0.0))
        super().__init__(None, None, likelihood)
        self.flow = flow
        self.mean = gpytorch.means.ConstantMean()
        self.kernel = TransportKernel(self.flow)

    def forward(self, TXY):
        T = TXY[..., 0:1] 
        
        if self.flow is None:
            TA = TXY
        else:
            A = self.flow(TXY)
            TA = torch.cat([T, A], dim=-1)

        mean = self.mean(A)
        kernel = self.kernel(TA)
        return gpytorch.distributions.MultivariateNormal(mean, kernel)
    
