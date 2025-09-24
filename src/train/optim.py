import gpytorch
import torch
from torch.utils.data import TensorDataset, DataLoader
import tqdm


def mle(TXY, Z, gp, batch_size, epochs, cvf, dvf, train_gp):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    gp.to(device)
    gp.train()

    train_dataset = TensorDataset(TXY, Z)
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, drop_last=False
    )

    lr_gp = 0.1 if train_gp else 0.00
    lr_flow = 0.006
    mll = gpytorch.mlls.ExactMarginalLogLikelihood(gp.likelihood, gp)
    optim_flow = torch.optim.Adam(gp.flow.parameters(), lr=lr_flow)
    optim_mean = torch.optim.Adam(gp.mean.parameters(), lr=0)
    optim_kernel = torch.optim.Adam(gp.kernel.kernel.parameters(), lr=lr_gp)
    optim_noise = torch.optim.Adam(gp.likelihood.parameters(), lr=lr_gp)
    scheduler_flow = torch.optim.lr_scheduler.MultiStepLR(optim_flow, milestones=[100], gamma=0.8)

    
    
    with gpytorch.settings.fast_computations(
        log_prob=False, covar_root_decomposition=False, solves=False
    ):
        for epoch in range(epochs):
            avg_ll = 0.0
            minibatch_iter = tqdm.tqdm(train_loader, desc="Minibatch", leave=False)
            for x_batch, y_batch in minibatch_iter:
                optim_flow.zero_grad()
                optim_mean.zero_grad()
                optim_kernel.zero_grad()
                optim_noise.zero_grad()

                x_batch = x_batch.to(device)
                y_batch = y_batch.to(device)

                gp.set_train_data(inputs=x_batch, targets=y_batch, strict=False)
                output = gp(x_batch)
                loss = -mll(output, y_batch)
                loss.backward()

                avg_ll += loss.item() / len(minibatch_iter)

                optim_flow.step()
                optim_mean.step()
                optim_kernel.step()
                optim_noise.step()
                minibatch_iter.set_postfix(loss=loss.item())
            scheduler_flow.step()
            
            #sigma2 = gp.kernel.kernel.outputscale.item()
            #l0 = gp.kernel.kernel.base_kernel.lengthscale[0][0].item()
            #l1 = gp.kernel.kernel.base_kernel.lengthscale[0][1].item()
            #l2 = gp.kernel.kernel.base_kernel.lengthscale[0][2].item()
            #tau2 = gp.likelihood.noise.item()

            if (epoch+1) % 10 == 0 or epoch == epochs - 1 or epoch == 0:
                print(
                    f"Epoch {epoch+1}/{epochs} — "
                    f"rmse: {cvf.RMSE(dvf):.4f} - "
                    f"ll: {avg_ll:.4f} "
                    #f"sigma2: {sigma2:.4f} - "
                    #f"tau2: {tau2:.4f} - "
                    #f"l0: {l0:.4f} - "
                    #f"l1: {l1:.4f} - "
                    #f"l2: {l2:.4f}"
                )


    gp.eval()
    gp.to("cpu")






