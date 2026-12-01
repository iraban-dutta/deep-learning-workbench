from dataclasses import dataclass
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class VAE_Config:
    inp_channels:int=1
    base_channels:int=32
    latent_channels:int=4
    latent_size:int=7       # 28X28 -> 14X14 -> 7X7

class VAE_Residual(nn.Module):
    def __init__(self, groups:int, channels:int):
        super().__init__()
        # channels should be a integer multiple of num_groups
        self.block = nn.Sequential(
            nn.GroupNorm(num_groups=groups, num_channels=channels),
            nn.SiLU(),
            nn.Conv2d(in_channels=channels, out_channels=channels, kernel_size=3, stride=1, padding=1),
            nn.GroupNorm(num_groups=groups, num_channels=channels),
            nn.SiLU(),
            nn.Conv2d(in_channels=channels, out_channels=channels, kernel_size=3, stride=1, padding=1)
        )
    
    def forward(self, x:torch.Tensor)->torch.Tensor:
        return x + self.block(x)

class VAE_Encoder(nn.Module):
    def __init__(self, cfg:VAE_Config):
        super().__init__()
        i_chnl = cfg.inp_channels
        b_chnl = cfg.base_channels
        l_chnl = cfg.latent_channels
        self.block = nn.Sequential(
            # Shape: (B, 1, 28, 28) | Downsample
            nn.Conv2d(in_channels=i_chnl, out_channels=b_chnl, kernel_size=3, stride=2, padding=1),
            # Shape: (B, 32, 14, 14) | Residual
            VAE_Residual(groups=8, channels=b_chnl),
            # Shape: (B, 32, 14, 14) | Downsample
            nn.Conv2d(in_channels=b_chnl, out_channels=(2*b_chnl), kernel_size=3, stride=2, padding=1),
            # Shape: (B, 64, 7, 7) | Residual
            VAE_Residual(groups=8, channels=(2*b_chnl)),
            # Shape: (B, 64, 7, 7) | Downsample
            nn.GroupNorm(num_groups=8, num_channels=(2*b_chnl)),
            nn.SiLU(),
            nn.Conv2d(in_channels=(2*b_chnl), out_channels=(2*l_chnl), kernel_size=1, padding=0) # 1X1 Convolution
            # Shape: (B, (4*2), 7, 7) | Latent Space
        )

    def forward(self, x:torch.Tensor)->torch.Tensor:
        enc_op = self.block(x)
    
        # We predict the log(variance) since we can keep the NN output be unconstrained in the range [-inf, inf]
        # Predicting variance constraints the NN output to be always positive

        # Option1: using torch.split()
        latent_dim_shape = enc_op.shape[1]
        mu, logvar = torch.split(enc_op, split_size_or_sections=latent_dim_shape//2, dim=1)
        # # Option2: using torch.chunk()
        # mu, sigma = torch.chunk(enc_op, chunks=2, dim=1)\

        # Clamp to control over/under flow issues
        logvar = torch.clamp(logvar, min=-10.0, max=2.0)
        return mu, logvar
        
class VAE_Decoder(nn.Module):
    def __init__(self, cfg:VAE_Config):
        super().__init__()
        i_chnl = cfg.inp_channels
        b_chnl = cfg.base_channels
        l_chnl = cfg.latent_channels
        self.block = nn.Sequential(
            # Shape: (B, 4, 7, 7) | Neutral
            nn.Conv2d(in_channels=l_chnl, out_channels=(2*b_chnl), kernel_size=3, stride=1, padding=1),
            # Shape: (B, 64, 7, 7) | Residual
            VAE_Residual(groups=8, channels=(2*b_chnl)),
            # Shape: (B, 64, 7, 7) | Upsample
            nn.ConvTranspose2d(in_channels=(2*b_chnl), out_channels=b_chnl, kernel_size=4, stride=2, padding=1),
            # Shape: (B, 32, 14, 14) | Residual
            VAE_Residual(groups=8, channels=b_chnl),
            # Shape: (B, 32, 14, 14) | Upsample
            nn.ConvTranspose2d(in_channels=b_chnl, out_channels=i_chnl, kernel_size=4, stride=2, padding=1),
            # Shape: (B, 1, 28, 28) | Pixel Space
            nn.Sigmoid()
        )

    def forward(self, x:torch.Tensor)->torch.Tensor:
        return self.block(x)


class VAE(nn.Module):
    def __init__(self, cfg:VAE_Config):
        super().__init__()
        self.enc=VAE_Encoder(cfg)
        self.dec=VAE_Decoder(cfg)

    @staticmethod
    def reparameterize(mu:torch.Tensor, logvar:torch.Tensor)->torch.Tensor:
        # We have the mu(x) and sigma(x) that comes from the encoder --> q(z|x) ~ N(mu(x), sigma(x))
        # We need to sample a latent z from the above normal distribution
        # But a sampler in the network graph is not differentiable and breaks backprop
        # Thus we introduce the stocashticity from a random noise e ~ N(0, I) 
        # Rewrite (or reparameterize) z as: z = mu(x) + sigma(x)*e

        # Get the variance from logvar
        # Case1: Numerically unstable (Avoid)
        # std = torch.exp(logvar)**0.5
        # Case2: Numerically more stable (Preferred)
        std = torch.exp(0.5*logvar)

        z = mu + std*torch.randn_like(std)
        return z

    def forward(self, x:torch.Tensor)->torch.Tensor:

        # Encoder: Get q(z|x) ~ N(mu(x), sigma(x))
        latent_mu, latent_logvar = self.enc(x)
        # Latent z sampled (via Reparameterization)
        latent_z = self.reparameterize(latent_mu, latent_logvar)
        # Reconstruct data using sampled latent z
        recons = self.dec(latent_z)

        return recons, latent_mu, latent_logvar


if __name__=="__main__":

    # Define test inputs
    sample_x = torch.rand(2, 1, 28, 28)
    sample_z = torch.rand(2, 4, 7, 7)

    # Define model
    vae_config = VAE_Config()
    vae_encoder = VAE_Encoder(vae_config)
    vae_decoder = VAE_Decoder(vae_config)
    vae = VAE(vae_config)

    print('Encoder shape pass:')
    print(sample_x.shape)
    test_mu, test_logvar = vae_encoder(sample_x)
    print(test_mu.shape, test_logvar.shape)
    print('-'*50)

    print('Decoder shape pass:')
    print(sample_z.shape)
    print(vae_decoder(sample_z).shape)
    print('-'*50)

    print('VAE shape pass:')
    print(sample_x.shape)
    test_vae_recons, test_vae_mu, test_vae_logvar = vae(sample_x)
    print(test_vae_recons.shape, test_vae_mu.shape, test_vae_logvar.shape)
    print('-'*50)