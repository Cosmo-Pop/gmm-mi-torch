"""gmm-mi-torch: mutual information with bootstrap errorbars from GMMs.

Pure-torch port of GMM-MI (Piras et al. 2023). The entry points live in
`gmm_mi_torch.estimator`, built on `constants`, `precision`, `chunking`,
`gaussian`, `em` and `selection` (design notes in docs/design_notes.md);
`latent_information`, for the latent space of a VAE, lives in
`gmm_mi_torch.latent`, and plotting helpers in `gmm_mi_torch.plotting`.
"""
from .estimator import FittedGMM, estimate, estimate_categorical
from .latent import LatentInformation, latent_information

__version__ = '0.12.0'   # keep in sync with pyproject.toml
__all__ = ['FittedGMM', 'LatentInformation', 'estimate',
           'estimate_categorical', 'latent_information', '__version__']
