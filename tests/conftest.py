"""Test-harness shim: route the suite to a device/dtype via env vars.

GMM_MI_DEVICE=cpu|cuda, GMM_MI_DTYPE=float64|float32, GMM_MI_REG=<float>,
GMM_MI_EM_CHUNK=<int> (defaults reproduce the original suite: cpu, float64,
module-default reg and chunks).  Wraps gmm_mi_torch.estimate,
gmm_mi_torch.estimate_categorical and gmm_mi_torch.latent_information
before the test module imports them (for latent_information the reg and
chunk values travel in its tc_settings). Only those three entry points are
routed: tests that call estimator internals directly (the guard-path and
unit tests) always run on CPU at float64, whatever the variables say.
"""

import os

import torch
import gmm_mi_torch

_DEVICE = os.environ.get("GMM_MI_DEVICE", "cpu")
_DTYPE = {"float64": torch.float64,
          "float32": torch.float32}[os.environ.get("GMM_MI_DTYPE", "float64")]
_REG = os.environ.get("GMM_MI_REG")
_EM_CHUNK = os.environ.get("GMM_MI_EM_CHUNK")


def _wrap(fn):
    def wrapped(*args, **kwargs):
        kwargs.setdefault("device", _DEVICE)
        kwargs.setdefault("dtype", _DTYPE)
        if _REG is not None:
            kwargs.setdefault("reg_covar", float(_REG))
        if _EM_CHUNK is not None:
            kwargs.setdefault("em_chunk", int(_EM_CHUNK))
        return fn(*args, **kwargs)
    return wrapped


def _wrap_latent(fn):
    def wrapped(*args, **kwargs):
        kwargs.setdefault("device", _DEVICE)
        kwargs.setdefault("dtype", _DTYPE)
        given = kwargs.get("tc_settings")
        if given is None or isinstance(given, dict):
            settings = dict(given or {})
            if _REG is not None:
                settings.setdefault("reg_covar", float(_REG))
            if _EM_CHUNK is not None:
                settings.setdefault("em_chunk", int(_EM_CHUNK))
            if settings:
                kwargs["tc_settings"] = settings
        return fn(*args, **kwargs)
    return wrapped


gmm_mi_torch.estimate = _wrap(gmm_mi_torch.estimate)
gmm_mi_torch.latent_information = _wrap_latent(gmm_mi_torch.latent_information)
gmm_mi_torch.estimate_categorical = _wrap(gmm_mi_torch.estimate_categorical)
