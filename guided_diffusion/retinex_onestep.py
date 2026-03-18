# # guided_diffusion/retinex_onestep.py
# from typing import Any, Dict, Tuple

# import torch
# import torch.nn.functional as F

# def rgb_to_luminance(rgb01: torch.Tensor) -> torch.Tensor:
#     """
#     rgb01: (N,3,H,W) in [0,1]
#     return: (N,1,H,W) in [0,1]
#     """
#     r, g, b = rgb01[:, 0:1], rgb01[:, 1:2], rgb01[:, 2:3]
#     y = 0.299 * r + 0.587 * g + 0.114 * b
#     return y

# def apply_luminance_scaling(rgb01: torch.Tensor, y_new: torch.Tensor, eps: float = 1e-3) -> torch.Tensor:
#     """
#     用“按亮度比例缩放 RGB”的方式把新亮度塞回去（保色相的常用 trick）
#     """
#     y_old = rgb_to_luminance(rgb01)
#     scale = y_new / (y_old + eps)
#     rgb_new = (rgb01 * scale).clamp(0.0, 1.0)
#     return rgb_new

# def _box_smooth(x: torch.Tensor, radius: int) -> torch.Tensor:
#     k = 2 * radius + 1
#     return F.avg_pool2d(x, kernel_size=k, stride=1, padding=radius)

# @torch.no_grad()
# def retinex_initial(low_rgb: torch.Tensor) -> Dict[str, Any]:
#     # 先不预计算 FFT，保持最小实现；后面你想加速再做
#     return {}

# @torch.no_grad()
# def retinex_onestep_rgb(
#     x_pre: torch.Tensor,      # (N,3,H,W) in [-1,1]
#     low_rgb: torch.Tensor,    # (N,3,H,W) in [-1,1]
#     hyper: Dict[str, Any],
#     lam: float = 0.2,         # anchor 强度
#     smooth_radius: int = 15,
#     eps: float = 1e-3,
# ) -> Tuple[torch.Tensor, Dict[str, Any]]:
#     # map to [0,1]
#     x01 = ((x_pre + 1.0) * 0.5).clamp(0.0, 1.0)
#     y01 = ((low_rgb + 1.0) * 0.5).clamp(0.0, 1.0)

#     x_lum = rgb_to_luminance(x01).clamp(eps, 1.0)
#     y_lum = rgb_to_luminance(y01).clamp(eps, 1.0)

#     # --- Step A: estimate illumination L from ratio (log-domain + smoothing) ---
#     log_ratio = torch.log(y_lum + eps) - torch.log(x_lum + eps)
#     log_ratio = _box_smooth(log_ratio, smooth_radius)
#     L = torch.exp(log_ratio).clamp(eps, 1.0)

#     # --- Step B: update x_lum with closed-form anchor update ---
#     x_new = (L * y_lum + lam * x_lum) / (L * L + lam)
#     x_new = x_new.clamp(0.0, 1.0)

#     # put luminance back into RGB
#     x01_new = apply_luminance_scaling(x01, x_new, eps=eps)
#     x_pre_new = (x01_new * 2.0 - 1.0).clamp(-1.0, 1.0)

#     hyper = {**hyper, "L": L}
#     return x_pre_new, hyper
import torch
import torch.nn.functional as F

def rgb_to_luminance(rgb01: torch.Tensor) -> torch.Tensor:
    r, g, b = rgb01[:, 0:1], rgb01[:, 1:2], rgb01[:, 2:3]
    return 0.299 * r + 0.587 * g + 0.114 * b

@torch.no_grad()
def retinex_initial(low_rgb: torch.Tensor):
    return {}

def apply_luminance_scaling(rgb01: torch.Tensor, y_new: torch.Tensor, eps: float = 1e-2, gain_max: float = 5.0):
    y_old = rgb_to_luminance(rgb01).clamp(eps, 1.0)
    scale = (y_new / y_old).clamp(0.5, gain_max)
    return (rgb01 * scale).clamp(0.0, 1.0)

def _box_smooth(x: torch.Tensor, radius: int) -> torch.Tensor:
    k = 2 * radius + 1
    x = F.pad(x, (radius, radius, radius, radius), mode="reflect")
    return F.avg_pool2d(x, kernel_size=k, stride=1)

@torch.no_grad()
def retinex_onestep_rgb(
    x_pre: torch.Tensor,      # (N,3,H,W), [-1,1]
    low_rgb: torch.Tensor,    # (N,3,H,W), [-1,1]
    hyper: dict,
    prior_w: float = 0.15,    # 越大越信 diffusion prior
    smooth_radius: int = 7,
    eps: float = 1e-2,
    L_min: float = 0.08,
    gain_max: float = 5.0,
    mix_low: float = 0.9,     # 颜色主要来自 low
):
    x01 = ((x_pre + 1.0) * 0.5).clamp(0.0, 1.0)
    low01 = ((low_rgb + 1.0) * 0.5).clamp(0.0, 1.0)

    x_lum = rgb_to_luminance(x01).clamp(eps, 1.0)
    y_lum = rgb_to_luminance(low01).clamp(eps, 1.0)

    # 先用 low-only illumination 做稳定版本
    log_L_new = _box_smooth(torch.log(y_lum), smooth_radius)
    log_L_new = log_L_new - log_L_new.amax(dim=(-2, -1), keepdim=True)

    # 跨 diffusion step 做一点动量，避免 illumination 抖动
    if "log_L" in hyper:
        log_L = 0.8 * hyper["log_L"] + 0.2 * log_L_new
    else:
        log_L = log_L_new
    hyper["log_L"] = log_L.detach()

    L = torch.exp(log_L).clamp(L_min, 1.0)

    # 纯 Retinex 候选
    x_ret = (y_lum / L).clamp(0.0, 1.0)

    # 用 diffusion prior 做一个温和 anchor
    x_new = ((1.0 - prior_w) * x_ret + prior_w * x_lum).clamp(0.0, 1.0)

    # 颜色/纹理载体主要来自 low，而不是 x_pre
    carrier = mix_low * low01 + (1.0 - mix_low) * x01
    x01_new = apply_luminance_scaling(carrier, x_new, eps=eps, gain_max=gain_max)

    x_pre_new = (x01_new * 2.0 - 1.0).clamp(-1.0, 1.0)
    return x_pre_new, hyper