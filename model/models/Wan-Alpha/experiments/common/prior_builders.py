import cv2
import torch
import torch.nn.functional as F


def temporal_average_compress(alpha_frames):
    """
    Match Wan-Alpha's latent temporal layout:
    keep frame 0, then average every following group of 4 frames.
    """
    if alpha_frames.ndim != 3:
        raise ValueError("Expected alpha_frames shaped as (T, H, W).")

    compressed = [alpha_frames[0]]
    for start in range(1, alpha_frames.shape[0], 4):
        group = alpha_frames[start : start + 4]
        if group.numel() == 0:
            continue
        compressed.append(group.mean(dim=0))
    return torch.stack(compressed, dim=0)


def _match_target_time(frames, target_time):
    if frames.shape[0] == target_time:
        return frames
    resized = F.interpolate(
        frames[None, None],
        size=(target_time, frames.shape[1], frames.shape[2]),
        mode="trilinear",
        align_corners=False,
    )
    return resized[0, 0]


def _resize_spatial(frames, target_height, target_width, mode="bilinear"):
    if mode not in {"nearest", "bilinear", "bicubic"}:
        raise ValueError(f"Unsupported resize mode: {mode}")

    kwargs = {}
    if mode in {"bilinear", "bicubic"}:
        kwargs["align_corners"] = False
    resized = F.interpolate(frames[:, None], size=(target_height, target_width), mode=mode, **kwargs)
    return resized[:, 0]


def _framewise_gaussian_blur(frames, kernel_size=5, sigma=1.0):
    if kernel_size <= 1 or sigma <= 0:
        return frames.detach().cpu().to(torch.float32)
    if kernel_size % 2 == 0:
        kernel_size += 1

    blurred = []
    for frame in frames.detach().cpu().to(torch.float32):
        blurred_frame = cv2.GaussianBlur(
            frame.numpy(),
            (kernel_size, kernel_size),
            sigmaX=sigma,
            sigmaY=sigma,
        )
        blurred.append(torch.from_numpy(blurred_frame))
    return torch.stack(blurred, dim=0)


def _framewise_morphology(frames, op, kernel_size=3, iterations=1):
    if kernel_size <= 1 or iterations <= 0:
        return frames.detach().cpu().to(torch.float32)
    if kernel_size % 2 == 0:
        kernel_size += 1

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    processed = []
    for frame in frames.detach().cpu().to(torch.float32):
        image = (frame.numpy() > 0.5).astype("uint8")
        if op == "close":
            output = cv2.morphologyEx(image, cv2.MORPH_CLOSE, kernel, iterations=iterations)
        elif op == "dilate":
            output = cv2.dilate(image, kernel, iterations=iterations)
        elif op == "erode":
            output = cv2.erode(image, kernel, iterations=iterations)
        else:
            raise ValueError(f"Unsupported morphology op: {op}")
        processed.append(torch.from_numpy(output.astype("float32")))
    return torch.stack(processed, dim=0)


def _latent_alpha(alpha_frames, target_time, target_height, target_width, resize_mode="bilinear"):
    alpha_frames = alpha_frames.detach().cpu().to(torch.float32).clamp(0.0, 1.0)
    compressed = temporal_average_compress(alpha_frames)
    compressed = _match_target_time(compressed, target_time)
    return _resize_spatial(compressed, target_height, target_width, mode=resize_mode).clamp(0.0, 1.0)


def build_c0_prior(
    alpha_frames,
    target_time,
    target_height,
    target_width,
    binary_threshold=0.5,
):
    alpha_frames = alpha_frames.detach().cpu().to(torch.float32).clamp(0.0, 1.0)
    binary = (alpha_frames >= binary_threshold).to(torch.float32)
    compressed = temporal_average_compress(binary)
    compressed = _match_target_time(compressed, target_time)
    resized = _resize_spatial(compressed, target_height, target_width, mode="bilinear")
    return (resized >= binary_threshold).to(torch.float32)


def build_c1_prior(
    alpha_frames,
    target_time,
    target_height,
    target_width,
    blur_kernel=5,
    blur_sigma=1.0,
    resize_mode="bilinear",
):
    resized = _latent_alpha(
        alpha_frames,
        target_time,
        target_height,
        target_width,
        resize_mode=resize_mode,
    )
    blurred = _framewise_gaussian_blur(resized, kernel_size=blur_kernel, sigma=blur_sigma)
    return blurred.clamp(0.0, 1.0)


def build_support_prior(
    alpha_frames,
    target_time,
    target_height,
    target_width,
    support_threshold=0.05,
    close_kernel=3,
    dilate_kernel=3,
    resize_mode="bilinear",
):
    alpha_frames = alpha_frames.detach().cpu().to(torch.float32).clamp(0.0, 1.0)
    support = (alpha_frames > support_threshold).to(torch.float32)
    support = _framewise_morphology(support, "close", kernel_size=close_kernel)
    support = _framewise_morphology(support, "dilate", kernel_size=dilate_kernel)
    compressed = temporal_average_compress(support)
    compressed = _match_target_time(compressed, target_time)
    resized = _resize_spatial(compressed, target_height, target_width, mode=resize_mode)
    return (resized >= 0.5).to(torch.float32)


def build_boundary_residual_prior(
    alpha_frames,
    target_time,
    target_height,
    target_width,
    support_threshold=0.05,
    boundary_kernel=5,
    residual_mode="alpha",
    resize_mode="bilinear",
):
    support = build_support_prior(
        alpha_frames,
        target_time,
        target_height,
        target_width,
        support_threshold=support_threshold,
        resize_mode=resize_mode,
    )
    dilated = _framewise_morphology(support, "dilate", kernel_size=boundary_kernel)
    eroded = _framewise_morphology(support, "erode", kernel_size=boundary_kernel)
    boundary_band = (dilated - eroded).clamp(0.0, 1.0)
    latent_alpha = _latent_alpha(
        alpha_frames,
        target_time,
        target_height,
        target_width,
        resize_mode=resize_mode,
    )

    if residual_mode == "alpha":
        residual = latent_alpha
    elif residual_mode == "highpass":
        lowpass = _framewise_gaussian_blur(latent_alpha, kernel_size=7, sigma=1.5)
        residual = (latent_alpha - lowpass).abs()
    else:
        raise ValueError(f"Unsupported residual mode: {residual_mode}")

    return (boundary_band * residual).clamp(0.0, 1.0)


def build_simple_confidence_map(reference_prior, confidence=1.0):
    confidence = float(confidence)
    if not 0.0 <= confidence <= 1.0:
        raise ValueError("confidence must be within [0, 1].")
    return torch.full_like(reference_prior.detach().cpu().to(torch.float32), confidence)


def build_support_boundary_prior(
    alpha_frames,
    target_time,
    target_height,
    target_width,
    support_threshold=0.05,
    support_weight=1.0,
    residual_weight=0.4,
    confidence=1.0,
    boundary_kernel=5,
    residual_mode="alpha",
    resize_mode="bilinear",
):
    support = build_support_prior(
        alpha_frames,
        target_time,
        target_height,
        target_width,
        support_threshold=support_threshold,
        resize_mode=resize_mode,
    )
    residual = build_boundary_residual_prior(
        alpha_frames,
        target_time,
        target_height,
        target_width,
        support_threshold=support_threshold,
        boundary_kernel=boundary_kernel,
        residual_mode=residual_mode,
        resize_mode=resize_mode,
    )
    confidence_map = build_simple_confidence_map(residual, confidence=confidence)
    return (
        float(support_weight) * support
        + float(residual_weight) * confidence_map * residual
    ).clamp(0.0, 1.0)
