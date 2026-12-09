import os
from pathlib import Path
import torch
from diffusers import CogVideoXDPMScheduler
from pipeline_rgba import CogVideoXPipeline
from diffusers.utils import export_to_video
import argparse
import numpy as np
from rgba_utils import *
from PIL import Image # 新增：用于将矩阵保存为带有透明通道的PNG图片
import zipfile              # 新增：用于创建和写入 ZIP 压缩包文件
import io                   # 新增：用于在内存中开辟临时空间暂存图片数据
from datetime import datetime # 新增：用于抓取当前系统时间并格式化

# 生成动态棋盘格背景矩阵的辅助函数
def create_checkerboard_bg(height, width, num_frames, square_size=20):
    x, y = np.meshgrid(np.arange(width), np.arange(height))
    checker = ((x // square_size) + (y // square_size)) % 2
    
    bg = np.ones((height, width, 3), dtype=np.float32)
    bg[checker == 0] = 0.8
    bg_video = np.repeat(bg[np.newaxis, ...], num_frames, axis=0)
    return bg_video

def main(args):
    # 1. load pipeline  
    pipe = CogVideoXPipeline.from_pretrained(args.model_path, torch_dtype=torch.bfloat16)
    pipe.scheduler = CogVideoXDPMScheduler.from_config(pipe.scheduler.config, timestep_spacing="trailing")
    pipe.enable_sequential_cpu_offload()
    pipe.vae.enable_slicing()
    pipe.vae.enable_tiling()

    # 2. define prompt and arguments
    pipeline_args = {
        "prompt": args.prompt,
        "guidance_scale": args.guidance_scale,
        "num_inference_steps": args.num_inference_steps,
        "height": args.height,
        "width": args.width,
        "num_frames": args.num_frames,
        "output_type": "latent",
        "use_dynamic_cfg":True,
    }

    # 3. prepare rgbx utils
    seq_length = 2 * (
        (args.height // pipe.vae_scale_factor_spatial // 2)
        * (args.width // pipe.vae_scale_factor_spatial // 2)
        * ((args.num_frames - 1) // pipe.vae_scale_factor_temporal + 1)
    )

    prepare_for_rgba_inference(
        pipe.transformer,
        rgba_weights_path=args.lora_path,
        device="cuda",
        dtype=torch.bfloat16,
        text_length=226,
        seq_length=seq_length, 
    )

    # 4. run inference
    generator = torch.manual_seed(args.seed) if args.seed else None
    frames_latents = pipe(**pipeline_args, generator=generator).frames

    # 在潜在空间（Latent Space）将特征对半切开，一半是色彩，一半是透明度
    frames_latents_rgb, frames_latents_alpha = frames_latents.chunk(2, dim=1)

    # 经过 VAE 解码，恢复为像素级的视频数据
    frames_rgb = decode_latents(pipe, frames_latents_rgb)
    frames_alpha = decode_latents(pipe, frames_latents_alpha)

    # 处理透明度数据：提取单通道 Alpha 值并复制为三通道以备后用
    pooled_alpha = np.max(frames_alpha, axis=-1, keepdims=True)
    frames_alpha_pooled = np.repeat(pooled_alpha, 3, axis=-1)
    
    # 提取单条视频数据（去除 Batch 维度），此处 numpy 矩阵的数值域已被归一化为 [0.0, 1.0]
    rgb_video = frames_rgb[0]            # 形状: (Frames, Height, Width, 3)
    alpha_video = frames_alpha_pooled[0] # 形状: (Frames, Height, Width, 3)
    alpha_mask = pooled_alpha[0]         # 形状: (Frames, Height, Width, 1)，用于拼接PNG

    # ==========================================
    # 核心修改点：基于时间的目录创建与 ZIP 打包逻辑
    # ==========================================
    
    # 抓取当前时间，并利用 strftime (String Format Time) 将其格式化为 "年月日_时分秒" 的字符串
    # 例如：20260311_134530，这种格式天然支持按时间顺序排列文件夹
    formatted_time = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # 将基础输出路径与时间字符串拼接，生成本次任务的专属工作目录
    current_output_dir = os.path.join(args.output_path, formatted_time)
    
    # exist_ok=True 确保即使极小概率下该文件夹已存在，代码也不会报错崩溃
    os.makedirs(current_output_dir, exist_ok=True)

    # 方案 A：生成并保存棋盘格校验视频到专属目录
    checkerboard_bg = create_checkerboard_bg(args.height, args.width, args.num_frames)
    checkerboard_composited = rgb_video * alpha_video + checkerboard_bg * (1 - alpha_video)
    
    export_to_video(
        checkerboard_composited, 
        os.path.join(current_output_dir, "checkerboard.mp4"), 
        fps=args.fps
    )

    # 方案 B：生成带 Alpha 通道的 PNG 并在内存中直接压缩为 ZIP
    rgba_video = np.concatenate([rgb_video, alpha_mask], axis=-1)
    rgba_video_uint8 = (rgba_video * 255).astype(np.uint8)

    # 定义 ZIP 压缩包的最终保存路径
    zip_path = os.path.join(current_output_dir, "pngs.zip")
    
    # 使用上下文管理器 (with 语句) 打开 ZIP 文件，'w' 模式代表写入
    with zipfile.ZipFile(zip_path, 'w', compression=zipfile.ZIP_DEFLATED) as zipf:
        for i, frame in enumerate(rgba_video_uint8):
            img = Image.fromarray(frame, mode="RGBA")
            
            # 实例化一个内存缓冲区，它模拟了文件的读写行为，但数据完全存储在内存中
            img_byte_arr = io.BytesIO()
            
            # 将 PIL 图片对象以 PNG 格式“保存”到这个内存缓冲区中，而不是保存到硬盘
            img.save(img_byte_arr, format='PNG')
            
            # getvalue() 方法用于提取缓冲区中的二进制图片数据
            # writestr 方法则直接将这些二进制数据写入 ZIP 压缩包，并为其命名
            zipf.writestr(f"frame_{i:04d}.png", img_byte_arr.getvalue())

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate a video from a text prompt")
    parser.add_argument("--prompt", type=str, default="The background of this video is transparent. It employs a medium shot. A young boy, dressed in a vintage-style shirt, is walking with a pensive air—a faint smile playing on his lips, his brows slightly furrowed. The visual texture is refined and fluid, the subject is sharply focused, and the lighting is soft and even.")
    parser.add_argument("--lora_path", type=str, default=str(Path(__file__).resolve().parents[3] / "model_weights/TransPixeler/cogvideox_rgba_lora.safetensors"), help="The path of the LoRA weights to be used")
    
    parser.add_argument(
        "--model_path", type=str, default="THUDM/CogVideoX-5B", help="Path of the pre-trained model use"
    )

    parser.add_argument("--output_path", type=str, default="./output", help="The path save generated video")
    parser.add_argument("--guidance_scale", type=float, default=6.0, help="The scale for classifier-free guidance")
    parser.add_argument("--num_inference_steps", type=int, default=50, help="Inference steps")
    parser.add_argument("--num_frames", type=int, default=49, help="Number of steps for the inference process")
    parser.add_argument("--width", type=int, default=720, help="Number of steps for the inference process")
    parser.add_argument("--height", type=int, default=480, help="Number of steps for the inference process")
    parser.add_argument("--fps", type=int, default=8, help="Number of steps for the inference process")
    parser.add_argument("--seed", type=int, default=None, help="The seed for reproducibility")
    args = parser.parse_args()

    main(args)