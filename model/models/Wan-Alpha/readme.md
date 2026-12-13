# Wan-Alpha

[Upstream repository](https://github.com/WeChatCV/Wan-Alpha) · [Paper](https://arxiv.org/abs/2509.24979) · [License](LICENSE)

AlphaScope runs four-step Wan-Alpha inference on two GPUs. The [adapter](../../tools/run_wan_alpha.py) generates 81 frames per prompt at 832 × 480. Wan-Alpha builds on [DiffSynth-Studio](https://github.com/modelscope/DiffSynth-Studio), [Wan2.1](https://github.com/Wan-Video/Wan2.1), [LightX2V](https://github.com/ModelTC/LightX2V) and [WanVideo_comfy](https://huggingface.co/Kijai/WanVideo_comfy).

## Inference

Install the [Wan-Alpha dependencies](requirements.txt) in a separate Python 3.11 environment. Use the following paths with the [generation command](../../README.md#generate-the-benchmark-sets).

| Argument | Input |
| --- | --- |
| `--ckpt_dir` | [Wan2.1-T2V-14B](https://huggingface.co/Wan-AI/Wan2.1-T2V-14B) directory |
| `--lora_path` | [Wan-Alpha](https://huggingface.co/htdong/Wan-Alpha) LoRA |
| `--vae_lora_checkpoint` | Matching [RGBA decoder](https://huggingface.co/htdong/Wan-Alpha-VAE) |
| `--lightx2v_path` | [LightX2V acceleration weights](https://huggingface.co/Kijai/WanVideo_comfy/blob/main/Lightx2v/lightx2v_T2V_14B_cfg_step_distill_v2_lora_rank64_bf16.safetensors) |
| `--cache_path_mask` | [Gaussian mask](https://huggingface.co/htdong/Wan-Alpha-v2.0/blob/main/gauss_mask) |

The launcher keeps the model on the GPUs by default. Pass `--fsdp_cpu_offload true` to offload sharded parameters to CPU memory.

## Citation

```bibtex
@misc{dong2025wanalpha,
      title={Video Generation with Stable Transparency via Shiftable RGB-A Distribution Learner},
      author={Haotian Dong and Wenjing Wang and Chen Li and Jing Lyu and Di Lin},
      year={2025},
      eprint={2509.24979},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2509.24979},
}
```
