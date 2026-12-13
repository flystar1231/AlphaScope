# LayerFlow

[Upstream repository](https://github.com/SihuiJi/LayerFlow) · [Paper](https://arxiv.org/abs/2506.04228) · [License](LICENSE)

AlphaScope uses the [SAT implementation](sat/) of LayerFlow for multi-layer RGBA generation. The [adapter](alphascope/generate.py) prepares the foreground, background and composite prompts and saves 16 frames per layer. LayerFlow builds on [CogVideoX](https://github.com/THUDM/CogVideo).

## Inference

Install PyTorch 2.4.0, torchvision 0.19.0 and torchaudio 2.4.0 with the [LayerFlow dependencies](requirements.txt) in a separate environment. Get the SAT weights from [CogVideoX-2b](https://huggingface.co/THUDM/CogVideoX-2b) and the [RGBA checkpoint](https://huggingface.co/zjuJish/LayerFlow/tree/main/multi-layer-generation-rgba). The [model configuration](sat/configs/cogvideox_2b_stage2_gen_rgba.yaml) expects the following paths under `model/model_weights/LayerFlow/`.

- `CogVideoX-2b-sat/t5-v1_1-xxl/`
- `CogVideoX-2b-sat/vae/3d-vae.pt`
- `multi-layer-generation-rgba/`

Run `bash model/tools/generate.sh LayerFlow main150` from the repository root. See the [generation guide](../../README.md#generate-the-benchmark-sets) for the other prompt sets and output normalization.

## Citation

```bibtex
@article{ji2025layerflow,
  title={LayerFlow : A Unified Model for Layer-aware Video Generation},
  author={Ji, Sihui and Luo, Hao and Chen, Xi and Tu, Yuanpeng and Wang, Yiyang and Zhao, Hengshuang},
  year={2025},
  journal={arXiv preprint arXiv:2506.04228},
}
```
