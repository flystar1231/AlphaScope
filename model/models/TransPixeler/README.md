# TransPixeler

[Upstream repository](https://github.com/wileewang/TransPixar) · [Paper](https://arxiv.org/abs/2501.03006) · [Adobe Research license](LICENSE.md)

AlphaScope uses the [CogVideoX pipeline](CogVideoX/) to generate 49-frame RGBA videos. The upstream project credits [CogVideoX](https://github.com/THUDM/CogVideo) and [finetrainers](https://github.com/a-r-r-o-w/finetrainers).

## Inference

Install the [TransPixeler dependencies](requirements.txt) in a separate environment. Download [CogVideoX-5b](https://huggingface.co/THUDM/CogVideoX-5b) and the [RGBA LoRA](https://huggingface.co/wileewang/TransPixar/blob/main/cogvideox_rgba_lora.safetensors). Pass the model directory to `--model-path` and the LoRA file to `--lora-path`.

The [generation guide](../../README.md#generate-the-benchmark-sets) shows how to run the [batch adapter](../../tools/run_transpixeler_batch.py) and normalize the output for scoring.

## Citation

```bibtex
@misc{wang2025transpixeler,
      title={TransPixeler: Advancing Text-to-Video Generation with Transparency},
      author={Luozhou Wang and Yijun Li and Zhifei Chen and Jui-Hsien Wang and Zhifei Zhang and He Zhang and Zhe Lin and Ying-Cong Chen},
      year={2025},
      eprint={2501.03006},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2501.03006},
}
```
