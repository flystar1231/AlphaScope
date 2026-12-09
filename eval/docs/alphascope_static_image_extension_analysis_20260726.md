# AlphaScope 静态 RGBA 图像扩展分析

> 日期：2026-07-26  
> 决策：建议纳入论文，作为一个紧凑的 cross-format transfer 实验；不改写论文的
> text-to-RGBA video 主任务，也不扩展为第二套完整图像榜单。

## 0. 当前图像指标的唯一有效清单

截至当前，图像相关**真正计算并保存了逐图结果**的指标只有两个：

| Metric | Prompt subset | Prompts/model | Actual result | Paper role |
|---|---|---:|---|---|
| BHI | opaque object + fine boundary | 60 | 正式 BHI；180 次尝试、179 个 `ok`，三模型 strict-common 为 59 prompts | frame-local boundary transfer |
| TSA-v7 | transparent material + volumetric VFX | 60 | 已计算；统一 512 协议下 180/180 个结果 | frozen transparency-semantic transfer |

当前 paper-facing 路由文件是 `prompt/rgba_image_transfer_v1.csv`，其中包含
120 条 prompt，并且只路由 BHI 和 TSA。其余正式视频指标没有静态图像结果；
其中时间指标依赖帧序列，不适用于单张图像。

所以论文中图像实验的准确描述是：

> two frame-local AlphaScope metrics on 120 static prompts and three
> text-to-RGBA image generators

不能写成“十指标均在图像模型上运行”，也不能声称获得了未实际计算的通用图像质量分数。

## 1. 这项实验为什么值得加入

它提供的核心证据不是“又测了三个模型”，而是：

1. AlphaScope 所研究的 transparency semantics 和 boundary compositing
   并非视频模型专属问题；
2. 冻结的单帧 Alpha 指标可以直接诊断另一类 RGBA 生成器；
3. 同一批图像模型在 TSA 与 BHI 上呈现交叉的能力格局，证明透明语义实现与
   边界洁净度是不可互相替代的能力。

这会把论文从“为三个 RGBA 视频模型制作的一套测量”提升为“围绕生成式 RGBA
资产透明度所建立的诊断框架，并以视频为完整时空主场景”。

## 2. 数据与路由

三个模型的 450 张输出均通过完整性检查：

| Model | RGBA PNG | Sidecar | Resolution | Non-trivial Alpha |
|---|---:|---:|---:|---:|
| LayerDiffuse (T2I, image-only) | 150/150 | 150/150 | 512×512 | 150/150 |
| AlphaVAE | 150/150 | 150/150 | 1024×1024 | 150/150 |
| OmniAlpha | 150/150 | 150/150 | 1024×1024 | 150/150 |

这里的 LayerDiffuse 是原生静态 RGBA 图像生成器，不是已经退出正式视频主榜的
LayerDiffuse+AnimateDiff（LD+AD）组合管线。正式视频主榜仍然只有 LayerFlow、
TransPixeler 和 Wan-Alpha。

论文中的静态迁移定量实验只使用 120 个具有正式单帧指标的 prompts：

| Static subset | Prompts/model | Formal metric | Reason |
|---|---:|---|---|
| Opaque object + fine boundary | 60 | BHI | BHI 是单帧 RGB–Alpha 边界污染指标 |
| Transparent material + volumetric VFX | 60 | TSA | TSA 的透明机制证据是单帧可观测的 |
| Object-level binding | 30 | 不进入该实验 | 当前正式十指标中没有对应的单帧 binding 指标 |

因此论文可写为 **120 prompts × 3 models = 360 evaluated RGBA images**。
不要为了用满 150 条而引入新的静态指标，也不要把依赖时间轴的指标人为改造成图像指标。

TSA 的 60 个静态 prompts 与对应视频 prompts 在 category、subcategory、
content type、target objects、alpha type、object binding、difficulty 等透明语义
元数据上完全一致；仅把时间动作改写为静态姿态或视角。

## 3. TSA-v7 静态迁移结果

协议：

- 使用已经通过人类偏好实验的冻结 TSA-v7 head；
- 不用图像模型输出或图像人类标签重新拟合；
- 三个模型均在 512×512 下计算，1024 输出用 `INTER_AREA` 对 straight RGB
  和 Alpha 分别下采样；
- 60 prompts 包括 30 transmissive material、18 diffuse medium 和
  12 emissive effect；
- 分数使用统一的公开 `[0,1]` 标度，不是物理透明率。

### 主结果

| Model | TSA | Prompt wins | Transparent material | Volumetric VFX |
|---|---:|---:|---:|---:|
| OmniAlpha | **0.5092** | **26/60** | 0.5070 | **0.5113** |
| AlphaVAE | 0.5074 | 23/60 | **0.5222** | 0.4926 |
| LayerDiffuse (T2I) | 0.4576 | 11/60 | 0.4404 | 0.4748 |

AlphaVAE 与 OmniAlpha 的总体差仅 0.0018，60-prompt 配对 bootstrap 95%
区间为 `[-0.0383, 0.0354]`，因此总体应表述为近似并列，而不是强行宣布
唯一赢家。二者相对 LayerDiffuse 的平均优势分别为 0.0498 和 0.0516，
对应区间均不跨零。

### 透明契约分解

| Model | Transmissive | Diffuse | Emissive |
|---|---:|---:|---:|
| LayerDiffuse (T2I) | 0.4404 | 0.4896 | 0.4527 |
| AlphaVAE | **0.5222** | 0.4634 | **0.5364** |
| OmniAlpha | 0.5070 | **0.5155** | 0.5051 |

这比总体排名更适合作为论文结论：

- AlphaVAE 更擅长 transmissive material 和 emissive effect；
- OmniAlpha 更擅长 diffuse medium；
- LayerDiffuse 的相对强项是 diffuse medium，但整体 TSA 较低。

### 代表性可视结论

- `rgba_image_full_0115`，glowing particles around an empty center：
  AlphaVAE 0.7542，生成结构清晰、中心留空且可合成的粒子环；LayerDiffuse
  0.2557、OmniAlpha 0.2473，分别更接近整块发光圆盘和中心被亮团填满的结构。
- `rgba_image_full_0090`，clear camera lens cover：
  AlphaVAE 0.8075，保留了镜片环、透明内部和折射边缘；LayerDiffuse 0.3748，
  更接近不透明的彩色镜面。
- `rgba_image_full_0093`，thin smoke ribbon：
  OmniAlpha 0.7068，LayerDiffuse 0.5844，AlphaVAE 0.3824，显示 diffuse-medium
  生成能力与透明固体生成能力并不一致。

## 4. 与正式 BHI 合并后的核心故事

正式 BHI 使用局部内法线前景参考和黑/白背景合成残差，并在 Metric Spec
1.23 下对 180 个图像输出计算。179/180 个结果可评、零错误；为保持模型比较
严格配对，论文使用 59 个三模型共同可计算 prompts 的 strict-common mean。
下表中的 BHI 与 TSA 均使用统一的 `[0,1]` 标度。

| Model | BHI strict-common | BHI rank | TSA | TSA rank |
|---|---:|---:|---:|---:|
| LayerDiffuse (T2I) | 0.8665 | ≈1 | 0.4576 | 3 |
| AlphaVAE | **0.8707** | ≈1 | 0.5074 | ≈1 |
| OmniAlpha | 0.8053 | 3 | **0.5092** | ≈1 |

最有价值的结论是交叉能力格局：

> AlphaVAE is strong on both boundary compositing and transparency semantics.
> LayerDiffuse matches AlphaVAE on boundary cleanliness but is weaker in
> transparency semantics, while OmniAlpha shows the complementary pattern.

59-prompt 配对 bootstrap 进一步支持这个结论：

- BHI 上 AlphaVAE 与 LayerDiffuse 仅差 0.0042，95% 区间
  `[-0.0572, 0.0671]`，应视为并列；
- LayerDiffuse 与 AlphaVAE 分别比 OmniAlpha 高 0.0612 和 0.0655，
  区间分别为 `[0.0023, 0.1217]` 和 `[0.0088, 0.1195]`；
- TSA 上则是 AlphaVAE 与 OmniAlpha 近似并列，二者均高于 LayerDiffuse。

进一步看 BHI：

| Model | Opaque object BHI | Fine-structure BHI |
|---|---:|---:|
| LayerDiffuse (T2I) | 0.8595 | **0.8738** |
| AlphaVAE | **0.9181** | 0.8217 |
| OmniAlpha | 0.8411 | 0.7682 |

AlphaVAE 在不透明对象边界上最好；LayerDiffuse 在细发丝、羽毛、网纱等细结构
边界上最好；OmniAlpha 的主要优势则出现在 TSA 的透明语义维度。这比单一总榜
更清楚地展示三个模型不同的能力侧重。

## 5. 分辨率协议

TSA 直接按原生分辨率计算会得到：

`LayerDiffuse 0.4576 > AlphaVAE 0.4381 > OmniAlpha 0.4017`。

该排序不应使用。原因是冻结 TSA 中包含空间有限差分特征
`alpha_gradient_mean`，同一视觉边界在 1024 像素网格上的单像素梯度天然小于
512 网格。把 512 与 1024 原生输入直接混排，会把输出分辨率误当成模型能力。

统一到共同支持的最低尺寸 512 后，三者处于相同像素尺度。论文只需要：

1. 把 512×512 写成静态扩展的固定输入协议；
2. 在附录用一行说明原生尺度会造成混杂，因此未作为比较协议；
3. 不需要继续做多尺寸 sweep，也不需要据此重新训练 TSA。

BHI 不重采样边界 RGB/Alpha，而是在原生图像上计算；512 像素参考尺度的
2-pixel 边界带随图像最短边同比例缩放。因此 TSA 消除特征尺度混杂，BHI 保留
原生合成边界，两项协议分别匹配各自测量对象。

视频主实验不受这次 512/1024 混杂影响：三个正式视频运行的最短空间边长均约为
480 像素，远小于这里的二倍尺度差。

## 6. 论文如何放置

建议新增一个实验小节：

**Cross-format Transfer to Text-to-RGBA Image Generation**

内容只需：

1. 一段 protocol：三个 public/open-weight 模型、120 prompts、冻结 TSA、
   正式 frame-local BHI、TSA 统一 512 与 BHI 原生边界归一化；
2. 一张两列主表：BHI 与 TSA；
3. 一张 3–4 个 prompts 的 black/white/checkerboard qualitative figure；
4. 一段结论：交叉能力格局和 contract-specific strengths。

不要：

- 修改论文标题为通用 “RGBA Generation”；
- 把图像扩展写成与视频等量的第二 benchmark；
- 在图像上运行 ATC-I、ATC-B、DASC、Motion Smoothness 或 Temporal Flickering；
- 追加新的图像人类实验；
- 为填满 150 条而额外引入未经当前协议验证的静态指标。

原题目仍然成立：

**AlphaScope: Evaluating Transparency in Text-to-RGBA Video Generation**

因为完整的空间—时间诊断、动态 Alpha 事件和主要人类验证仍然都属于视频任务。
静态实验承担的是 external applicability，而不是重定义论文主任务。

## 7. 摘要可选增补句

中文：

> 在三个公开可用的 text-to-RGBA 图像生成器上的跨格式实验进一步表明，单帧
> AlphaScope 指标能够迁移到静态资产，并揭示透明语义实现与边界洁净度之间
> 互补而不可替代的模型能力。

英文：

> A cross-format study of three publicly available text-to-RGBA image
> generators further shows that the frame-local AlphaScope metrics transfer to
> static assets and reveal complementary, non-substitutable strengths in
> transparency semantics and boundary cleanliness.

如果摘要字数紧张，这句话可以只放 introduction/contributions，而不必强塞进摘要。

## 8. 模型覆盖范围的准确措辞

不要直接写 “all open-source RGBA image generators”：

- 当前三个系统的代码/权重均公开可获得，但底层模型许可证并不都等同于严格的
  OSI open-source；
- 还有 ART/ART+、LayerFLUX 和 text-to-RGBA instance generation 等相关公开
  工作，但其中一些需要 layout、多层输入或不同生成协议，不能无条件视为同一
  benchmark setting。

正文推荐：

> We evaluate three representative publicly available text-to-RGBA image
> generators spanning latent-transparency, alpha-aware VAE, and unified
> sequence-to-sequence formulations.

若希望声称覆盖全部 eligible models，必须先声明纳入标准：

> prompt-only、直接输出单张原生 RGBA、公开推理代码与权重、无需 layout/reference
> image、无需事后 matting，并给出检索截止日期。

## 9. 剩余工作：只做论文呈现，不追加保护性实验

1. 生成一张 3–4 prompts × 3 models 的 black/white/checkerboard 图；
2. 将模型 commit、权重版本、推理参数和 512 预处理写入 appendix；
3. 发布 120 个静态 prompts、360 张被评测输出、逐图分数和输出校验和；
4. 主表报告上述 TSA 与 BHI，附录放 contract/category breakdown。

现有输出均为每 prompt 一次生成、无 best-of-N 选择。sidecar 中 seed 为 `null`，
因此不能声称可由 seed 精确再生成；无需为此重跑昂贵的 450 张图，但应发布 exact
outputs 与 checksum，并明确 one-sample official/default sampling protocol。

## 10. 可复现产物

- TSA 执行脚本：`tools/run_tsa_static_image_transfer.py`
- TSA 逐图结果：
  `evaluations/metric_spec_1_23_0/evaluator_0_24_0/audits/tsa_static_image_transfer_v1_23_20260726/per_image.csv`
- TSA 汇总：
  `evaluations/metric_spec_1_23_0/evaluator_0_24_0/audits/tsa_static_image_transfer_v1_23_20260726/summary.json`
- BHI 静态迁移：
  `evaluations/metric_spec_1_23_0/evaluator_0_24_0/audits/bhi_static_image_transfer_v1_23_20260726/`
