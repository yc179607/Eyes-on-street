# Skyfall-fastGS5 在低空垂直视角下未全面超过 mip-splatting 的原因分析

## 1. 结论先行

从代码实现看，`Skyfall-fastGS5` 在“很高空尺度、接近垂直、以道路/路口为核心区域”的视角上更容易优于 `mip-splatting`，不是偶然，而是它的训练分布、相机生成策略、road prior、Stage 2/3 目标函数都在往这个方向推。

但在“低空尺度、垂直角度、希望所有数值都超过 `mip-splatting`”这个目标上，它天然面临 4 个主要阻力：

1. 它优化的目标已经不是纯粹的 train-view RGB 重建，而是“道路友好、几何稳定、可继续 IDU/road-local refine 的底座”。
2. Stage 2/3 的 synthetic camera 分布明显偏向中高空 road-overhead / local-focus orbit，而不是你要打满分的低空垂直视角。
3. 颜色和细节表达被压得比较保守，典型表现就是 `sh_degree=1`、较高初始 opacity、强 opacity regularization、appearance embedding。
4. 它继承了 `Skyfall-GS` 一类实现中的两个关键弱点：test-time 固定 appearance embedding，以及 depth rasterizer 的 `subpixel_offset` 没有真正传到底层 CUDA，这两点都更容易在低空近景里吃亏。

所以更准确的判断不是“FastGS5 不够强”，而是：

- 它更擅长高空、道路主导、几何优先的视角分布。
- `mip-splatting` 更擅长标准 RGB 重建 benchmark，尤其是在低空近景里对边缘、纹理和结构一致性的保守优化。

## 2. 代码里能直接确认的事实

### 2.1 Stage 1 不是“纯 mip-splatting 复现”

`FastGS5` 的 Stage 1 配置直接写在 pipeline 脚本里：

- `--sh_degree 1`
- `--appearance_enabled`
- `--lambda_depth 0`
- `--lambda_opacity 10`
- `--lambda_pseudo_depth 0.5`
- `--densify_until_iter 21000`

见 [run_train60_fastgs5_stage123_pipeline.py](/home/yc8786/data4t/Yang/Skyfall-fastGS5/scripts/run_train60_fastgs5_stage123_pipeline.py#L565)。

这已经和原始 `mip-splatting` 的典型“RGB 重建优先”取向不一样了。它更像是在训练一个适合后续 Stage 2/3 继续加工的几何底座。

### 2.2 Stage 2/3 明显在往 overhead / road-local 方向拉

Stage 2：

- 用 `iterative_datasets_update`
- `idu_curriculum_mode=adaptive`
- `idu_adaptive_direction=high_to_low`
- `idu_train_ratio=0.5`
- 开启 `road_preserve_enabled`
- 开启 `road_global_freeze_full_road`

见 [run_train60_fastgs5_stage123_pipeline.py](/home/yc8786/data4t/Yang/Skyfall-fastGS5/scripts/run_train60_fastgs5_stage123_pipeline.py#L624)。

Stage 3：

- `idu_train_ratio=0.0`
- `road_local_train_ratio=0.12`
- `road_local_fov_deg=58`
- `road_follow_mode=mask_local_focus_orbit`
- `road_follow_tilt_deg=9`
- `road_follow_height_offsets=55,45,38`
- `road_follow_episode_heights=55,45,38`

见 [run_train60_fastgs5_stage123_pipeline.py](/home/yc8786/data4t/Yang/Skyfall-fastGS5/scripts/run_train60_fastgs5_stage123_pipeline.py#L110) 和 [run_train60_fastgs5_stage123_pipeline.py](/home/yc8786/data4t/Yang/Skyfall-fastGS5/scripts/run_train60_fastgs5_stage123_pipeline.py#L743)。

这说明 Stage 3 的 synthetic distribution 天然更靠近“中高空、俯视、围绕道路 focus center 的局部 orbit”，而不是“真正低空的严格垂直俯视全场景”。

### 2.3 Stage 3 确实会进入 pure road-overhead training mode

训练主循环里有明确逻辑：

- 当 `road_follow_cameras_enabled + road_local_refine_enabled + road_local_train_enabled + idu_train_ratio<=0` 时，直接进入 `Pure road-overhead training mode`
- 这时会跳过全局 IDU camera generation

见 [train.py](/home/yc8786/data4t/Yang/Skyfall-fastGS5/train.py#L1634)。

同时，Stage 3 的采样比率也是显式混合：

- `real_ratio = 1 - idu_ratio - road_local_ratio`
- `road_local_ratio` 从 `road_local_train_ratio` 来

见 [train.py](/home/yc8786/data4t/Yang/Skyfall-fastGS5/train.py#L1747) 和 [train.py](/home/yc8786/data4t/Yang/Skyfall-fastGS5/train.py#L1785)。

这意味着你的模型在后期训练中，确实被系统性地引导去照顾 road-local overhead 视角，而不是统一照顾全场景所有低空视角。

### 2.4 road prior 本身就是道路偏置

road prior 的点选择条件包括：

- 低 z
- opacity 较高
- 低饱和度
- 中等亮度

见 [road_preserve.py](/home/yc8786/data4t/Yang/Skyfall-fastGS5/utils/road_preserve.py#L165)。

这对道路、路口、桥面、lane marking 很有帮助，但对低空视角下更显眼的建筑立面、阴影边缘、车辆、树木、复杂遮挡并不友好。

### 2.5 road-local 相机的高度和姿态并不是真正“低空垂直”

road-local 相机生成里：

- `road_local_fov_deg` 默认取 58
- `road_follow_tilt_deg` 默认取 9
- `road_follow_lookahead` 默认取 22
- `mask_local_focus_orbit` 注释里明确说明是围绕 ROI focus center 的 local orbit
- 当前 episode 的高度来自 `road_follow_episode_heights`

见 [road_preserve.py](/home/yc8786/data4t/Yang/Skyfall-fastGS5/utils/road_preserve.py#L2749) 和 [road_preserve.py](/home/yc8786/data4t/Yang/Skyfall-fastGS5/utils/road_preserve.py#L2972)。

而你的 pipeline 默认高度就是 `55,45,38` 米量级，见 [run_train60_fastgs5_stage123_pipeline.py](/home/yc8786/data4t/Yang/Skyfall-fastGS5/scripts/run_train60_fastgs5_stage123_pipeline.py#L135)。

如果你的评测是更低空的垂直视角，那么训练分布和测试分布并没有完全对齐。

### 2.6 Stage 1 用了 metric-guided densification

Stage 1 不是普通 densify，而是先做 multi-view metric map，再做 `densify_and_prune_metric(...)`。

见 [train.py](/home/yc8786/data4t/Yang/Skyfall-fastGS5/train.py#L730) 和 [train.py](/home/yc8786/data4t/Yang/Skyfall-fastGS5/train.py#L1218)。

这会让 densification 更偏向当前定义下“重要”或“误差高”的区域。它有机会提升重点区域质量，但也可能导致资源分配更不均衡，不一定最利于低空全局 benchmark。

### 2.7 FastGS5 仍保留了高初始 opacity

`FastGS5` 初始化 Gaussian 时使用的是 `opacity = 0.5`，注释里还明确写了 `Satellite: 0.5`。

见 [gaussian_model.py](/home/yc8786/data4t/Yang/Skyfall-fastGS5/scene/gaussian_model.py#L361)。

而 `mip-splatting` 原始初始化是 `opacity = 0.1`。

见 [gaussian_model.py](/home/yc8786/data4t/Yang/mip-splatting/scene/gaussian_model.py#L198)。

高初始 opacity 的好处是前期更容易“铺满”场景、减少洞，但副作用是更容易让 splat 偏厚，低空近景的边缘和局部纹理容易发糊。

### 2.8 FastGS5 的 Stage 1 把默认 `lambda_opacity=0.1` 提高到了 10

参数默认值里 `lambda_opacity` 其实是 `0.1`。

见 [arguments/__init__.py](/home/yc8786/data4t/Yang/Skyfall-fastGS5/arguments/__init__.py#L173)。

但 Stage 1 命令把它直接改成了 `10`。

见 [run_train60_fastgs5_stage123_pipeline.py](/home/yc8786/data4t/Yang/Skyfall-fastGS5/scripts/run_train60_fastgs5_stage123_pipeline.py#L587)。

这进一步说明 Stage 1 更强调稳定、规整、可控，而不是把每个低空细节都尽量 sharpen 到 benchmark 最优。

### 2.9 FastGS5 的颜色表达仍然偏保守：`sh_degree=1`

`FastGS5` 的 model 默认上限其实也是 `sh_degree=3`，见 [arguments/__init__.py](/home/yc8786/data4t/Yang/Skyfall-fastGS5/arguments/__init__.py#L94)。

但 pipeline 的 Stage 1/2/3 全部显式传了 `--sh_degree 1`，见 [run_train60_fastgs5_stage123_pipeline.py](/home/yc8786/data4t/Yang/Skyfall-fastGS5/scripts/run_train60_fastgs5_stage123_pipeline.py#L582)、[run_train60_fastgs5_stage123_pipeline.py](/home/yc8786/data4t/Yang/Skyfall-fastGS5/scripts/run_train60_fastgs5_stage123_pipeline.py#L645)、[run_train60_fastgs5_stage123_pipeline.py](/home/yc8786/data4t/Yang/Skyfall-fastGS5/scripts/run_train60_fastgs5_stage123_pipeline.py#L769)。

Stage 1 虽然每 1000 iter 会 `oneupSHdegree()`，但上限既然就是 1，最终表达能力仍然明显低于 `mip-splatting` 常见的 `sh_degree=3` 设定，见 [train.py](/home/yc8786/data4t/Yang/Skyfall-fastGS5/train.py#L1019) 和 [arguments/__init__.py](/home/yc8786/data4t/Yang/mip-splatting/arguments/__init__.py#L47)。

### 2.10 test-time appearance embedding 仍然是固定训练视角 embedding

`FastGS5` 的 renderer 在 `testing=True` 时，先算了一次 mean embedding，但下一行又被固定 `uid=min(6, ...)` 覆盖掉了。

见 [gaussian_renderer/__init__.py](/home/yc8786/data4t/Yang/Skyfall-fastGS5/gaussian_renderer/__init__.py#L119)。

这意味着 novel view 并没有真正用“合理的测试 embedding”，而是被套上了某个训练相机的风格码。对低空视角尤其不利，因为低空时视角相关颜色变化、局部阴影、边缘对比更敏感。

### 2.11 depth rasterizer 里的 `subpixel_offset` 没有真的传到底层

`FastGS5` 的 renderer 接口层是有 `subpixel_offset` 的，见 [gaussian_renderer/__init__.py](/home/yc8786/data4t/Yang/Skyfall-fastGS5/gaussian_renderer/__init__.py#L19)。

`GaussianRasterizationSettings` 里也保留了这个字段，见 [diff_gauss/__init__.py](/home/yc8786/data4t/Yang/Skyfall-fastGS5/submodules/diff-gaussian-rasterization-depth/diff_gauss/__init__.py#L204)。

但 forward/backward 传给 `_C.rasterize_gaussians` 的参数列表里没有 `subpixel_offset`，见 [diff_gauss/__init__.py](/home/yc8786/data4t/Yang/Skyfall-fastGS5/submodules/diff-gaussian-rasterization-depth/diff_gauss/__init__.py#L81) 和 [diff_gauss/__init__.py](/home/yc8786/data4t/Yang/Skyfall-fastGS5/submodules/diff-gaussian-rasterization-depth/diff_gauss/__init__.py#L145)。

底层 C++/CUDA 签名里也没有这个参数，见 [rasterize_points.h](/home/yc8786/data4t/Yang/Skyfall-fastGS5/submodules/diff-gaussian-rasterization-depth/rasterize_points.h#L18) 和 [rasterize_points.cu](/home/yc8786/data4t/Yang/Skyfall-fastGS5/submodules/diff-gaussian-rasterization-depth/rasterize_points.cu#L35)。

而 `mip-splatting` 原始 rasterizer 是把 `subpixel_offset` 真正传进 forward/backward 的，见 [diff_gaussian_rasterization/__init__.py](/home/yc8786/data4t/Yang/mip-splatting/submodules/diff-gaussian-rasterization/diff_gaussian_rasterization/__init__.py#L59)。

这一点很重要，因为 `mip-splatting` 的抗锯齿训练闭环依赖：

- ray jitter
- rasterizer 真的感知 subpixel offset
- GT 也按同样 offset 重采样

见 [train.py](/home/yc8786/data4t/Yang/mip-splatting/train.py#L35) 和 [train.py](/home/yc8786/data4t/Yang/mip-splatting/train.py#L120)。

这套闭环对低空近景特别关键，因为那里最容易出现 aliasing、细边缘闪烁、局部结构偏差。

## 3. 为什么 FastGS5 在高空垂直视角更容易赢

### 3.1 训练分布就是偏向这种视角

高空垂直视角下，画面主要由道路、路口、桥面、大块平面结构主导。`FastGS5` 的 Stage 2/3 正好在做这些事情：

- 用 road prior 提取道路相关高置信区域
- 用 overhead / local orbit synthetic cameras 增加这些区域的覆盖
- 用 MoGe / FlowEdit / Flux 等分支帮助 synthetic supervision

所以它在这类视角上会有明显的“distribution match”优势。

### 3.2 高空视角本来就更依赖几何一致性，而不是高频细节

高空垂直视角下：

- 单个像素覆盖的物理区域更大
- 建筑立面、树叶、车辆细节对总指标的影响下降
- 场景更像“道路大结构 + 建筑轮廓 + 大面积纹理”

这时候 `sh_degree=1`、较高 opacity、较强 regularization 带来的“更稳、更厚、更不容易出洞”往往是加分项。

### 3.3 road-preserve / road-local 策略本身就是为高空路面视角定制的

road prior 的筛选规则、focus center 的生成、local orbit 的构造，本质上都在偏向：

- 路面
- 交叉口
- 桥梁/匝道
- connected drivable surface

这些区域恰好是在高空垂直视角里最重要的区域。

## 4. 为什么低空垂直视角里仍然很难“所有数值都打过 mip-splatting”

下面我把原因按“最可能影响结果”的优先级排序。

### 原因 A. 目标函数错位：FastGS5 优化的不是纯 benchmark RGB 重建

`mip-splatting` 的强项是：

- 训练视角 RGB 重建
- 完整抗锯齿闭环
- 没有额外 per-view appearance 风格自由度
- 直接对 benchmark 里的像素一致性负责

见 [gaussian_renderer/__init__.py](/home/yc8786/data4t/Yang/mip-splatting/gaussian_renderer/__init__.py#L18)、[train.py](/home/yc8786/data4t/Yang/mip-splatting/train.py#L120)、[scene/gaussian_model.py](/home/yc8786/data4t/Yang/mip-splatting/scene/gaussian_model.py#L100)。

而 `FastGS5` 要兼顾：

- Stage 2/3 synthetic view 学习
- road preserve
- road-local refinement
- appearance modeling
- pseudo depth / geometry prior

这会带来更强的几何和语义偏置，但不一定最有利于所有 RGB 指标。

### 原因 B. 低空垂直视角和 Stage 3 synthetic camera 分布并不完全匹配

如果你的评测是更低空、更严格 nadir、或者覆盖的不只是道路而是整幅图，那么当前默认配置：

- `height_offsets = 55,45,38`
- `tilt_deg = 9`
- `mode = mask_local_focus_orbit`

很可能还是偏高、偏局部、偏道路，而不是你评测真正需要的低空垂直分布。

这会导致模型在“高空 overhead ROI”上更强，但在“低空全图 benchmark”上不一定全面占优。

### 原因 C. 颜色表达和局部细节能力被主动压低了

这部分是你低空近景指标最容易输给 `mip-splatting` 的地方：

- `sh_degree=1`，高频 view-dependent 颜色表达弱
- 初始 `opacity=0.5`，比 `mip-splatting` 的 `0.1` 厚得多
- Stage 1 的 `lambda_opacity=10`，比默认 `0.1` 强很多

这些设计在高空视角里可能更稳，但在低空近景里更容易出现：

- 边缘偏厚
- 细纹理被抹平
- 结构相似度不足
- SSIM 不如 `mip-splatting`

### 原因 D. appearance embedding 让 seen view 更好拟合，但 novel view 更不稳定

appearance embedding 不是 `mip-splatting` 原生功能，而是 `FastGS5` 自己加的自由度。

它的优点：

- 训练图之间有曝光差、色偏、季节差异时更容易拟合

它的副作用：

- 容易把每张图的风格差异记进 per-view embedding
- novel view 颜色一致性反而下降

更关键的是，`FastGS5` 的 test-time 还不是“平均 embedding”，而是固定使用某个训练相机的 embedding。这个实现会进一步放大低空 novel view 的颜色偏差。

### 原因 E. 抗锯齿闭环不完整，对低空近景更伤

`mip-splatting` 的关键强项之一，是它的抗锯齿不是只靠 `3D filter`，而是：

1. 3D filter 给 Gaussian 尺度设下界
2. filter-aware opacity 做能量补偿
3. rasterizer 真正接收 `subpixel_offset`
4. GT 用同样 offset 重采样

见 [scene/gaussian_model.py](/home/yc8786/data4t/Yang/mip-splatting/scene/gaussian_model.py#L100)、[scene/gaussian_model.py](/home/yc8786/data4t/Yang/mip-splatting/scene/gaussian_model.py#L125)、[train.py](/home/yc8786/data4t/Yang/mip-splatting/train.py#L120)、[diff_gaussian_rasterization/__init__.py](/home/yc8786/data4t/Yang/mip-splatting/submodules/diff-gaussian-rasterization/diff_gaussian_rasterization/__init__.py#L59)。

`FastGS5` 虽然保留了 `3D filter`，见 [gaussian_model.py](/home/yc8786/data4t/Yang/Skyfall-fastGS5/scene/gaussian_model.py#L285) 和 [gaussian_model.py](/home/yc8786/data4t/Yang/Skyfall-fastGS5/scene/gaussian_model.py#L301)，但 depth 分支的 `subpixel_offset` 没进底层 CUDA。

这个问题在高空大平面时不一定致命，但在低空近景时更容易体现在：

- 边缘锯齿
- 细线条不稳
- 小目标结构误差
- SSIM / ROI-SSIM 不占优

### 原因 F. metric-guided densify 可能在“重点区域更强”，但不一定“全图更均衡”

metric-guided densification 会优先给当前 metric map 判定为重要的区域更多点数预算。

如果这些区域和 road prior、synthetic view、高空 overhead 视角的关注区域高度重合，那么它会继续强化这类区域；但对低空时突然变得很重要的建筑立面、遮挡边界、阴影分界线，不一定同样友好。

### 原因 G. 你想“所有数值都赢”，本身就存在指标冲突

你仓库里现成的 `Adam_eval_200` 对比已经出现了非常典型的 trade-off：

- `FastGS5` 的 global PSNR 略高，LPIPS 明显更好
- 但 global SSIM 反而低于 `mip-splatting`
- ROI 也是同样趋势：PSNR/LPIPS 更好，SSIM 更低

见 [metrics_results_Adam_eval_200_fastgs_stage3_vs_mipsplatting_roi.csv](/home/yc8786/data4t/Yang/Skyfall-fastGS5/metrics_results_Adam_eval_200_fastgs_stage3_vs_mipsplatting_roi.csv#L2) 和 [metrics_results_Adam_eval_200_fastgs_stage3_vs_mipsplatting_roi.csv](/home/yc8786/data4t/Yang/Skyfall-fastGS5/metrics_results_Adam_eval_200_fastgs_stage3_vs_mipsplatting_roi.csv#L3)。

这说明你当前系统很可能已经在做一种“更感知友好、更道路友好、更几何稳定”的折中，而不是“绝对对齐 benchmark 像素结构”的折中。  
所以“PSNR/LPIPS 上去了，但 SSIM 不一定全赢”其实是符合当前设计方向的。

## 5. 我认为最值得优先验证的 6 个 ablation

下面这些实验，优先级按“最可能解释低空视角输给 `mip-splatting` 的原因”排序。

### Ablation 1. 修 test-time appearance embedding

目标：

- 不要在 `testing=True` 时固定取 `uid=min(6, ...)`
- 先至少改成真正的 mean embedding

预期：

- low-alt vertical novel view 的颜色一致性会更稳定
- SSIM 和 ROI-SSIM 有机会提升

### Ablation 2. 修 depth rasterizer 的 `subpixel_offset`

目标：

- 把 `subpixel_offset` 从 Python settings 一直传到 C++/CUDA forward/backward

预期：

- 低空近景和细边缘的 aliasing 会下降
- 对 SSIM、ROI-SSIM、局部结构质量最可能有直接帮助

### Ablation 3. 把 Stage 1 改成更接近 benchmark-friendly 的底座

建议先做一组最小实验：

1. `sh_degree: 1 -> 3`
2. 初始 `opacity: 0.5 -> 0.1` 或 `0.2`
3. `lambda_opacity: 10 -> 1` 或 `0.1`
4. 暂时关掉 `appearance_enabled`

预期：

- 如果低空指标明显提升，说明问题主要出在 Stage 1 底座的“过稳、过厚、过强 per-view 自由度”

### Ablation 4. 让 Stage 3 真的覆盖低空垂直视角

如果你的评测重点是低空垂直视角，建议直接把 Stage 3 synthetic 分布往那边推：

1. `road_follow_episode_heights` 改成更低，比如 `25,18,12`
2. `road_follow_tilt_deg` 改成更小，比如 `0~3`
3. 增加严格 nadir 的 overhead cameras，而不只是 local-focus orbit
4. 如果评测是全图，不要只围绕 road focus center 采样

预期：

- 会让 Stage 3 的分布和你的低空 benchmark 更对齐

### Ablation 5. 弱化 road-only 偏置

如果低空视角里建筑、阴影、树木、车辆占比高，建议检查：

1. road prior 是否过度过滤了非道路重要区域
2. road_local_train_ratio 是否太偏向道路
3. 是否需要加入非 road anchor 或全图低空 synthetic camera

预期：

- 更可能提升全图指标，而不是只提升道路 ROI

### Ablation 6. 验证 metric-guided densify 是否过度偏置

建议做一组对照：

1. 原版 metric-guided densify
2. 退回普通 densify
3. metric-guided 但增加更多 low-alt camera 参与 importance 统计

预期：

- 如果第 2 或第 3 组在低空指标上更好，说明 densification 资源分配确实偏离了你的目标视角分布

## 6. 我现在的总体判断

我认为你现在遇到的现象，本质上不是一个单点 bug，而是下面这组组合效应：

1. `FastGS5` 的训练分布和设计目标本来就偏高空 overhead、道路区域、几何稳定。
2. 低空垂直 benchmark 更依赖 RGB 精确对齐、细边缘、局部纹理、结构一致性。
3. 当前实现里 `sh=1 + 高初始 opacity + 强 opacity regularization + appearance embedding + fixed test embedding + 不完整 subpixel AA` 这几项正好都更容易拖累低空视角。

所以如果你的目标是“低空垂直视角上所有数值全面超过 `mip-splatting`”，最优路径很可能不是继续强化 road-local，而是：

1. 先把 Stage 1 变成更 benchmark-friendly 的底座
2. 再让 Stage 3 的 synthetic camera 分布真正覆盖低空垂直视角
3. 最后修掉 appearance / anti-aliasing 这两个实现层面的短板

## 7. 一句话建议

如果只能先改 3 件事，我建议优先做：

1. 修 test-time appearance embedding
2. 修 depth rasterizer 的 `subpixel_offset`
3. 做 `sh=3 + opacity=0.1/0.2 + lambda_opacity<=1` 的 Stage 1 ablation

这 3 项最有可能直接解释你在低空垂直视角里“始终无法所有指标都打过 `mip-splatting`”的核心原因。
