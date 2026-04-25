# SheetSage → MIR-ST500 混合训练：数据集兼容性分析

## 项目背景

我们希望将 SheetSage (Hooktheory) 旋律转录数据集与 MIR-ST500 混合训练，以提升模型泛化能力。本仓库记录了数据集制作全流程代码，以及**两者为什么不能直接混合训练**的定量分析。

---

## 数据集制作流程

### Pipeline（`pipeline/` 目录）

| 步骤 | 脚本 | 说明 |
|------|------|------|
| 1 | `build_id_index.py` | 建立Hooktheory JSON → 音频文件的索引 |
| 2 | `infer_octave_and_align.py` | 从RMVPE f0推断八度 + 时间对齐偏移量 |
| 3 | `build_final_midi.py` | 生成修正后的MIDI文件 |
| 4 | `extract_quality_chunks.py` | 滑动窗口+RMVPE验证，提取高质量片段 |
| 5 | `evaluate_chunks.py` | 评估chunk质量指标 |
| 6 | `package_chunks.py` | 打包输出chunk音频和标注 |

### Training（`training/` 目录）

| 步骤 | 脚本 | 说明 |
|------|------|------|
| 1 | `precompute_cqt_sheetsage.py` | 预计算完整歌曲的CQT特征 |
| 2 | `prepare_sheetsage_splits.py` | 按时长分层抽样生成train/val/test划分 |
| 3 | `setup_quality_dataset.py` | 将quality chunks转为CFT训练格式 |
| 4 | `dataset.py` | 数据集加载器（MIR-ST500_Dataset） |
| 5 | `train_conp_v6_0415.py` | CFT模型训练脚本 |
| 6 | `eval_mir500test.py` | MIR-ST500测试集评估 |

### 数据源

- **Hooktheory JSON** (`Hooktheory.json`): 约14,000段旋律标注，包含节拍对齐(alignment)和音符(melody/harmony)
- **RMVPE f0**: 对人声分离后的音频提取基频曲线
- **MIR-ST500**: 500首歌曲的人工听标注（onset/offset/midi）

---

## 核心发现：为什么不能直接混合

运行 `python analyze_dataset_gap.py` 可复现以下所有数据。

### 1. Legato 问题：88% 的音符首尾相接

这是**最关键的差异**，且来自数据源头。

| 数据源 | Legato 比例 (音符间隔 < 10ms) | 正常间隔 (≥ 10ms) |
|--------|------|------|
| Hooktheory 原始 JSON (拍单位) | **92.7%** | 7.3% |
| 生成的 MIDI | **~90%** | ~10% |
| 转换后的 labels.json | **88.3%** | 10.5% |
| MIR-ST500 (真人演唱) | **34.5%** | 65.5% |
| POP909 `MELODY` 轨 | **21.3%** | 69.4% |

> 注：POP909 另有 9.2% 的相邻音符为 overlap (`gap < 0`)；它不像 Hooktheory 那样被 zero-gap legato 主导，但仍然是符号级 MIDI 边界，不能等同于 MIR-ST500 的真人演唱强标注。

**原因**：Hooktheory 标注的是**乐谱**。乐谱上 legato 连音的音符就是 offset_i = onset_{i+1}，首尾完全相连。转成 MIDI 后、转成训练标签后，这个特性原样保留——**没有任何转换步骤引入或消除 legato**。

而真人演唱时，每个音节之间必然有极短停顿（换气、咬字断开），MIR-ST500 的人工标注反映了这个事实。

**对模型的影响**：模型学到 "onset = 连续声音序列中的某个位置"，而不是 "onset = 从静音开始的音符"。测试时遇到真实演唱的换气停顿，模型容易误检或漏检。

### 2. 静音缺失：训练段几乎全是密集段

| 训练段类型 | MIR-ST500 | SheetSage Full | Quality Chunks (去padding) |
|-----------|-----------|----------------|--------------------------|
| Dense (>60% 有音符) | 77.4% | 96.8% | 99.8% |
| Mixed (20-60%) | 15.4% | 3.0% | 0.2% |
| Sparse/Silent (<20%) | 7.2% | 0.2% | 0.0% |

**原因**：SheetSage 音频已经过人声分离并裁剪为演唱片段（10-40s），内部几乎没有长静音。而 MIR-ST500 是完整歌曲（3-5分钟），包含前奏、间奏、换气等自然静音区域。

**注意**：Quality Chunks 的 "37% 静音" 是**伪影**——83% 的 chunk 不足8秒，被零填充到 160 帧，填充部分被统计为静音。实际 content 内静音仅 8.9%。

**对模型的影响**：模型从未见过"大部分是静音、偶尔有几个音符"的段落，测试时在安静段落产生大量假阳性。

### 3. Onset 前缺少静音过渡

| 数据集 | Onset 前有静音的比例 |
|--------|---------------------|
| MIR-ST500 | 84.5% |
| SheetSage | 73.3% |

这个差异直接导致 onset detector 学到的模式不同。

---

## MIDI 文件的情况

`pipeline/build_final_midi.py` 生成的 trimmed MIDI 文件（16,373 个）**完全继承**了 Hooktheory JSON 的 legato 特性：

- MIDI 的音符时间 = Hooktheory JSON 的 beat 单位 通过 `refined` 对齐转化为秒
- 音符的 onset/offset 直译自 JSON 中的 `onset`/`offset` 字段（量化到 0.25 拍）
- **没有引入任何间隔**——JSON 中 `offset=2, onset=2` 的相邻音符，MIDI 中也首尾相接

所以 MIDI 文件不能直接作为"真实演唱标注"使用，它和 labels.json 本质上是同一份数据的不同格式。

---

## TODO

- [ ] **和 Yulun 讨论此问题**：确认如何在 SheetSage + MIR-ST500 混合训练前解决 legato/静音差异
- [ ] 可能的解决方案（需讨论确定）：
  - 方案 A：插入 breathing gap（对 legato 音符对插入 80ms 间隔，使 onset 前静音比例从 73% 提升到 ~90%）
  - 方案 B：直接混合 MIR-ST500 训练（利用 MIR 的 sparse/mixed 段补分布）
  - 方案 C：使用完整 SheetSage 歌曲替代 quality chunks（保留自然上下文中的静音）
  - 方案 D：以上组合
