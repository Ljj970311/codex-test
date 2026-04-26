# codex-test

## ReXGroundingCT 实体掩膜合并（3D 二分类分割预处理）

已新增脚本：`scripts/merge_rexgroundingct_masks.py`。

该脚本会把同一 CT 体数据中的多个实体标注 mask 进行逐体素逻辑或（OR）合并，输出统一前景掩膜（值为 0/1），用于将问题建模为三维二分类分割任务。

### 依赖

```bash
pip install nibabel numpy
```

### 数据组织约定

- `--input-dir` 下的每个一级子目录视为一个 CT case。
- 每个 case 目录内递归搜索 `--mask-glob` 匹配到的 NIfTI mask 文件（默认：`*mask*.nii*`）。

示例：

```text
data/ReXGroundingCT/
  case_0001/
    image.nii.gz
    masks/
      liver_mask.nii.gz
      spleen_mask.nii.gz
  case_0002/
    ...
```

### 使用方式

```bash
python scripts/merge_rexgroundingct_masks.py \
  --input-dir data/ReXGroundingCT \
  --output-dir data/ReXGroundingCT_binary \
  --mask-glob "*mask*.nii*"
```

输出结果：

- 每个 case 下生成统一前景掩膜：`foreground_mask.nii.gz`（可通过 `--output-name` 修改）。
- 在输出根目录生成 `merge_summary.csv`，记录每个 case 的 mask 数量和前景体素统计。

### 任务建模说明（后续训练）

合并后可将任务定义为标准 3D 二分类分割：

- 输入：3D CT 体数据
- 标签：统一前景掩膜（前景=1，背景=0）
- 常用损失：Dice、BCE、Dice+BCE 等
- 评价指标：Dice、IoU、Precision/Recall

