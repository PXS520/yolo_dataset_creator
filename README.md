# SAM3 图像/视频 VOC 自动标注工具

这是一个基于 **SAM3 文本语义检测**的桌面自动标注工具。程序可以读取单张图片、图片文件夹或视频，根据用户输入的英文语义查找目标，生成 Pascal VOC XML 边界框标注，从而减少 LabelImg 等工具中的人工框选工作。

> 项目文件名中保留了 `yolo`，但当前推理模型是 SAM3，主要输出格式是 Pascal VOC XML，而不是 YOLO TXT。

![自动标注界面预览](docs/images/demo-preview.jpg)

## 演示视频

[▶ 查看“自动标注demo.mp4”](docs/自动标注demo.mp4)

“自动标注demo.mp4”是本项目执行自动化标注时的一个简单展示视频，演示了图片读取、SAM3 语义检测、目标框预览和 VOC XML 保存过程。

## 主要功能

- 支持选择单张图片。
- 支持递归读取图片文件夹及其子文件夹。
- 支持按稳定文件名顺序，从前往后只处理用户指定数量的图片；不设置时默认全部处理。
- 支持设置图片间隔、检测置信度和最小检测框尺寸。
- 默认检测语义为 `car`、`truck` 和 `bus`，用户可以继续添加、删除或修改英文语义。
- 默认置信度为 `0.60`。
- 默认过滤宽度或高度小于 `20 px` 的检测框。
- 仅保存 VOC XML，不复制原图片。
- 输入图片存在子目录时，XML 输出会保留相同的相对目录结构。
- 支持暂停、继续、停止、进度显示和检测框实时预览。
- 支持断点恢复：每成功保存一个 XML 后记录下一张图片的索引；相同任务再次运行时会直接跳到第一张未处理图片。
- 支持 CUDA GPU 加速；没有 CUDA 时会尝试使用 CPU，但速度会明显降低。

## 项目结构

```text
.
├── yolo_image_detection_ui_boxes_only.py   # 推荐：图片自动标注主程序
├── yolo_video_detection_ui_boxes_only.py   # 视频检测框版本
├── yolo_video_detection_ui.py              # 基础视频版本
├── async_voc_saver_fast.py                 # 异步 VOC XML/JPG 保存模块
├── sam3/                                   # SAM3 模型代码
├── models/
│   ├── README.md                           # 权重下载说明
│   └── sam3.pt                             # 本地权重，不上传 GitHub
├── docs/
│   ├── images/demo-preview.jpg             # README 预览图
│   └── 自动标注demo.mp4                     # 自动标注展示视频
├── .runtime/                               # 本地运行计数器，不上传 GitHub
├── requirements.txt
├── .gitignore
└── README.md
```

根目录的 `assets/` 是本地保留的上游示例素材，当前程序不依赖它，默认不会上传 GitHub。程序使用的是 `sam3/assets/bpe_simple_vocab_16e6.txt.gz`。

## 环境要求

推荐环境：

- Windows 10/11
- Python 3.12
- PyTorch 2.7 或更高版本
- NVIDIA CUDA GPU（推荐）
- CUDA 12.6 或与所安装 PyTorch 对应的 CUDA 运行环境

SAM3 模型较大，显存不足时可能无法完成推理。

## 安装

### 1. 克隆项目

```bash
git clone <你的仓库地址>
cd yolo_dataset_creator
```

### 2. 创建虚拟环境

Windows PowerShell：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Linux/macOS：

```bash
python -m venv .venv
source .venv/bin/activate
```

### 3. 安装完整依赖

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

如果需要指定 CUDA 版本，建议先按照 [PyTorch 官方安装页面](https://pytorch.org/get-started/locally/)安装匹配显卡环境的 `torch` 和 `torchvision`，再执行上面的 requirements 命令。

Windows 环境会通过 requirements 条件依赖安装 `triton-windows`，用于满足当前内置 SAM3 推理代码对 Triton 的导入需求；Linux 环境通常由对应的 PyTorch/CUDA 安装提供 Triton。

### 4. 下载 SAM3 权重

`sam3.pt` 约 3.45 GB，不能直接存放在普通 GitHub 仓库中。请先在 [facebook/sam3](https://huggingface.co/facebook/sam3)申请访问权限，然后执行：

```bash
hf auth login
hf download facebook/sam3 sam3.pt --local-dir models
```

确认最终路径为：

```text
models/sam3.pt
```

## 使用图片自动标注程序

运行：

```bash
python yolo_image_detection_ui_boxes_only.py
```

操作流程：

1. 选择图片文件夹，或者选择一张图片。
2. 选择 VOC XML 保存目录。
3. 设置检测语义，例如 `car`、`truck`、`bus`，每行一个，也可以用逗号分隔。
4. 根据需要调整置信度、最小检测框尺寸、图片间隔和处理图片数量。
5. 点击“开始检测”。

“处理图片数量”默认为“全部处理”。输入 `100` 时，程序会按照当前排序从前往后处理100张；如果同时设置了图片间隔，则先按间隔筛选，再取筛选结果中的前100张。

“启用断点恢复”默认不勾选，程序通常会从头处理并覆盖对应标注。需要恢复中断任务时，请先勾选该选项；程序每成功写完一个 XML，就会原子记录下一张待处理图片的索引。程序意外中断后，重新选择相同的图片目录、XML 保存目录，并保持检测语义、置信度、最小框尺寸、图片间隔和处理数量一致，程序还会确认断点之前应有的 XML 全部存在且不是空文件。全部满足后才会直接从断点索引继续；如果任一前序 XML 缺失或为空，则断点失效并从头检测。启用断点恢复时遇到损坏或不可读图片，任务会停在该图片，避免断点越过一个没有 XML 的位置。断点状态保存在项目的 `.runtime/image_resume/` 中，不会在 XML 输出目录中添加额外文件。

## XML 输出规则

如果输入目录中直接存放图片：

```text
input/
├── a.jpg
└── b.jpg

xml_output/
├── a.xml
└── b.xml
```

如果输入图片位于子文件夹，输出会保留相对目录：

```text
input/
├── a.jpg
└── 新能源车/
    └── b.jpg

xml_output/
├── a.xml
└── 新能源车/
    └── b.xml
```

XML 中保存原图片文件名、图像尺寸、类别名称和边界框坐标，可使用 LabelImg 打开并继续检查或修正。

## 视频程序

项目仍保留两个视频处理入口：

```bash
python yolo_video_detection_ui_boxes_only.py
python yolo_video_detection_ui.py
```

视频程序会按设定帧间隔抽帧、检测并保存图片及 VOC XML。`boxes_only` 版本还支持选择视频时间范围。

## GitHub 上传说明

`.gitignore` 已排除以下本地大文件或运行产物：

- `models/sam3.pt` 等模型权重
- `.runtime/` 运行计数器
- Python 缓存和虚拟环境
- 本地数据集目录
- 自动标注输出目录
- 根目录中未被当前程序使用的上游示例素材 `assets/`

提交前可以检查：

```bash
git status
git add .
git status
```

请确认暂存区中没有模型权重、隐私数据或大型数据集，再执行提交。

## SAM3 与许可说明

本项目的模型能力来自 Meta 的 [facebookresearch/sam3](https://github.com/facebookresearch/sam3)。SAM3 源码、模型权重和相关资源须遵守其各自的许可与使用条款。本仓库不应直接重新分发无权公开的模型权重或数据集。
