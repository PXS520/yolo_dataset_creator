# SAM3 图像/视频 VOC 自动标注工具

这是一个基于 **SAM3 视觉大模型与文本语义检测**的桌面自动标注项目，包含图片自动标注和视频抽帧标注两套程序。项目可以从单张图片、图片目录或视频中检测指定目标，生成 Pascal VOC XML 边界框标注，从而减少 LabelImg 等工具中的人工框选工作。

> 项目文件名中保留了 `yolo`，但当前推理模型是 SAM3，主要输出格式是 Pascal VOC XML，而不是 YOLO TXT。

![自动标注界面预览](docs/images/demo-preview.jpg)

## 程序概览

| 程序 | 输入 | 检测类别 | 输出 | 主要用途 |
| --- | --- | --- | --- | --- |
| `yolo_image_detection_ui_boxes_only.py` | 单张图片、图片文件夹 | 默认 `car`、`truck`、`bus`，可自定义文本提示词 | 仅 VOC XML | 已有图片数据集的批量自动标注 |
| `yolo_video_detection_ui_boxes_only.py` | 最多 4 个视频任务 | 固定 6 类 | 抽取的原始 JPG 帧和 VOC XML | 按帧间隔及指定时间范围从视频生成标注数据集 |
| `yolo_video_detection_ui.py` | 最多 4 个视频任务 | 固定 6 类 | 抽取的原始 JPG 帧和 VOC XML | 按帧间隔处理完整视频 |

> 视频程序的固定类别为 `car`、`bus`、`truck`、`motorcycle`、`tricycle`、`bicycle`。图片程序与视频程序的类别设置、输出内容和断点恢复能力不同，具体说明见下文。

## 主要功能

### 通用能力

- 使用 SAM3 根据英文文本语义定位目标，并输出矩形边界框。
- 生成标准 Pascal VOC XML，可使用 LabelImg 打开并继续检查或修正。
- 支持置信度筛选、重复检测框抑制、实时预览和处理进度显示。
- 支持 CUDA GPU 加速；没有 CUDA 时会尝试使用 CPU，但速度会明显降低。

### 图片自动标注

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

### 视频抽帧自动标注

- 提供 4 个视频任务通道，每个通道可分别导入、启动、暂停、停止和关闭视频任务。
- 按用户设定的帧间隔读取视频；默认每隔 `15` 帧检测并保存一次。
- 默认置信度为 `0.55`，检测固定的 6 个交通目标类别。
- `boxes_only` 版本支持按开始时间和结束时间处理视频片段，也可以处理完整视频。
- 检测帧以原始 JPG 图片保存，检测框写入同名 VOC XML；界面预览图显示类别、置信度和不同颜色的检测框。
- 使用后台保存队列异步写入 JPG 与 XML，降低磁盘写入对推理流程的阻塞。
- 最多可同时运行 4 个视频任务；所有通道共享一个 SAM3 模型，模型推理步骤由互斥锁协调，并非 4 份模型同时进行 GPU 推理。

## 项目结构

```text
.
├── yolo_image_detection_ui_boxes_only.py   # 推荐：图片自动标注主程序
├── yolo_video_detection_ui_boxes_only.py   # 推荐：支持时间范围的四通道视频标注程序
├── yolo_video_detection_ui.py              # 处理完整视频的四通道标注程序
├── async_voc_saver_fast.py                 # VOC XML 写入及视频 JPG/XML 异步保存模块
├── sam3/                                   # SAM3 模型代码
├── models/
│   ├── README.md                           # 权重下载说明
│   └── sam3.pt                             # 本地权重，不上传 GitHub
├── docs/
│   └── images/demo-preview.jpg             # README 预览图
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

## 图片自动标注程序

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

### 图片 XML 输出规则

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

## 视频自动标注程序

推荐运行支持时间范围设置的版本：

```bash
python yolo_video_detection_ui_boxes_only.py
```

操作流程：

1. 在“通道选择”中选择 `1` 至 `4` 的一个任务通道。
2. 为当前通道导入视频；如有需要，设置检测的开始时间和结束时间。
3. 选择所有视频任务共用的结果保存目录。
4. 设置置信度和检测帧间隔。
5. 点击“开始预检测（当前通道）”。
6. 如需处理其他视频，切换到另一个通道后重复导入和启动操作。

每个通道拥有独立的视频读取与保存线程，可以分别暂停、继续或停止。为避免多个线程同时访问同一份模型状态，SAM3 推理使用全局互斥锁协调；因此 4 个任务可以同时处于运行状态，但模型推理会依次执行。

`yolo_video_detection_ui_boxes_only.py` 的检测时间范围按秒设置。未设置时处理完整视频；设置后只读取所选时间段，并仍按照帧间隔进行抽帧检测。视频无法提供有效帧率或总帧数时，程序会提示先重新封装或转码，此时不能可靠设置时间范围。

视频端当前固定检测以下类别：

```text
car
bus
truck
motorcycle
tricycle
bicycle
```

如需运行不带时间范围选择的基础版本：

```bash
python yolo_video_detection_ui.py
```

该版本从视频开头处理到结尾，其他核心流程与输出格式基本相同。

### 视频输出规则

每次启动一个视频任务，程序都会从 `.runtime/video_counter.json` 获取递增编号，并在所选保存目录中创建对应任务文件夹：

```text
output/
└── 0001/
    ├── images/
    │   ├── 0001_000000.jpg
    │   └── 0001_000015.jpg
    └── labels/
        ├── 0001_000000.xml
        └── 0001_000015.xml
```

文件名末尾的六位数字是原视频帧序号。`images` 中保存没有绘制检测框的原始抽帧图片，`labels` 中保存与图片同名的 VOC XML；即使某一抽取帧没有检测到目标，也会保存不含 `<object>` 节点的 XML。视频程序当前不提供断点恢复功能。

## GitHub 上传说明

`.gitignore` 已排除以下本地大文件或运行产物：

- `models/sam3.pt` 等模型权重
- `.runtime/` 运行计数器
- Python 缓存和虚拟环境
- 本地数据集目录
- 自动标注输出目录
- 本地 `docs/自动标注demo.mp4` 视频文件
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
