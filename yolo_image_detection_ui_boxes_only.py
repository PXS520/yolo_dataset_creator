import hashlib
import json
import os
import re
import stat
import sys
import xml.etree.ElementTree as ET

import cv2
import numpy as np
import torch
from PIL import Image
from PyQt5.QtCore import QMutex, QMutexLocker, Qt, QThread, pyqtSignal
from PyQt5.QtGui import QFont, QImage, QPixmap
from PyQt5.QtWidgets import (
    QApplication,
    QCheckBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QSplitter,
    QPlainTextEdit,
    QVBoxLayout,
    QWidget,
)

from async_voc_saver_fast import save_voc_detection_xml


PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(PROJECT_ROOT, "models", "sam3.pt")
RESUME_STATE_DIR = os.path.join(PROJECT_ROOT, ".runtime", "image_resume")


SUPPORTED_IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".tif",
    ".tiff",
    ".webp",
}
DEFAULT_CATEGORIES = ["car", "truck", "bus"]


def find_images(folder):
    """Recursively return supported images in a stable order."""
    image_paths = []
    for root, dir_names, file_names in os.walk(folder):
        dir_names.sort(key=str.lower)
        for file_name in sorted(file_names, key=str.lower):
            if os.path.splitext(file_name)[1].lower() in SUPPORTED_IMAGE_EXTENSIONS:
                image_paths.append(os.path.join(root, file_name))
    return image_paths


def select_image_paths(image_paths, interval=1, max_images=0):
    """Apply the interval, then take the requested number from the front."""
    selected = list(image_paths)[:: max(1, int(interval))]
    limit = max(0, int(max_images))
    return selected[:limit] if limit else selected


def read_image(path):
    """Read an image while supporting non-ASCII Windows paths."""
    try:
        data = np.fromfile(path, dtype=np.uint8)
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    except Exception:
        return None


def get_xml_output_path(image_path, source_path, source_mode, output_dir):
    if source_mode == "folder":
        relative_dir = os.path.dirname(os.path.relpath(image_path, source_path))
        xml_dir = (
            output_dir
            if relative_dir in ("", ".")
            else os.path.join(output_dir, relative_dir)
        )
    else:
        xml_dir = output_dir
    image_stem = os.path.splitext(os.path.basename(image_path))[0]
    return os.path.join(xml_dir, image_stem + ".xml")


def build_xml_output_paths(image_paths, source_path, source_mode, output_dir):
    """Build deterministic XML paths, including same-stem collision suffixes."""
    output_paths = []
    used_paths = set()
    for image_path in image_paths:
        xml_path = get_xml_output_path(
            image_path, source_path, source_mode, output_dir
        )
        xml_dir = os.path.dirname(xml_path)
        original_stem = os.path.splitext(os.path.basename(image_path))[0]
        collision_index = 2
        while os.path.normcase(xml_path) in used_paths:
            xml_path = os.path.join(
                xml_dir, f"{original_stem}_{collision_index}.xml"
            )
            collision_index += 1
        used_paths.add(os.path.normcase(xml_path))
        output_paths.append(xml_path)
    return output_paths


def build_resume_config(
    image_paths,
    source_path,
    source_mode,
    output_dir,
    categories,
    confidence,
    min_box_size,
    interval,
    max_images,
):
    image_list_hash = hashlib.sha256()
    for image_path in image_paths:
        if source_mode == "folder":
            identity = os.path.relpath(image_path, source_path)
        else:
            identity = os.path.basename(image_path)
        image_list_hash.update(os.path.normcase(identity).encode("utf-8"))
        image_list_hash.update(b"\0")

    try:
        model_stat = os.stat(MODEL_PATH)
        model_signature = {
            "size": model_stat.st_size,
            "mtime_ns": model_stat.st_mtime_ns,
        }
    except OSError:
        model_signature = None

    return {
        "source_path": os.path.normcase(os.path.abspath(source_path)),
        "source_mode": source_mode,
        "output_dir": os.path.normcase(os.path.abspath(output_dir)),
        "categories": list(categories),
        "confidence": round(float(confidence), 6),
        "min_box_size": int(min_box_size),
        "interval": int(interval),
        "max_images": int(max_images),
        "image_count": len(image_paths),
        "image_list_sha256": image_list_hash.hexdigest(),
        "model": model_signature,
    }


def resume_state_path(output_dir):
    output_key = hashlib.sha256(
        os.path.normcase(os.path.abspath(output_dir)).encode("utf-8")
    ).hexdigest()
    return os.path.join(RESUME_STATE_DIR, output_key + ".json")


def load_resume_state(output_dir):
    path = resume_state_path(output_dir)
    try:
        with open(path, "r", encoding="utf-8") as handle:
            state = json.load(handle)
        return state if isinstance(state, dict) else None
    except (OSError, ValueError, TypeError):
        return None


def save_resume_state(output_dir, config, next_index=0, completed=False):
    os.makedirs(RESUME_STATE_DIR, exist_ok=True)
    path = resume_state_path(output_dir)
    temp_path = path + ".tmp"
    state = {
        "version": 2,
        "config": config,
        "next_index": max(0, int(next_index)),
        "completed": bool(completed),
    }
    with open(temp_path, "w", encoding="utf-8") as handle:
        json.dump(state, handle, ensure_ascii=False, indent=2)
    os.replace(temp_path, path)


def is_valid_resume_xml(xml_path, image_filename):
    try:
        if os.path.getsize(xml_path) <= 0:
            return False
        root = ET.parse(xml_path).getroot()
        return (
            root.tag == "annotation"
            and root.findtext("filename") == image_filename
            and root.find("size") is not None
        )
    except (OSError, ET.ParseError):
        return False


def find_first_unfinished_index(image_paths, xml_output_paths):
    """One-time migration helper for resume states created before index tracking."""
    for index, (image_path, xml_path) in enumerate(
        zip(image_paths, xml_output_paths)
    ):
        if not is_valid_resume_xml(xml_path, os.path.basename(image_path)):
            return index
    return len(image_paths)


def validate_completed_xml_prefix(xml_output_paths, next_index):
    """Require every XML before the checkpoint to exist and be non-empty."""
    if next_index < 0 or next_index > len(xml_output_paths):
        return False, None, "断点索引超出当前图片列表范围"
    for index in range(next_index):
        xml_path = xml_output_paths[index]
        try:
            file_stat = os.stat(xml_path)
            if not stat.S_ISREG(file_stat.st_mode):
                return False, index, "XML 文件不存在"
            if file_stat.st_size <= 0:
                return False, index, "XML 文件为空"
        except OSError as exc:
            return False, index, f"无法读取 XML：{exc}"
    return True, None, None


class ImageChannel:
    def __init__(self, channel_id):
        self.channel_id = channel_id
        self.source_path = None
        self.source_mode = None
        self.image_paths = []
        self.status_text = "等待选择图片或图片文件夹"
        self.container = None
        self.folder_name_label = None
        self.image_label = None
        self.progress_bar = None


class ModelLoader(QThread):
    loaded = pyqtSignal(object)
    error = pyqtSignal(str)

    def run(self):
        try:
            sys.path.insert(0, PROJECT_ROOT)
            import sam3
            from sam3 import build_sam3_image_model
            from sam3.model.sam3_image_processor import Sam3Processor

            sam3_package_dir = os.path.dirname(sam3.__file__)
            bpe_path = os.path.join(
                sam3_package_dir, "assets", "bpe_simple_vocab_16e6.txt.gz"
            )
            checkpoint_path = MODEL_PATH
            model = build_sam3_image_model(
                bpe_path=bpe_path,
                checkpoint_path=checkpoint_path,
            )
            processor = Sam3Processor(model)
            if torch.cuda.is_available():
                processor.model = processor.model.to("cuda")
                torch.backends.cudnn.benchmark = True
                torch.backends.cuda.matmul.allow_tf32 = True
                torch.backends.cudnn.allow_tf32 = True
            self.loaded.emit(processor)
        except Exception as exc:
            self.error.emit(str(exc))


class ImageProcessor(QThread):
    frame_ready = pyqtSignal(int, np.ndarray, int, int, str)
    progress_ready = pyqtSignal(int, int, int)
    status_msg = pyqtSignal(int, str)
    completed = pyqtSignal(int, int, int, int)
    failed = pyqtSignal(int, str)

    def __init__(
        self,
        channel_id,
        processor,
        mutex,
        text_features_cache,
        image_paths,
        categories,
        confidence,
        min_box_size,
        interval,
        max_images,
        resume_enabled,
        output_dir,
        source_path,
        source_mode,
    ):
        super().__init__()
        self.channel_id = channel_id
        self.processor = processor
        self.mutex = mutex
        self.text_features_cache = text_features_cache
        self.image_paths = list(image_paths)
        self.categories = list(categories)
        self.confidence = confidence
        self.min_box_size = max(1, int(min_box_size))
        self.interval = max(1, int(interval))
        self.max_images = max(0, int(max_images))
        self.resume_enabled = bool(resume_enabled)
        self.output_dir = output_dir
        self.source_path = source_path
        self.source_mode = source_mode
        self._stop_flag = False
        self._paused = False

    @staticmethod
    def deduplicate_detections(boxes, scores, labels, iou_threshold=0.6):
        if len(labels) <= 1:
            return boxes, scores, labels
        try:
            from torchvision.ops import nms

            keep = nms(boxes.float(), scores.float(), iou_threshold)
            keep_list = keep.detach().cpu().tolist()
            return boxes[keep], scores[keep], [labels[index] for index in keep_list]
        except Exception:
            order = list(range(len(labels)))
            order.sort(
                key=lambda index: float(scores[index].item())
                if hasattr(scores[index], "item")
                else float(scores[index]),
                reverse=True,
            )
            kept = []
            for index in order:
                box = boxes[index].detach().cpu().numpy()
                discard = False
                for kept_index in kept:
                    kept_box = boxes[kept_index].detach().cpu().numpy()
                    x0 = max(box[0], kept_box[0])
                    y0 = max(box[1], kept_box[1])
                    x1 = min(box[2], kept_box[2])
                    y1 = min(box[3], kept_box[3])
                    if x1 <= x0 or y1 <= y0:
                        continue
                    intersection = (x1 - x0) * (y1 - y0)
                    area_a = (box[2] - box[0]) * (box[3] - box[1])
                    area_b = (
                        (kept_box[2] - kept_box[0])
                        * (kept_box[3] - kept_box[1])
                    )
                    union = area_a + area_b - intersection
                    if union > 0 and intersection / union > iou_threshold:
                        discard = True
                        break
                if not discard:
                    kept.append(index)
            return (
                boxes[kept],
                scores[kept],
                [labels[index] for index in kept],
            )

    @staticmethod
    def filter_small_detections(boxes, scores, labels, min_box_size):
        """Keep boxes whose width and height both meet the pixel threshold."""
        if boxes is None or len(labels) == 0:
            return None, None, []
        widths = boxes[:, 2] - boxes[:, 0]
        heights = boxes[:, 3] - boxes[:, 1]
        keep = torch.nonzero(
            (widths >= min_box_size) & (heights >= min_box_size),
            as_tuple=False,
        ).flatten()
        if keep.numel() == 0:
            return None, None, []
        keep_list = keep.detach().cpu().tolist()
        return boxes[keep], scores[keep], [labels[index] for index in keep_list]

    @staticmethod
    def draw_annotations(frame, detection):
        if not detection:
            return frame
        annotated = frame.copy()
        palette = [
            (76, 175, 80),
            (33, 150, 243),
            (255, 152, 0),
            (156, 39, 176),
            (244, 67, 54),
            (0, 188, 212),
        ]
        unique_labels = list(dict.fromkeys(detection["labels"]))
        colors = {
            label: palette[index % len(palette)]
            for index, label in enumerate(unique_labels)
        }
        for box, score, label in zip(
            detection["boxes"], detection["scores"], detection["labels"]
        ):
            rgb = colors.get(label, (0, 255, 0))
            color = (rgb[2], rgb[1], rgb[0])
            x0, y0, x1, y1 = box.detach().cpu().numpy().astype(int)
            cv2.rectangle(annotated, (x0, y0), (x1, y1), color, 2)
            text = f"{label} {float(score):.2f}"
            (text_width, text_height), _ = cv2.getTextSize(
                text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
            )
            label_top = max(0, y0 - text_height - 8)
            cv2.rectangle(
                annotated,
                (x0, label_top),
                (x0 + text_width + 4, y0),
                color,
                -1,
            )
            cv2.putText(
                annotated,
                text,
                (x0 + 2, max(text_height, y0 - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
        return annotated

    def detect(self, frame):
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(frame_rgb)
        all_boxes = []
        all_scores = []
        all_labels = []

        with QMutexLocker(self.mutex):
            with torch.inference_mode():
                with torch.amp.autocast(
                    "cuda", enabled=torch.cuda.is_available()
                ):
                    state = self.processor.set_image(pil_image)
                    self.processor.set_confidence_threshold(self.confidence, state)
                    for category in self.categories:
                        if self._stop_flag:
                            break
                        try:
                            if category not in self.text_features_cache:
                                self.text_features_cache[category] = (
                                    self.processor.model.backbone.forward_text(
                                        [category], device=self.processor.device
                                    )
                                )
                            self.processor.reset_all_prompts(state)
                            state["backbone_out"].update(
                                self.text_features_cache[category]
                            )
                            if "geometric_prompt" not in state:
                                state["geometric_prompt"] = (
                                    self.processor.model._get_dummy_prompt()
                                )
                            result = self.processor._forward_grounding(state)
                        except Exception:
                            result = self.processor.set_text_prompt(category, state)

                        boxes = result.get("boxes")
                        scores = result.get("scores")
                        if boxes is not None and scores is not None and len(boxes) > 0:
                            all_boxes.append(boxes)
                            all_scores.append(scores)
                            all_labels.extend([category] * len(boxes))

        if not all_boxes:
            return None
        boxes = torch.cat(all_boxes, dim=0)
        scores = torch.cat(all_scores, dim=0)
        boxes, scores, all_labels = self.filter_small_detections(
            boxes,
            scores,
            all_labels,
            self.min_box_size,
        )
        if boxes is None:
            return None
        boxes, scores, labels = self.deduplicate_detections(
            boxes, scores, all_labels
        )
        return {"boxes": boxes, "scores": scores, "labels": labels}

    def run(self):
        selected_paths = select_image_paths(
            self.image_paths,
            self.interval,
            self.max_images,
        )
        total = len(selected_paths)
        xml_output_paths = build_xml_output_paths(
            selected_paths,
            self.source_path,
            self.source_mode,
            self.output_dir,
        )
        resume_config = build_resume_config(
            selected_paths,
            self.source_path,
            self.source_mode,
            self.output_dir,
            self.categories,
            self.confidence,
            self.min_box_size,
            self.interval,
            self.max_images,
        )
        previous_state = load_resume_state(self.output_dir)
        can_resume = bool(
            self.resume_enabled
            and previous_state
            and previous_state.get("version") in (1, 2)
            and previous_state.get("config") == resume_config
        )
        start_index = 0
        resume_validation_error = None
        if can_resume and previous_state.get("version") == 2:
            try:
                start_index = int(previous_state.get("next_index", 0))
            except (TypeError, ValueError):
                start_index = 0
            start_index = min(max(0, start_index), total)
            prefix_valid, invalid_index, invalid_reason = (
                validate_completed_xml_prefix(
                    xml_output_paths, start_index
                )
            )
            if not prefix_valid:
                can_resume = False
                start_index = 0
                position = (
                    "未知位置"
                    if invalid_index is None
                    else f"第 {invalid_index + 1} 张"
                )
                resume_validation_error = (
                    f"断点恢复条件不满足：{position}的 {invalid_reason}，"
                    "将从头开始检测"
                )
        elif can_resume:
            start_index = find_first_unfinished_index(
                selected_paths, xml_output_paths
            )

        os.makedirs(self.output_dir, exist_ok=True)
        saved_count = 0
        skipped_count = 0
        resumed_count = start_index
        next_index = start_index

        try:
            save_resume_state(
                self.output_dir,
                resume_config,
                next_index=next_index,
                completed=False,
            )
            if resume_validation_error:
                self.status_msg.emit(
                    self.channel_id, resume_validation_error
                )
            elif start_index >= total and total > 0:
                self.status_msg.emit(
                    self.channel_id,
                    f"断点记录显示 {total} 张图片均已处理，无需重复检测",
                )
                self.progress_ready.emit(self.channel_id, total, total)
            elif start_index > 0:
                self.status_msg.emit(
                    self.channel_id,
                    f"断点恢复成功：直接从第 {start_index + 1}/{total} 张图片继续检测",
                )
                self.progress_ready.emit(
                    self.channel_id, start_index, total
                )
            elif can_resume and total == 0:
                self.status_msg.emit(self.channel_id, "当前任务没有待处理图片")

            for index in range(start_index, total):
                image_path = selected_paths[index]
                xml_output_path = xml_output_paths[index]
                if self._stop_flag:
                    break
                while self._paused and not self._stop_flag:
                    self.msleep(100)
                if self._stop_flag:
                    break

                self.status_msg.emit(
                    self.channel_id,
                    f"正在检测 {index + 1}/{total}：{os.path.basename(image_path)}",
                )
                frame = read_image(image_path)
                if frame is None:
                    skipped_count += 1
                    self.progress_ready.emit(self.channel_id, index + 1, total)
                    if self.resume_enabled:
                        save_resume_state(
                            self.output_dir,
                            resume_config,
                            next_index=next_index,
                            completed=False,
                        )
                        self.failed.emit(
                            self.channel_id,
                            f"第 {index + 1} 张图片无法读取，断点保留在该位置：\n"
                            f"{image_path}\n\n"
                            "请修复、替换或移除该图片后重新开始。",
                        )
                        return
                    next_index = index + 1
                    save_resume_state(
                        self.output_dir,
                        resume_config,
                        next_index=next_index,
                        completed=False,
                    )
                    continue

                detection = self.detect(frame)
                if self._stop_flag:
                    break
                xml_dir = os.path.dirname(xml_output_path)
                os.makedirs(xml_dir, exist_ok=True)
                boxes = detection["boxes"] if detection else None
                labels = detection["labels"] if detection else None
                save_voc_detection_xml(
                    xml_output_path,
                    os.path.basename(image_path),
                    frame.shape,
                    boxes,
                    labels,
                    os.path.basename(os.path.dirname(image_path)),
                )
                saved_count += 1
                next_index = index + 1
                save_resume_state(
                    self.output_dir,
                    resume_config,
                    next_index=next_index,
                    completed=False,
                )

                annotated = self.draw_annotations(frame, detection)
                preview = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
                self.frame_ready.emit(
                    self.channel_id,
                    preview,
                    index + 1,
                    total,
                    os.path.basename(image_path),
                )

            save_resume_state(
                self.output_dir,
                resume_config,
                next_index=next_index,
                completed=not self._stop_flag and next_index >= total,
            )
            self.completed.emit(
                self.channel_id,
                saved_count,
                skipped_count,
                resumed_count,
            )
        except Exception as exc:
            self.failed.emit(self.channel_id, str(exc))

    def stop(self):
        self._stop_flag = True

    def toggle_pause(self):
        self._paused = not self._paused
        return self._paused


class YOLODataImageUIApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("图片目标检测与 VOC 数据集生成器（SAM3）")
        self.setGeometry(100, 80, 1600, 950)
        self.channels = [ImageChannel(0)]
        self.selected_channel_idx = 0
        self.process_threads = {}
        self.inference_mutex = QMutex()
        self.output_dir = None
        self.processor = None
        self.text_features_cache = {}
        self.models_ready = False
        self.model_loader = None
        self.latest_frames = [None] * len(self.channels)

        self.setup_ui()
        self.apply_stylesheet()
        self.select_channel(0)
        self.init_model()

    def init_model(self):
        self.models_ready = False
        self.model_loader = ModelLoader()
        self.model_loader.loaded.connect(self.on_model_loaded)
        self.model_loader.error.connect(self.on_model_load_error)
        self.model_loader.finished.connect(self.on_model_loader_finished)
        self.model_loader.start()
        self.status_label.setText("正在后台加载 SAM3 模型，请稍候……")
        self.update_control_buttons()

    def on_model_loaded(self, processor):
        self.processor = processor
        self.text_features_cache.clear()
        self.models_ready = True
        channel = self.channels[self.selected_channel_idx]
        self.status_label.setText(
            f"<b>当前任务</b><br>{channel.status_text}<br>模型加载完成"
        )
        self.update_control_buttons()

    def on_model_load_error(self, message):
        self.models_ready = False
        self.update_control_buttons()
        QMessageBox.critical(self, "模型加载失败", message)

    def on_model_loader_finished(self):
        self.model_loader = None

    def setup_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root_layout = QHBoxLayout(central)
        root_layout.setContentsMargins(10, 10, 10, 10)
        splitter = QSplitter(Qt.Horizontal)

        left_panel = QWidget()
        left_panel.setMinimumWidth(390)
        left_layout = QVBoxLayout(left_panel)
        left_layout.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setStyleSheet("QScrollArea { border: none; }")
        scroll_content = QWidget()
        controls = QVBoxLayout(scroll_content)
        controls.setSpacing(12)
        controls.setContentsMargins(15, 15, 15, 15)

        self.status_label = QLabel("请选择单张图片或图片文件夹")
        self.status_label.setObjectName("statusLabel")
        self.status_label.setWordWrap(True)
        self.status_label.setMinimumHeight(55)
        controls.addWidget(self.status_label)

        source_group = QGroupBox("图片来源")
        source_layout = QVBoxLayout(source_group)
        self.open_button = QPushButton("选择图片文件夹")
        self.open_button.setObjectName("actionBtn")
        self.open_button.setMinimumHeight(44)
        self.open_button.clicked.connect(self.choose_image_folder)
        self.file_button = QPushButton("选择单张图片")
        self.file_button.setObjectName("actionBtn")
        self.file_button.setMinimumHeight(44)
        self.file_button.clicked.connect(self.choose_image_file)
        self.source_info_label = QLabel("尚未选择图片或文件夹")
        self.source_info_label.setWordWrap(True)
        source_layout.addWidget(self.open_button)
        source_layout.addWidget(self.file_button)
        source_layout.addWidget(self.source_info_label)
        controls.addWidget(source_group)

        output_group = QGroupBox("VOC XML 保存目录")
        output_layout = QVBoxLayout(output_group)
        self.output_button = QPushButton("选择保存文件夹")
        self.output_button.setMinimumHeight(44)
        self.output_button.clicked.connect(self.choose_output_folder)
        self.output_info_label = QLabel("尚未选择保存文件夹")
        self.output_info_label.setWordWrap(True)
        output_layout.addWidget(self.output_button)
        output_layout.addWidget(self.output_info_label)
        controls.addWidget(output_group)

        detection_group = QGroupBox("语义目标检测设置")
        detection_layout = QVBoxLayout(detection_group)
        detection_layout.addWidget(QLabel("检测语义（每行一个，或使用逗号分隔）："))
        self.categories_edit = QPlainTextEdit("\n".join(DEFAULT_CATEGORIES))
        self.categories_edit.setMinimumHeight(125)
        detection_layout.addWidget(self.categories_edit)
        parameters = QGridLayout()
        parameters.addWidget(QLabel("置信度："), 0, 0)
        self.confidence_spin = QDoubleSpinBox()
        self.confidence_spin.setRange(0.05, 1.0)
        self.confidence_spin.setSingleStep(0.05)
        self.confidence_spin.setValue(0.60)
        parameters.addWidget(self.confidence_spin, 0, 1)
        parameters.addWidget(QLabel("最小检测框尺寸："), 1, 0)
        self.min_box_size_spin = QSpinBox()
        self.min_box_size_spin.setRange(1, 10000)
        self.min_box_size_spin.setValue(20)
        self.min_box_size_spin.setSuffix(" px")
        self.min_box_size_spin.setToolTip(
            "检测框的宽度和高度都达到该值时才写入 XML"
        )
        parameters.addWidget(self.min_box_size_spin, 1, 1)
        parameters.addWidget(QLabel("图片间隔："), 2, 0)
        self.interval_spin = QSpinBox()
        self.interval_spin.setRange(1, 10000)
        self.interval_spin.setValue(1)
        self.interval_spin.setToolTip("1 表示检测每张图片，2 表示每隔一张检测一张")
        parameters.addWidget(self.interval_spin, 2, 1)
        parameters.addWidget(QLabel("处理图片数量："), 3, 0)
        self.max_images_spin = QSpinBox()
        self.max_images_spin.setRange(0, 2147483647)
        self.max_images_spin.setValue(0)
        self.max_images_spin.setSpecialValueText("全部处理")
        self.max_images_spin.setSuffix(" 张")
        self.max_images_spin.setToolTip(
            "保持“全部处理”则处理所有图片；输入数量后按当前排序从前往后处理"
        )
        parameters.addWidget(self.max_images_spin, 3, 1)
        detection_layout.addLayout(parameters)

        self.resume_checkbox = QCheckBox("启用断点恢复（相同目录和检测参数）")
        self.resume_checkbox.setChecked(False)
        self.resume_checkbox.setToolTip(
            "仅当前序 XML 全部存在时跳到第一张未处理图片；否则从头检测"
        )
        detection_layout.addWidget(self.resume_checkbox)

        self.start_button = QPushButton("开始检测")
        self.start_button.setObjectName("startBtn")
        self.start_button.setMinimumHeight(44)
        self.start_button.clicked.connect(self.toggle_detection)
        self.pause_button = QPushButton("暂停处理")
        self.pause_button.setMinimumHeight(44)
        self.pause_button.clicked.connect(self.toggle_pause)
        self.pause_button.setEnabled(False)
        detection_layout.addWidget(self.start_button)
        detection_layout.addWidget(self.pause_button)
        controls.addWidget(detection_group)
        controls.addStretch()
        scroll.setWidget(scroll_content)
        left_layout.addWidget(scroll)
        splitter.addWidget(left_panel)

        right_panel = QFrame()
        right_panel.setStyleSheet(
            "background-color: #f0f2f5; border-radius: 8px;"
        )
        right_layout = QVBoxLayout(right_panel)
        self.grid_layout = QGridLayout()
        self.grid_layout.setSpacing(10)
        right_layout.addLayout(self.grid_layout)

        for index, channel in enumerate(self.channels):
            container = QFrame()
            container.mouseDoubleClickEvent = (
                lambda event, value=index: self.select_channel(value)
            )
            container_layout = QVBoxLayout(container)
            container_layout.setContentsMargins(5, 5, 5, 5)
            header = QWidget()
            header_layout = QHBoxLayout(header)
            header_layout.setContentsMargins(5, 2, 5, 2)
            title = QLabel("检测预览")
            title.setStyleSheet("font-weight: bold; border: none;")
            folder_name = QLabel("")
            folder_name.setStyleSheet(
                "color: #2196F3; font-weight: bold; border: none;"
            )
            close_button = QPushButton("×")
            close_button.setFixedSize(26, 26)
            close_button.clicked.connect(
                lambda checked=False, value=index: self.close_channel(value)
            )
            header_layout.addWidget(title)
            header_layout.addWidget(folder_name)
            header_layout.addStretch()
            header_layout.addWidget(close_button)

            image_label = QLabel("等待选择图片或图片文件夹")
            image_label.setAlignment(Qt.AlignCenter)
            image_label.setMinimumSize(320, 180)
            image_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
            image_label.setStyleSheet(
                "background: #1a1a1a; color: #aaa; border: none;"
            )
            image_label.mouseDoubleClickEvent = (
                lambda event, value=index: self.select_channel(value)
            )
            progress = QProgressBar()
            progress.setFixedHeight(12)
            progress.setTextVisible(False)
            container_layout.addWidget(header)
            container_layout.addWidget(image_label, 1)
            container_layout.addWidget(progress)

            channel.container = container
            channel.folder_name_label = folder_name
            channel.image_label = image_label
            channel.progress_bar = progress

        splitter.addWidget(right_panel)
        splitter.setStretchFactor(1, 4)
        root_layout.addWidget(splitter)
        self.update_grid_display()

    def apply_stylesheet(self):
        self.setStyleSheet(
            """
            QMainWindow { background-color: #f5f7f9; }
            QGroupBox {
                font-weight: bold; border: 2px solid #e0e4e8;
                border-radius: 8px; margin-top: 12px; padding-top: 20px;
                background: white;
            }
            QGroupBox::title { subcontrol-origin: margin; left: 15px; padding: 0 5px; }
            QPushButton { border-radius: 6px; font-weight: bold; }
            QPushButton#actionBtn { background: #2196F3; color: white; border: none; }
            QPushButton#startBtn { background: #4CAF50; color: white; border: none; }
            QLabel#statusLabel {
                background: white; border: 2px solid #e0e0e0;
                border-radius: 6px; padding: 12px;
            }
            QDoubleSpinBox, QSpinBox, QPlainTextEdit {
                border: 2px solid #e0e0e0; border-radius: 6px; padding: 5px;
            }
            QProgressBar { border: 1px solid #dcdfe6; background: #f0f2f5; }
            QProgressBar::chunk { background: #409EFF; }
            """
        )

    def parse_categories(self):
        text = self.categories_edit.toPlainText()
        values = re.split(r"[,，;；\n\r]+", text)
        categories = []
        for value in values:
            category = value.strip()
            if category and category not in categories:
                categories.append(category)
        return categories

    def select_channel(self, index):
        self.selected_channel_idx = index
        for channel_index, channel in enumerate(self.channels):
            if channel_index == index:
                channel.container.setStyleSheet(
                    "QFrame { border: 3px solid #2196F3; border-radius: 5px; "
                    "background: #e3f2fd; }"
                )
            else:
                channel.container.setStyleSheet(
                    "QFrame { border: 2px solid #ccc; border-radius: 5px; "
                    "background: white; }"
                )
        channel = self.channels[index]
        if channel.source_path:
            if channel.source_mode == "file":
                self.source_info_label.setText(f"单张图片：\n{channel.source_path}")
            else:
                self.source_info_label.setText(
                    f"图片文件夹：\n{channel.source_path}\n"
                    f"共发现 {len(channel.image_paths)} 张图片"
                )
        else:
            self.source_info_label.setText("尚未选择图片或文件夹")
        self.status_label.setText(
            f"<b>当前任务</b><br>{channel.status_text}"
        )
        self.update_control_buttons()

    def update_grid_display(self):
        visible = [channel for channel in self.channels if channel.source_path]
        for item_index in reversed(range(self.grid_layout.count())):
            item = self.grid_layout.itemAt(item_index)
            if item.widget():
                item.widget().hide()
                self.grid_layout.removeWidget(item.widget())
        if not visible:
            visible = [self.channels[self.selected_channel_idx]]
        if len(visible) == 1:
            self.grid_layout.addWidget(visible[0].container, 0, 0)
        elif len(visible) == 2:
            for index, channel in enumerate(visible):
                self.grid_layout.addWidget(channel.container, 0, index)
        else:
            for index, channel in enumerate(visible):
                self.grid_layout.addWidget(channel.container, index // 2, index % 2)
        for channel in visible:
            channel.container.show()

    def choose_image_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "选择图片文件夹")
        if not folder:
            return
        image_paths = find_images(folder)
        if not image_paths:
            QMessageBox.warning(
                self,
                "没有图片",
                "所选文件夹及其子文件夹中没有找到支持的图片。",
            )
            return
        self.set_channel_source(folder, image_paths, "folder")

    def choose_image_file(self):
        extensions = " ".join(f"*{ext}" for ext in sorted(SUPPORTED_IMAGE_EXTENSIONS))
        image_path, _ = QFileDialog.getOpenFileName(
            self,
            "选择单张图片",
            "",
            f"图片文件 ({extensions});;所有文件 (*)",
        )
        if not image_path:
            return
        preview = read_image(image_path)
        if preview is None:
            QMessageBox.warning(self, "无法读取", "所选文件不是有效或受支持的图片。")
            return
        self.set_channel_source(image_path, [image_path], "file", preview)

    def set_channel_source(self, source_path, image_paths, source_mode, preview=None):
        channel = self.channels[self.selected_channel_idx]
        channel.source_path = source_path
        channel.source_mode = source_mode
        channel.image_paths = image_paths
        if source_mode == "file":
            channel.status_text = "已选择单张图片，等待检测"
        else:
            channel.status_text = f"已读取 {len(image_paths)} 张图片，等待检测"
        channel.folder_name_label.setText(os.path.basename(source_path) or source_path)
        channel.progress_bar.setMaximum(len(image_paths))
        channel.progress_bar.setValue(0)
        if preview is None:
            preview = read_image(image_paths[0])
        if preview is not None:
            self.update_image_label(
                channel.channel_id, cv2.cvtColor(preview, cv2.COLOR_BGR2RGB)
            )
        if source_mode == "file":
            self.source_info_label.setText(f"单张图片：\n{source_path}")
        else:
            self.source_info_label.setText(
                f"图片文件夹：\n{source_path}\n"
                f"共发现 {len(image_paths)} 张图片（包含子文件夹）"
            )
        self.status_label.setText(
            f"<b>当前任务</b><br>{channel.status_text}"
        )
        self.update_grid_display()
        self.update_control_buttons()

    def choose_output_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "选择结果保存文件夹")
        if folder:
            self.output_dir = folder
            self.output_info_label.setText(
                f"{folder}\n根目录图片的 XML 将直接保存在这里；"
                "源图片位于子文件夹时，将按原相对目录创建子文件夹。"
            )

    def toggle_detection(self):
        index = self.selected_channel_idx
        channel = self.channels[index]
        thread = self.process_threads.get(index)
        if thread and thread.isRunning():
            thread.stop()
            channel.status_text = "正在停止，等待当前图片处理和保存完成……"
            self.status_label.setText(
                f"<b>当前任务</b><br>{channel.status_text}"
            )
            return
        if not self.models_ready:
            QMessageBox.warning(self, "请稍候", "SAM3 模型尚未加载完成。")
            return
        if not channel.image_paths:
            QMessageBox.warning(self, "缺少输入", "请先选择单张图片或图片文件夹。")
            return
        if not self.output_dir:
            QMessageBox.warning(self, "缺少输出", "请先选择结果保存文件夹。")
            return
        categories = self.parse_categories()
        if not categories:
            QMessageBox.warning(self, "缺少语义", "请至少输入一个检测语义。")
            return
        selected_count = len(
            select_image_paths(
                channel.image_paths,
                self.interval_spin.value(),
                self.max_images_spin.value(),
            )
        )
        channel.progress_bar.setMaximum(max(1, selected_count))
        channel.progress_bar.setValue(0)
        channel.status_text = f"开始检测，XML 将保存到 {self.output_dir}"
        self.status_label.setText(
            f"<b>当前任务</b><br>{channel.status_text}"
        )
        thread = ImageProcessor(
            channel_id=index,
            processor=self.processor,
            mutex=self.inference_mutex,
            text_features_cache=self.text_features_cache,
            image_paths=channel.image_paths,
            categories=categories,
            confidence=self.confidence_spin.value(),
            min_box_size=self.min_box_size_spin.value(),
            interval=self.interval_spin.value(),
            max_images=self.max_images_spin.value(),
            resume_enabled=self.resume_checkbox.isChecked(),
            output_dir=self.output_dir,
            source_path=channel.source_path,
            source_mode=channel.source_mode,
        )
        thread.frame_ready.connect(self.on_frame_ready)
        thread.progress_ready.connect(self.on_progress_ready)
        thread.status_msg.connect(self.on_status_message)
        thread.completed.connect(self.on_completed)
        thread.failed.connect(self.on_failed)
        thread.finished.connect(
            lambda channel_id=index: self.on_thread_finished(channel_id)
        )
        self.process_threads[index] = thread
        thread.start()
        self.update_control_buttons()

    def toggle_pause(self):
        thread = self.process_threads.get(self.selected_channel_idx)
        if not thread or not thread.isRunning():
            return
        paused = thread.toggle_pause()
        self.pause_button.setText("继续处理" if paused else "暂停处理")
        channel = self.channels[self.selected_channel_idx]
        channel.status_text = "已请求暂停" if paused else "继续处理中……"
        self.status_label.setText(
            f"<b>当前任务</b><br>{channel.status_text}"
        )

    def update_control_buttons(self):
        index = self.selected_channel_idx
        thread = self.process_threads.get(index)
        running = bool(thread and thread.isRunning())
        self.start_button.setText(
            "停止检测" if running else "开始检测"
        )
        self.start_button.setEnabled(self.models_ready or running)
        self.pause_button.setEnabled(running)
        if not running:
            self.pause_button.setText("暂停处理")
        self.open_button.setEnabled(not running)
        self.file_button.setEnabled(not running)

    def on_frame_ready(self, channel_id, image, current, total, file_name):
        self.latest_frames[channel_id] = image
        self.update_image_label(channel_id, image)
        self.channels[channel_id].progress_bar.setMaximum(max(1, total))
        self.channels[channel_id].progress_bar.setValue(current)

    def on_progress_ready(self, channel_id, current, total):
        self.channels[channel_id].progress_bar.setMaximum(max(1, total))
        self.channels[channel_id].progress_bar.setValue(current)

    def update_image_label(self, channel_id, image):
        channel = self.channels[channel_id]
        height, width, channels = image.shape
        bytes_per_line = width * channels
        q_image = QImage(
            image.data,
            width,
            height,
            bytes_per_line,
            QImage.Format_RGB888,
        ).copy()
        pixmap = QPixmap.fromImage(q_image).scaled(
            channel.image_label.size(),
            Qt.KeepAspectRatio,
            Qt.FastTransformation,
        )
        channel.image_label.setPixmap(pixmap)

    def on_status_message(self, channel_id, message):
        channel = self.channels[channel_id]
        channel.status_text = message
        if channel_id == self.selected_channel_idx:
            self.status_label.setText(
                f"<b>当前任务</b><br>{message}"
            )

    def on_completed(
        self, channel_id, saved_count, skipped_count, resumed_count
    ):
        channel = self.channels[channel_id]
        thread = self.process_threads.get(channel_id)
        action = "处理已停止" if thread and thread._stop_flag else "图片处理完成"
        channel.status_text = (
            f"{action}：生成 {saved_count} 个 XML，"
            f"断点恢复跳过已完成进度 {resumed_count} 张，"
            f"跳过损坏/不可读图片 {skipped_count} 张"
        )
        if channel_id == self.selected_channel_idx:
            self.status_label.setText(
                f"<b>当前任务</b><br>{channel.status_text}"
            )
            self.update_control_buttons()
        QMessageBox.information(self, action, channel.status_text)

    def on_failed(self, channel_id, message):
        channel = self.channels[channel_id]
        channel.status_text = "处理失败"
        if channel_id == self.selected_channel_idx:
            self.update_control_buttons()
        QMessageBox.critical(
            self, "处理失败", f"检测任务发生错误：\n{message}"
        )

    def on_thread_finished(self, channel_id):
        if channel_id == self.selected_channel_idx:
            self.update_control_buttons()

    def close_channel(self, index):
        thread = self.process_threads.get(index)
        if thread and thread.isRunning():
            answer = QMessageBox.question(
                self,
                "确认关闭",
                "检测任务正在处理，是否停止并清空当前输入？",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            if answer != QMessageBox.Yes:
                return
            thread.stop()
        channel = self.channels[index]
        channel.source_path = None
        channel.source_mode = None
        channel.image_paths = []
        channel.status_text = "等待选择图片或图片文件夹"
        channel.folder_name_label.setText("")
        channel.image_label.clear()
        channel.image_label.setText("等待选择图片或图片文件夹")
        channel.progress_bar.setValue(0)
        self.latest_frames[index] = None
        self.select_channel(index)
        self.update_grid_display()

    def closeEvent(self, event):
        for thread in self.process_threads.values():
            if thread.isRunning():
                thread.stop()
                thread.wait()
        if self.model_loader and self.model_loader.isRunning():
            self.model_loader.wait()
        event.accept()


def main():
    app = QApplication(sys.argv)
    app.setFont(QFont("Microsoft YaHei", 9))
    window = YOLODataImageUIApp()
    window.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
