import sys
import time
import cv2
import numpy as np
from PIL import Image
import torch
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel, QFileDialog,
    QGroupBox, QSplitter, QMessageBox, QDoubleSpinBox,
    QScrollArea, QSpinBox, QProgressBar, QFrame, QGridLayout, QSizePolicy,
    QDialog, QDialogButtonBox
)
from PyQt5.QtCore import Qt, QThread, pyqtSignal, QMutex, QMutexLocker
from PyQt5.QtGui import QImage, QPixmap, QFont
import os
import json
from async_voc_saver_fast import AsyncVocSaverFast

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(PROJECT_ROOT, "models", "sam3.pt")
RUNTIME_DIR = os.path.join(PROJECT_ROOT, ".runtime")

QT_INT_MAX = 2147483647


def safe_frame_count(value):
    try:
        frame_count = int(value)
    except Exception:
        return 0
    if frame_count <= 0 or frame_count > QT_INT_MAX:
        return 0
    return frame_count


def format_seconds(seconds):
    seconds = max(0, int(round(seconds)))
    hours = seconds // 3600
    minutes = (seconds % 3600) // 60
    secs = seconds % 60
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


class VideoChannel:
    def __init__(self, channel_id):
        self.channel_id = channel_id
        self.video_path = None
        self.cap = None
        self.total_frames = 0
        self.fps = 0.0
        self.start_frame = 0
        self.end_frame = None
        
        self.container = None
        self.video_label = None
        self.progress_bar = None
        self.status_text = "📤 等待导入"

class ModelLoader(QThread):
    loaded = pyqtSignal(object)
    error = pyqtSignal(str)

    def __init__(self):
        super().__init__()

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
            processor = Sam3Processor(build_sam3_image_model(bpe_path=bpe_path, checkpoint_path=checkpoint_path))
            if torch.cuda.is_available():
                processor.model = processor.model.to("cuda")
                torch.backends.cudnn.benchmark = True
                torch.backends.cuda.matmul.allow_tf32 = True
                torch.backends.cudnn.allow_tf32 = True
            self.loaded.emit(processor)
        except Exception as e:
            self.error.emit(str(e))

class VideoProcessor(QThread):
    frame_ready = pyqtSignal(int, np.ndarray, int, int)
    finished = pyqtSignal(int)
    error = pyqtSignal(int, str)
    status_msg = pyqtSignal(int, str)
    progress_ready = pyqtSignal(int, int, int)

    def __init__(self, channel_id, processor, mutex, text_features_cache, video_path, categories, confidence, interval, output_dir, vid_id, start_frame=0, end_frame=None):
        super().__init__()
        self.channel_id = channel_id
        self.processor = processor
        self.mutex = mutex
        self.text_features_cache = text_features_cache
        self.video_path = video_path
        self.categories = categories
        self.confidence = confidence
        self.interval_frames = max(1, interval)
        self.output_dir = output_dir
        self.vid_id = vid_id
        self.start_frame = max(0, int(start_frame or 0))
        self.end_frame = int(end_frame) if end_frame is not None else None
        self._stop_flag = False
        self._paused = False
        self.saver = AsyncVocSaverFast()

    def deduplicate_detections(self, boxes, scores, labels, iou_threshold=0.6):
        if len(labels) <= 1: return boxes, scores, labels
        try:
            from torchvision.ops import nms

            keep_indices = nms(boxes.float(), scores.float(), iou_threshold)
            keep_list = keep_indices.detach().cpu().tolist()
            keep_indices = keep_indices.to(boxes.device)
            return boxes[keep_indices], scores[keep_indices], [labels[idx] for idx in keep_list]
        except Exception:
            indices = list(range(len(labels)))
            indices.sort(key=lambda i: float(scores[i]) if hasattr(scores[i], "item") else scores[i], reverse=True)
            keep_indices = []
            for i in indices:
                box_i = boxes[i].cpu().numpy()
                discard = False
                for k in keep_indices:
                    box_k = boxes[k].cpu().numpy()
                    inter_x0, inter_y0 = max(box_i[0], box_k[0]), max(box_i[1], box_k[1])
                    inter_x1, inter_y1 = min(box_i[2], box_k[2]), min(box_i[3], box_k[3])
                    if inter_x1 > inter_x0 and inter_y1 > inter_y0:
                        inter_area = (inter_x1 - inter_x0) * (inter_y1 - inter_y0)
                        area_i = (box_i[2] - box_i[0]) * (box_i[3] - box_i[1])
                        area_k = (box_k[2] - box_k[0]) * (box_k[3] - box_k[1])
                        if inter_area / float(area_i + area_k - inter_area) > iou_threshold:
                            discard = True; break
                if not discard: keep_indices.append(i)
            return boxes[keep_indices], scores[keep_indices], [labels[idx] for idx in keep_indices]

    def draw_annotations(self, frame, detection):
        if not detection: return frame
        annotated = frame.copy()
        boxes, scores, labels = detection["boxes"], detection["scores"], detection["labels"]
        unique_labels = list(dict.fromkeys(labels))
        palette = [(76, 175, 80), (33, 150, 243), (255, 152, 0), (156, 39, 176), (244, 67, 54), (0, 188, 212)]
        label_color_map = {lbl: palette[i % len(palette)] for i, lbl in enumerate(unique_labels)}
            
        for i, (box, score, label) in enumerate(zip(boxes, scores, labels)):
            color = label_color_map.get(label, (0, 255, 0))
            color_bgr = (color[2], color[1], color[0])
            x0, y0, x1, y1 = box.cpu().numpy().astype(int)
            cv2.rectangle(annotated, (x0, y0), (x1, y1), color_bgr, 2)
            text = f"{label} {score:.2f}"
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(annotated, (x0, y0 - th - 8), (x0 + tw + 4, y0), color_bgr, -1)
            cv2.putText(annotated, text, (x0 + 2, y0 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        return annotated

    def run(self):
        cap = cv2.VideoCapture(self.video_path)
        if not cap.isOpened():
            self.error.emit(self.channel_id, "无法打开视频文件")
            return
            
        total_frames = safe_frame_count(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames > 0:
            start_frame = min(self.start_frame, total_frames - 1)
            end_frame = total_frames - 1 if self.end_frame is None else min(max(self.end_frame, start_frame), total_frames - 1)
        else:
            start_frame = self.start_frame
            end_frame = self.end_frame

        if start_frame > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

        frame_idx, next_detect_frame, current_detection = start_frame, start_frame, None
        
        vid_base_dir = os.path.join(self.output_dir, self.vid_id)
        img_dir = os.path.join(vid_base_dir, "images")
        lbl_dir = os.path.join(vid_base_dir, "labels")
        os.makedirs(img_dir, exist_ok=True)
        os.makedirs(lbl_dir, exist_ok=True)
        
        try:
            self.saver.start()
            while not self._stop_flag:
                while self._paused and not self._stop_flag: self.msleep(100)
                if self._stop_flag: break
                if end_frame is not None and frame_idx > end_frame: break
                
                ret, frame = cap.read()
                if not ret: break
                
                detected_this_frame = False
                if frame_idx == next_detect_frame:
                    detected_this_frame = True
                    queue_msg = f" 保存队列:{self.saver.qsize()}/{self.saver.max_queue_size}"
                    if self.saver.is_near_full():
                        queue_msg += " 写盘偏慢"
                    self.status_msg.emit(self.channel_id, f"正在处理第 {frame_idx}/{total_frames} 帧...")
                    self.status_msg.emit(self.channel_id, f"正在处理第 {frame_idx}/{total_frames} 帧...{queue_msg}")
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    pil_img = Image.fromarray(frame_rgb)
                    
                    if self._stop_flag: break
                    while self._paused and not self._stop_flag: self.msleep(50)
                    if self._stop_flag: break
                    cumulative_boxes, cumulative_scores, cumulative_labels = [], [], []
                    with QMutexLocker(self.mutex):
                        with torch.inference_mode():
                            with torch.amp.autocast("cuda", enabled=torch.cuda.is_available()):
                                state = self.processor.set_image(pil_img)
                                self.processor.set_confidence_threshold(self.confidence, state)
                                
                                for cat in self.categories:
                                    if self._stop_flag: break
                                    try:
                                        if cat not in self.text_features_cache:
                                            self.text_features_cache[cat] = self.processor.model.backbone.forward_text(
                                                [cat], device=self.processor.device
                                            )
                                        self.processor.reset_all_prompts(state)
                                        state["backbone_out"].update(self.text_features_cache[cat])
                                        if "geometric_prompt" not in state:
                                            state["geometric_prompt"] = self.processor.model._get_dummy_prompt()
                                        temp_state = self.processor._forward_grounding(state)
                                    except Exception:
                                        temp_state = self.processor.set_text_prompt(cat, state)

                                    boxes = temp_state.get("boxes")
                                    scores = temp_state.get("scores")
                                    if boxes is not None and scores is not None and len(boxes) > 0:
                                        cumulative_boxes.append(boxes)
                                        cumulative_scores.append(scores)
                                        cumulative_labels.extend([cat] * len(boxes))
                                
                    if cumulative_boxes:
                        all_boxes = torch.cat(cumulative_boxes, dim=0)
                        all_scores = torch.cat(cumulative_scores, dim=0)
                        b, s, l = self.deduplicate_detections(all_boxes, all_scores, cumulative_labels)
                        current_detection = {"boxes": b, "scores": s, "labels": l}
                    else:
                        current_detection = None
                    
                    # 1. 保存截取到的视频图片 (原始图片)
                    img_filename = f"{self.vid_id}_{frame_idx:06d}.jpg"
                    img_path = os.path.join(img_dir, img_filename)
                    
                    # 2. 保存各对应视频帧图片的xml文件 (VOC格式)
                    xml_filename = f"{self.vid_id}_{frame_idx:06d}.xml"
                    xml_path = os.path.join(lbl_dir, xml_filename)
                    boxes = current_detection["boxes"] if current_detection else None
                    labels = current_detection["labels"] if current_detection else None
                    self.saver.enqueue(img_path, frame, xml_path, img_filename, frame.shape, boxes, labels)
                        
                    next_detect_frame += self.interval_frames
                    
                if detected_this_frame:
                    annotated_frame = self.draw_annotations(frame, current_detection)
                    self.frame_ready.emit(self.channel_id, cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB), frame_idx, total_frames)
                elif frame_idx % 2 == 0:
                    self.progress_ready.emit(self.channel_id, frame_idx, total_frames)

                if end_frame is not None and frame_idx >= end_frame:
                    self.status_msg.emit(self.channel_id, f"已到达设置的结束帧 {end_frame}，正在完成保存...")
                    break
                frame_idx += 1
                
            cap.release()
            self.saver.finish()
            if self.saver.errors:
                self.error.emit(self.channel_id, "保存图片/XML失败: " + "; ".join(self.saver.errors[:3]))
                return
            self.finished.emit(self.channel_id)
        except Exception as e:
            cap.release()
            self.saver.finish()
            self.error.emit(self.channel_id, str(e))

    def stop(self):
        self._stop_flag = True

    def toggle_pause(self):
        self._paused = not self._paused
        return self._paused


class YOLODataVideoUIApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("🎬 YOLO Dataset Generator - Boxes Only UI")
        self.setGeometry(100, 100, 1600, 950)
        
        self.fixed_categories = ['car', 'bus', 'truck', 'motorcycle', 'tricycle', 'bicycle']
        
        self.channels = [VideoChannel(i) for i in range(4)]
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

    def _init_model_sync_unused(self):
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
            self.processor = Sam3Processor(build_sam3_image_model(bpe_path=bpe_path, checkpoint_path=checkpoint_path))
        except Exception as e:
            QMessageBox.critical(self, "错误", f"模型加载失败: {str(e)}"); sys.exit(1)

    def init_model(self):
        self.models_ready = False
        self.model_loader = ModelLoader()
        self.model_loader.loaded.connect(self.on_model_loaded)
        self.model_loader.error.connect(self.on_model_load_error)
        self.model_loader.finished.connect(self.on_model_loader_finished)
        self.model_loader.start()
        if hasattr(self, "status_label"):
            self.status_label.setText("正在后台加载 SAM3 模型，请稍候...")
        self.update_control_buttons()

    def on_model_loaded(self, processor):
        self.processor = processor
        self.text_features_cache.clear()
        self.models_ready = True
        ch = self.channels[self.selected_channel_idx]
        self.status_label.setText(f"<b>当前选中通道: {self.selected_channel_idx + 1}</b><br>{ch.status_text}<br>模型加载完成")
        self.update_control_buttons()

    def on_model_load_error(self, msg):
        self.models_ready = False
        self.update_control_buttons()
        QMessageBox.critical(self, "错误", f"模型加载失败: {msg}")

    def on_model_loader_finished(self):
        self.model_loader = None

    def setup_ui(self):
        central = QWidget(); self.setCentralWidget(central)
        layout = QHBoxLayout(central); layout.setContentsMargins(10, 10, 10, 10)
        splitter = QSplitter(Qt.Horizontal)
        
        # --- 左侧面板 ---
        left_panel = QWidget(); left_panel.setMinimumWidth(380)
        left_layout = QVBoxLayout(left_panel); left_layout.setContentsMargins(0, 0, 0, 0)
        
        scroll = QScrollArea(); scroll.setWidgetResizable(True); scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setStyleSheet("QScrollArea { border: none; background-color: transparent; }")
        scroll_content = QWidget(); scroll_layout = QVBoxLayout(scroll_content); scroll_layout.setSpacing(12); scroll_layout.setContentsMargins(15, 15, 15, 15)
        
        # 状态标签
        self.status_label = QLabel("📤 请导入视频开始检测 (YOLO多路并发)")
        self.status_label.setObjectName("statusLabel")
        self.status_label.setWordWrap(True); self.status_label.setMinimumHeight(50)
        scroll_layout.addWidget(self.status_label)

        # 通道选择
        channel_group = QGroupBox("📺 通道选择")
        channel_layout = QHBoxLayout()
        self.channel_btns = []
        for i in range(4):
            btn = QPushButton(f"{i+1}")
            btn.setCheckable(True)
            btn.setStyleSheet("QPushButton { font-weight: bold; }")
            btn.clicked.connect(lambda checked, idx=i: self.select_channel(idx))
            channel_layout.addWidget(btn)
            self.channel_btns.append(btn)
        channel_group.setLayout(channel_layout); scroll_layout.addWidget(channel_group)

        # 视频源
        video_group = QGroupBox("📁 视频源 (导入至当前选中通道)")
        video_vbox = QVBoxLayout(); video_vbox.setSpacing(8)
        self.open_btn = QPushButton("📂 导入视频")
        self.open_btn.setMinimumHeight(45); self.open_btn.setObjectName("actionBtn")
        self.open_btn.clicked.connect(self.on_open_video)
        video_vbox.addWidget(self.open_btn)
        self.video_info_label = QLabel("未加载文件"); self.video_info_label.setStyleSheet("color: #666; font-size: 13px;")
        video_vbox.addWidget(self.video_info_label)
        self.range_btn = QPushButton("设置检测时间范围")
        self.range_btn.setMinimumHeight(36)
        self.range_btn.clicked.connect(self.on_set_time_range)
        video_vbox.addWidget(self.range_btn)
        self.range_info_label = QLabel("检测范围: 全部视频")
        self.range_info_label.setStyleSheet("color: #666; font-size: 13px;")
        video_vbox.addWidget(self.range_info_label)
        video_group.setLayout(video_vbox); scroll_layout.addWidget(video_group)
        
        # 结果保存设置
        save_group = QGroupBox("💾 全局结果保存设置")
        save_vbox = QVBoxLayout(); save_vbox.setSpacing(8)
        self.save_btn = QPushButton("📂 选择保存文件夹")
        self.save_btn.setMinimumHeight(45)
        self.save_btn.clicked.connect(self.on_choose_save_dir)
        save_vbox.addWidget(self.save_btn)
        self.save_info_label = QLabel("未选择保存文件夹"); self.save_info_label.setStyleSheet("color: #666; font-size: 13px;")
        save_vbox.addWidget(self.save_info_label)
        save_group.setLayout(save_vbox); scroll_layout.addWidget(save_group)

        # 检测设置
        prompt_group = QGroupBox("✨ YOLO 目标检测设置")
        prompt_vbox = QVBoxLayout(); prompt_vbox.setSpacing(10)
        
        prompt_vbox.addWidget(QLabel("💬 固定检测类别:"))
        categories_text = "\n".join([f"• {cat}" for cat in self.fixed_categories])
        self.categories_label = QLabel(categories_text)
        self.categories_label.setStyleSheet("color: #333; font-weight: bold; padding: 10px; background-color: #f0f0f0; border-radius: 5px;")
        prompt_vbox.addWidget(self.categories_label)
        
        params_layout = QGridLayout()
        params_layout.addWidget(QLabel("📊 置信度:"), 0, 0)
        self.conf_spin = QDoubleSpinBox(); self.conf_spin.setRange(0.05, 1.0); self.conf_spin.setValue(0.55); self.conf_spin.setMinimumHeight(32)
        params_layout.addWidget(self.conf_spin, 0, 1)
        
        params_layout.addWidget(QLabel("⏱️ 间隔 (帧):"), 1, 0)
        self.interval_spin = QSpinBox(); self.interval_spin.setRange(1, 10000); self.interval_spin.setValue(15); self.interval_spin.setMinimumHeight(32)
        params_layout.addWidget(self.interval_spin, 1, 1)
        
        prompt_vbox.addLayout(params_layout)
        
        btn_layout = QVBoxLayout(); btn_layout.setSpacing(8)
        self.start_btn = QPushButton("🚀 开始预检测 (当前通道)"); self.start_btn.setMinimumHeight(45); self.start_btn.setObjectName("startBtn"); self.start_btn.clicked.connect(self.toggle_detection)
        self.pause_btn = QPushButton("⏸️ 暂停处理"); self.pause_btn.setMinimumHeight(45); self.pause_btn.setEnabled(False); self.pause_btn.clicked.connect(self.on_pause_clicked)
        btn_layout.addWidget(self.start_btn); btn_layout.addWidget(self.pause_btn)
        prompt_vbox.addLayout(btn_layout)
        prompt_group.setLayout(prompt_vbox); scroll_layout.addWidget(prompt_group)
        
        scroll_layout.addStretch(); scroll.setWidget(scroll_content); left_layout.addWidget(scroll); splitter.addWidget(left_panel)

        # --- 右侧面板 (动态网格) ---
        right_panel = QFrame(); right_panel.setStyleSheet("background-color: #f0f2f5; border-radius: 8px;")
        right_layout = QVBoxLayout(right_panel)
        self.grid_layout = QGridLayout()
        self.grid_layout.setSpacing(10)
        
        for i in range(4):
            ch = self.channels[i]
            container = QFrame()
            container.setObjectName(f"channel_container_{i}")
            container.setStyleSheet("QFrame { border: 2px solid #ccc; border-radius: 5px; background-color: #fff; }")
            container.mouseDoubleClickEvent = lambda event, idx=i: self.select_channel(idx)
            c_layout = QVBoxLayout(container)
            c_layout.setContentsMargins(5, 5, 5, 5)
            
            # 自定义头部
            header = QWidget()
            header_layout = QHBoxLayout(header)
            header_layout.setContentsMargins(5, 2, 5, 2)
            
            title_lbl = QLabel(f"通道 {i+1}")
            title_lbl.setStyleSheet("font-weight: bold; color: #333; font-size: 14px; border: none;")
            header_layout.addWidget(title_lbl)
            
            video_name_lbl = QLabel("")
            video_name_lbl.setStyleSheet("color: #2196F3; font-weight: bold; margin-left: 10px; border: none;")
            header_layout.addWidget(video_name_lbl)
            
            header_layout.addStretch()
            
            close_btn = QPushButton("✕")
            close_btn.setFixedSize(24, 24)
            close_btn.setCursor(Qt.PointingHandCursor)
            close_btn.setStyleSheet("QPushButton { border: none; color: #888; font-weight: bold; font-size: 16px; background: transparent; } QPushButton:hover { color: #f44336; }")
            close_btn.clicked.connect(lambda _, idx=i: self.on_close_channel(idx))
            header_layout.addWidget(close_btn)
            
            lbl = QLabel(f"等待导入")
            lbl.setAlignment(Qt.AlignCenter)
            lbl.setMinimumSize(320, 180)
            lbl.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
            lbl.setStyleSheet("background-color: #1a1a1a; color: #888; border: none; font-size: 16px; border-radius: 4px;")
            lbl.mouseDoubleClickEvent = lambda event, idx=i: self.select_channel(idx)
            
            pbar = QProgressBar()
            pbar.setFixedHeight(8)
            pbar.setTextVisible(False)
            
            c_layout.addWidget(header)
            c_layout.addWidget(lbl, 1)
            c_layout.addWidget(pbar)
            
            ch.container = container
            ch.video_name_label = video_name_lbl
            ch.video_label = lbl
            ch.progress_bar = pbar
            
            container.hide() # 初始全部隐藏
            
        right_layout.addLayout(self.grid_layout)
        splitter.addWidget(right_panel)
        splitter.setStretchFactor(1, 4); layout.addWidget(splitter)
        self.update_grid_display()
    def on_close_channel(self, idx):
        ch = self.channels[idx]
        if idx in self.process_threads and self.process_threads[idx].isRunning():
            reply = QMessageBox.question(self, "提示", f"通道 {idx+1} 正在处理中，确定要停止并关闭吗？", QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
            if reply == QMessageBox.No:
                return
            self.process_threads[idx].stop()
        
        ch.video_path = None
        ch.total_frames = 0
        ch.fps = 0.0
        ch.start_frame = 0
        ch.end_frame = None
        self.latest_frames[idx] = None
        ch.video_name_label.setText("")
        ch.status_text = "📤 等待导入"
        ch.video_label.setText(f"等待导入")
        ch.progress_bar.setValue(0)
        self.update_range_label(ch)
        
        if idx == self.selected_channel_idx:
            # 找到第一个有视频的，或者切回第一个
            next_idx = 0
            for i, c in enumerate(self.channels):
                if c.video_path: next_idx = i; break
            self.select_channel(next_idx)
        else:
            self.update_grid_display()

    def update_grid_display(self):
        visible_channels = [ch for ch in self.channels if ch.video_path is not None]
        
        for i in reversed(range(self.grid_layout.count())):
            item = self.grid_layout.itemAt(i)
            if item.widget(): item.widget().hide(); self.grid_layout.removeWidget(item.widget())
                
        if not visible_channels:
            ch = self.channels[self.selected_channel_idx]
            self.grid_layout.addWidget(ch.container, 0, 0)
            ch.container.show()
            return
            
        n = len(visible_channels)
        if n == 1:
            self.grid_layout.addWidget(visible_channels[0].container, 0, 0)
            visible_channels[0].container.show()
        elif n == 2:
            self.grid_layout.addWidget(visible_channels[0].container, 0, 0)
            self.grid_layout.addWidget(visible_channels[1].container, 0, 1)
            for c in visible_channels: c.container.show()
        else:
            for idx, c in enumerate(visible_channels):
                self.grid_layout.addWidget(c.container, idx // 2, idx % 2)
                c.container.show()

    def apply_stylesheet(self):
        self.setStyleSheet("""
            QMainWindow { background-color: #f5f7f9; }
            QGroupBox { font-weight: bold; border: 2px solid #e0e4e8; border-radius: 8px; margin-top: 12px; padding-top: 20px; background: white; font-size: 14px; }
            QGroupBox::title { subcontrol-origin: margin; left: 15px; padding: 0 5px; color: #34495e; }
            QPushButton { border-radius: 6px; font-weight: bold; font-size: 13px; }
            QPushButton#actionBtn { background-color: #2196F3; color: white; border: none; }
            QPushButton#actionBtn:hover { background-color: #1976D2; }
            QPushButton#startBtn { background-color: #4CAF50; color: white; border: none; }
            QPushButton#startBtn:hover { background-color: #43A047; }
            QPushButton#statusLabel { background-color: white; border: 2px solid #e0e0e0; border-radius: 6px; padding: 12px; color: #2c3e50; font-size: 13px; }
            QProgressBar { border: 1px solid #dcdfe6; border-radius: 12px; text-align: center; background: #f0f2f5; font-weight: bold; }
            QProgressBar::chunk { background-color: #409EFF; border-radius: 11px; }
            QDoubleSpinBox, QSpinBox { border: 2px solid #e0e0e0; border-radius: 6px; padding: 6px; }
            QDoubleSpinBox:focus, QSpinBox:focus { border: 2px solid #2196F3; }
        """)

    def select_channel(self, idx):
        self.selected_channel_idx = idx
        for i, ch in enumerate(self.channels):
            if i == idx:
                ch.container.setStyleSheet("QFrame { border: 3px solid #2196F3; border-radius: 5px; background-color: #e3f2fd; }")
            else:
                ch.container.setStyleSheet("QFrame { border: 2px solid #ccc; border-radius: 5px; background-color: #fff; }")
                
        for i, btn in enumerate(self.channel_btns):
            btn.blockSignals(True)
            if i == idx:
                btn.setStyleSheet("background-color: #2196F3; color: white; border-radius: 4px; font-weight: bold;")
            else:
                btn.setStyleSheet("background-color: #f0f0f0; color: #333; border-radius: 4px; font-weight: bold;")
            btn.blockSignals(False)
            
        ch = self.channels[idx]
        if ch.video_path:
            self.video_info_label.setText(os.path.basename(ch.video_path))
        else:
            self.video_info_label.setText("未加载文件")
            
        self.update_range_label(ch)
        self.update_control_buttons()
        self.status_label.setText(f"<b>当前选中通道: {idx + 1}</b><br>{ch.status_text}")

    def update_control_buttons(self):
        idx = self.selected_channel_idx
        ch = self.channels[idx]
        
        if idx in self.process_threads and self.process_threads[idx].isRunning():
            self.start_btn.setText("🛑 停止检测 (当前通道)")
            self.start_btn.setStyleSheet("background-color: #f44336;")
            self.start_btn.setEnabled(True)
            self.pause_btn.setEnabled(True)
            is_p = self.process_threads[idx]._paused
            self.pause_btn.setText("▶️ 继续处理" if is_p else "⏸️ 暂停处理")
            self.open_btn.setEnabled(False)
            self.range_btn.setEnabled(False)
        else:
            self.start_btn.setText("🚀 开始预检测 (当前通道)")
            self.start_btn.setStyleSheet("")
            self.start_btn.setEnabled(self.models_ready)
            self.pause_btn.setEnabled(False)
            self.pause_btn.setText("⏸️ 暂停处理")
            self.open_btn.setEnabled(True)
            self.range_btn.setEnabled(ch.video_path is not None)

    def on_choose_save_dir(self):
        d = QFileDialog.getExistingDirectory(self, "选择保存结果文件夹")
        if d:
            self.output_dir = d
            self.save_info_label.setText(d)

    def update_range_label(self, ch):
        if not hasattr(self, "range_info_label"):
            return
        if not ch.video_path:
            self.range_info_label.setText("检测范围: 请先导入视频")
            return
        if ch.total_frames <= 0 or ch.fps <= 0:
            self.range_info_label.setText("检测范围: 全部视频")
            return

        start_seconds = ch.start_frame / ch.fps
        end_frame = ch.end_frame if ch.end_frame is not None else ch.total_frames - 1
        end_seconds = min(end_frame + 1, ch.total_frames) / ch.fps

        if ch.start_frame <= 0 and end_frame >= ch.total_frames - 1:
            self.range_info_label.setText(f"检测范围: 全部视频 00:00:00 - {format_seconds(end_seconds)}")
        else:
            self.range_info_label.setText(
                f"检测范围: {format_seconds(start_seconds)} - {format_seconds(end_seconds)}"
            )

    def on_set_time_range(self):
        ch = self.channels[self.selected_channel_idx]
        if not ch.video_path:
            QMessageBox.warning(self, "提示", "请先导入当前通道的视频。")
            return
        if ch.total_frames <= 0 or ch.fps <= 0:
            QMessageBox.warning(self, "提示", "无法读取该视频的帧率或总帧数，建议先重新封装/转码视频后再设置范围。")
            return

        duration_seconds = max(1, int(round(ch.total_frames / ch.fps)))
        current_start = int(round(ch.start_frame / ch.fps))
        current_end_frame = ch.end_frame if ch.end_frame is not None else ch.total_frames - 1
        current_end = int(round(min(current_end_frame + 1, ch.total_frames) / ch.fps))

        dialog = QDialog(self)
        dialog.setWindowTitle("设置检测时间范围")
        layout = QVBoxLayout(dialog)
        layout.addWidget(QLabel(f"视频总时长: {format_seconds(duration_seconds)}"))

        form = QGridLayout()
        start_spin = QSpinBox()
        start_spin.setRange(0, duration_seconds)
        start_spin.setValue(min(current_start, duration_seconds))
        start_spin.setSuffix(" 秒")
        start_spin.setMinimumHeight(32)

        end_spin = QSpinBox()
        end_spin.setRange(1, duration_seconds)
        end_spin.setValue(max(1, min(current_end, duration_seconds)))
        end_spin.setSuffix(" 秒")
        end_spin.setMinimumHeight(32)

        form.addWidget(QLabel("开始时间:"), 0, 0)
        form.addWidget(start_spin, 0, 1)
        form.addWidget(QLabel("结束时间:"), 1, 0)
        form.addWidget(end_spin, 1, 1)
        layout.addLayout(form)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)

        if dialog.exec_() != QDialog.Accepted:
            return

        start_seconds = start_spin.value()
        end_seconds = end_spin.value()
        if end_seconds <= start_seconds:
            QMessageBox.warning(self, "提示", "结束时间必须大于开始时间。")
            return

        ch.start_frame = min(int(start_seconds * ch.fps), ch.total_frames - 1)
        ch.end_frame = min(max(int(end_seconds * ch.fps) - 1, ch.start_frame), ch.total_frames - 1)
        ch.progress_bar.setMaximum(ch.total_frames if ch.total_frames > 0 else 1)
        ch.progress_bar.setValue(ch.start_frame)
        self.update_range_label(ch)

    def get_next_video_id(self):
        with QMutexLocker(self.inference_mutex):
            os.makedirs(RUNTIME_DIR, exist_ok=True)
            json_file = os.path.join(RUNTIME_DIR, "video_counter.json")
            current_id = 0
            if os.path.exists(json_file):
                try:
                    with open(json_file, 'r', encoding='utf-8') as f:
                        data = json.load(f)
                        current_id = data.get("last_video_id", 0)
                except Exception:
                    pass
            
            next_id = current_id + 1
            try:
                with open(json_file, 'w', encoding='utf-8') as f:
                    json.dump({"last_video_id": next_id}, f, indent=4)
            except Exception as e:
                print(f"无法保存 video_counter.json: {e}")
                
            return f"{next_id:04d}"

    def on_open_video(self):
        path, _ = QFileDialog.getOpenFileName(self, "选择视频")
        if path:
            ch = self.channels[self.selected_channel_idx]
            ch.video_path = path
            ch.video_name_label.setText(f"📄 {os.path.basename(path)}")
            self.video_info_label.setText(os.path.basename(path))
            ch.status_text = "✅ 视频已加载，准备预检测。"
            self.status_label.setText(f"<b>当前选中通道: {ch.channel_id + 1}</b><br>{ch.status_text}")
            
            cap = cv2.VideoCapture(path); ret, frame = cap.read()
            if ret:
                ch.fps = float(cap.get(cv2.CAP_PROP_FPS) or 0)
                ch.total_frames = safe_frame_count(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                ch.start_frame = 0
                ch.end_frame = ch.total_frames - 1 if ch.total_frames > 0 else None
                ch.progress_bar.setMaximum(ch.total_frames if ch.total_frames > 0 else 1)
                ch.progress_bar.setValue(0)
                self.update_range_label(ch)
                self.update_video_label(ch.channel_id, cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            cap.release()
            self.update_grid_display()

    def toggle_detection(self):
        idx = self.selected_channel_idx
        ch = self.channels[idx]
        
        if idx in self.process_threads and self.process_threads[idx].isRunning():
            self.process_threads[idx].stop()
            ch.status_text = "正在停止检测..."
            self.status_label.setText(f"<b>当前选中通道: {idx + 1}</b><br>{ch.status_text}")
            self.update_control_buttons()
        else:
            if not self.models_ready:
                QMessageBox.warning(self, "提示", "模型仍在后台加载，请稍候再开始检测。")
                return
            if not ch.video_path:
                QMessageBox.warning(self, "警告", f"通道 {idx+1} 还未导入视频！")
                return
            if not self.output_dir:
                QMessageBox.warning(self, "警告", "请先在全局结果保存设置中选择保存文件夹！")
                return
            
            vid_id = self.get_next_video_id()
            ch.status_text = f"🚀 开始检测，正在生成数据到目录: {vid_id}"
            self.status_label.setText(f"<b>当前选中通道: {idx + 1}</b><br>{ch.status_text}")

            thread = VideoProcessor(
                channel_id=idx,
                processor=self.processor,
                mutex=self.inference_mutex,
                text_features_cache=self.text_features_cache,
                video_path=ch.video_path,
                categories=self.fixed_categories,
                confidence=self.conf_spin.value(),
                interval=self.interval_spin.value(),
                output_dir=self.output_dir,
                vid_id=vid_id,
                start_frame=ch.start_frame,
                end_frame=ch.end_frame
            )
            thread.frame_ready.connect(self.on_frame_ready)
            thread.progress_ready.connect(self.on_progress_ready)
            thread.finished.connect(self.on_finished)
            thread.status_msg.connect(self.on_status_msg)
            thread.error.connect(self.on_error)
            
            self.process_threads[idx] = thread
            thread.start()
            self.update_control_buttons()

    def on_pause_clicked(self):
        idx = self.selected_channel_idx
        if idx in self.process_threads:
            is_paused = self.process_threads[idx].toggle_pause()
            ch = self.channels[idx]
            ch.status_text = "已请求暂停，等待当前推理步骤结束..." if is_paused else "继续处理中..."
            self.status_label.setText(f"<b>当前选中通道: {idx + 1}</b><br>{ch.status_text}")
            self.update_control_buttons()

    def on_frame_ready(self, channel_id, img, cur, total):
        self.latest_frames[channel_id] = img
        self.update_video_label(channel_id, img)
        self.channels[channel_id].progress_bar.setValue(cur + 1)

    def on_progress_ready(self, channel_id, cur, total):
        self.channels[channel_id].progress_bar.setValue(cur + 1)

    def update_video_label(self, channel_id, img):
        ch = self.channels[channel_id]
        h, w, c = img.shape; qimg = QImage(img.data, w, h, w*c, QImage.Format_RGB888)
        ch.video_label.setPixmap(QPixmap.fromImage(qimg).scaled(ch.video_label.size(), Qt.KeepAspectRatio, Qt.FastTransformation))

    def on_status_msg(self, channel_id, msg):
        ch = self.channels[channel_id]
        ch.status_text = msg
        if channel_id == self.selected_channel_idx:
            self.status_label.setText(f"<b>当前选中通道: {channel_id + 1}</b><br>{msg}")

    def on_error(self, channel_id, msg):
        QMessageBox.critical(self, "错误", f"通道 {channel_id+1} 发生错误: {msg}")
        self.on_finished(channel_id)

    def on_finished(self, channel_id):
        ch = self.channels[channel_id]
        ch.status_text = "🎉 视频处理完成"
        if channel_id == self.selected_channel_idx:
            self.status_label.setText(f"<b>当前选中通道: {channel_id + 1}</b><br>{ch.status_text}")
            self.update_control_buttons()
        
        # 提示某某通道视频检测完成
        QMessageBox.information(self, "提示", f"通道 {channel_id + 1} 视频检测完成了！")

    def closeEvent(self, e):
        for th in self.process_threads.values():
            if th.isRunning():
                th.stop()
                th.wait()
        if self.model_loader and self.model_loader.isRunning():
            self.model_loader.wait()
        e.accept()

if __name__ == "__main__":
    app = QApplication(sys.argv); app.setFont(QFont("Microsoft YaHei", 9))
    window = YOLODataVideoUIApp(); window.show(); sys.exit(app.exec_())
