import queue
import threading
from xml.sax.saxutils import escape

import cv2


def _boxes_to_records(img_shape, boxes, labels):
    h, w, _ = img_shape
    if boxes is None or labels is None:
        return []

    if hasattr(boxes, "detach"):
        boxes_iter = boxes.detach().cpu().numpy().astype(int).tolist()
    else:
        boxes_iter = boxes

    records = []
    for box, label in zip(boxes_iter, labels):
        x0, y0, x1, y1 = [int(v) for v in box]
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = min(w, x1), min(h, y1)
        if x1 > x0 and y1 > y0:
            records.append((str(label), x0, y0, x1, y1))
    return records


def save_voc_xml(xml_path, img_filename, img_shape, object_records, folder_name="images"):
    h, w, d = img_shape
    safe_folder_name = escape(str(folder_name))
    safe_img_filename = escape(str(img_filename))
    parts = [
        "<annotation>",
        f"    <folder>{safe_folder_name}</folder>",
        f"    <filename>{safe_img_filename}</filename>",
        "    <size>",
        f"        <width>{w}</width>",
        f"        <height>{h}</height>",
        f"        <depth>{d}</depth>",
        "    </size>",
        "    <segmented>0</segmented>",
    ]

    for label, x0, y0, x1, y1 in object_records:
        safe_label = escape(str(label))
        parts.extend([
            "    <object>",
            f"        <name>{safe_label}</name>",
            "        <pose>Unspecified</pose>",
            "        <truncated>0</truncated>",
            "        <difficult>0</difficult>",
            "        <bndbox>",
            f"            <xmin>{x0}</xmin>",
            f"            <ymin>{y0}</ymin>",
            f"            <xmax>{x1}</xmax>",
            f"            <ymax>{y1}</ymax>",
            "        </bndbox>",
            "    </object>",
        ])

    parts.append("</annotation>")
    with open(xml_path, "w", encoding="utf-8") as f:
        f.write("\n".join(parts))


def save_voc_detection_xml(
    xml_path,
    img_filename,
    img_shape,
    boxes,
    labels,
    folder_name="images",
):
    """Synchronously save one VOC XML from model detection results."""
    object_records = _boxes_to_records(img_shape, boxes, labels)
    save_voc_xml(
        xml_path,
        img_filename,
        img_shape,
        object_records,
        folder_name,
    )


class AsyncVocSaverFast:
    def __init__(self, max_queue_size=256, worker_count=2, jpeg_quality=95, save_images=True):
        self.max_queue_size = max_queue_size
        self.queue = queue.Queue(maxsize=max_queue_size)
        self.errors = []
        self.blocked_puts = 0
        self.worker_count = max(1, worker_count)
        self.save_images = save_images
        self.jpeg_params = [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)]
        self.threads = [
            threading.Thread(target=self._worker, daemon=True)
            for _ in range(self.worker_count)
        ]
        self.started = False

    def start(self):
        if self.started:
            return
        for thread in self.threads:
            thread.start()
        self.started = True

    def enqueue(
        self,
        img_path,
        frame,
        xml_path,
        img_filename,
        img_shape,
        boxes,
        labels,
        xml_folder_name="images",
    ):
        if self.queue.full():
            self.blocked_puts += 1
        object_records = _boxes_to_records(img_shape, boxes, labels)
        frame_data = frame.copy() if self.save_images else None
        self.queue.put(
            (
                img_path,
                frame_data,
                xml_path,
                img_filename,
                img_shape,
                object_records,
                xml_folder_name,
            )
        )

    def qsize(self):
        return self.queue.qsize()

    def is_near_full(self, ratio=0.8):
        return self.qsize() >= int(self.max_queue_size * ratio)

    def finish(self):
        if not self.started:
            return
        for _ in self.threads:
            self.queue.put(None)
        self.queue.join()
        for thread in self.threads:
            thread.join()
        self.started = False

    def _worker(self):
        while True:
            task = self.queue.get()
            if task is None:
                self.queue.task_done()
                break

            (
                img_path,
                frame,
                xml_path,
                img_filename,
                img_shape,
                object_records,
                xml_folder_name,
            ) = task
            try:
                if self.save_images:
                    cv2.imencode(".jpg", frame, self.jpeg_params)[1].tofile(img_path)
                save_voc_xml(
                    xml_path,
                    img_filename,
                    img_shape,
                    object_records,
                    xml_folder_name,
                )
            except Exception as e:
                self.errors.append(str(e))
            finally:
                self.queue.task_done()
