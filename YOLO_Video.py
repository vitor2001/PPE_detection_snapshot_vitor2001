import cv2
import math
import numpy as np
import threading
import os

# Load model once at module import to avoid repeated expensive loads
MODEL_PATH = "YOLO-Weights/ppe.pt"
model = None
model_lock = threading.Lock()

classNames = ['Hardhat', 'Mask', 'NO-Hardhat', 'NO-Mask', 'NO-Safety Vest', 'Person', 'Safety Cone',
              'Safety Vest', 'machinery', 'vehicle']


def postprocess_boxes(boxes, conf_threshold=0.5):
    dets = []
    for box in boxes:
        x1, y1, x2, y2 = box.xyxy[0]
        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
        conf = float(box.conf[0])
        cls = int(box.cls[0])
        if conf >= conf_threshold:
            dets.append({
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2,
                "conf": conf,
                "class_idx": cls,
                "class_name": classNames[cls]
            })
    return dets


def infer_image_np(img_np, conf_threshold=0.5):
    """
    Run inference on a numpy BGR image (OpenCV format) and return detections list.
    """
    # Lazy-load model on first use and use lock to avoid concurrent model calls
    global model
    if model is None:
        # model loading can be heavy; prefer using load_model() explicitly
        # but fall back to safe CPU-only load here
        load_model(device='cpu')

    with model_lock:
        results = model(img_np, stream=True)


def load_model(device: str = 'cpu'):
    """Load the YOLO model safely. Default forces CPU to avoid GPU/driver issues.

    This function is idempotent and thread-safe.
    """
    global model
    if model is not None:
        return model

    # optionally disable CUDA visibility if CPU requested
    if device == 'cpu':
        os.environ['CUDA_VISIBLE_DEVICES'] = ''

    # limit torch threads to reduce system load (helps avoid overload)
    try:
        import torch
        torch.set_num_threads(1)
    except Exception:
        # torch may not be installed yet or setting threads may fail; continue
        pass

    from ultralytics import YOLO
    try:
        with model_lock:
            if model is None:
                # request CPU by passing device; ultralytics accepts device spec
                model = YOLO(MODEL_PATH, device=device)
    except Exception as e:
        # Surface a clearer error for the caller
        raise RuntimeError(f"Failed to load YOLO model: {e}") from e

    return model
    all_dets = []
    for r in results:
        boxes = r.boxes
        dets = postprocess_boxes(boxes, conf_threshold)
        all_dets.extend(dets)
    return all_dets


def infer_image_bytes(image_bytes, conf_threshold=0.5):
    """
    Accept image bytes (JPEG/PNG) and return detections.
    """
    nparr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Could not decode image bytes")
    return infer_image_np(img, conf_threshold)


def video_detection(path_x, conf_threshold=0.5):
    """
    Generator that yields processed frames (numpy BGR) for streaming.
    If path_x is 0 or an int, uses webcam; otherwise uses file path.
    """
    video_capture = path_x
    cap = cv2.VideoCapture(video_capture)
    if not cap.isOpened():
        raise IOError(f"Cannot open video source: {video_capture}")

    try:
        while True:
            success, img = cap.read()
            if not success or img is None:
                break

            dets = infer_image_np(img, conf_threshold)

            # draw boxes on frame
            for d in dets:
                x1, y1, x2, y2 = d['x1'], d['y1'], d['x2'], d['y2']
                conf = d['conf']
                class_name = d['class_name']
                label = f"{class_name} {conf:.2f}"
                t_size = cv2.getTextSize(label, 0, fontScale=1, thickness=2)[0]
                c2 = (x1 + t_size[0], y1 - t_size[1] - 3)
                if class_name in ('Mask', 'Hardhat', 'Safety Vest'):
                    color = (0, 255, 0)
                elif class_name in ('NO-Hardhat', 'NO-Mask', 'NO-Safety Vest'):
                    color = (0, 0, 255)
                elif class_name in ('machinery', 'vehicle'):
                    color = (0, 149, 255)
                else:
                    color = (85, 45, 255)

                cv2.rectangle(img, (x1, y1), (x2, y2), color, 3)
                cv2.rectangle(img, (x1, y1), c2, color, -1, cv2.LINE_AA)
                cv2.putText(img, label, (x1, y1 - 2), 0, 1, [255, 255, 255], thickness=1, lineType=cv2.LINE_AA)

            yield img
    finally:
        cap.release()
        cv2.destroyAllWindows()
