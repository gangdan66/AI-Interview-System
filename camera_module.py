import os
import warnings
import logging
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import tensorflow as tf
tf.get_logger().setLevel("ERROR")
tf.autograph.set_verbosity(0)
logging.getLogger("tensorflow").setLevel(logging.ERROR)
warnings.filterwarnings("ignore", message=".*deprecated.*", category=UserWarning)
warnings.filterwarnings("ignore", message=".*deprecated.*", category=DeprecationWarning)

import cv2
import numpy as np
import time
import urllib.request
from datetime import datetime
from keras.models import load_model
from keras.preprocessing.image import img_to_array
import threading
import textwrap
from PIL import Image, ImageDraw, ImageFont, ImageTk

try:
    import torch
    import timm
    from torchvision import models as tv_models
    from torchvision import transforms as tv_transforms
    TORCH_AVAILABLE = True
except Exception:
    torch = None
    timm = None
    tv_models = None
    tv_transforms = None
    TORCH_AVAILABLE = False

try:
    import mediapipe as mp
    MEDIAPIPE_AVAILABLE = True
except Exception:
    mp = None
    MEDIAPIPE_AVAILABLE = False

SHOULDER_VISIBILITY_THRESHOLD = 0.5
POSE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
)
POSE_MODEL_PATH = "pose_landmarker_lite.task"

class CameraManager:
    def __init__(self):
        self.model_name = "Keras(H5)"
        self.model = None
        self.transform = None
        self.keras_model_path = self._find_keras_model_path()
        self.pt_model_paths = {}
        self.default_emotion_labels = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']
        self.emotion_labels = list(self.default_emotion_labels)
        self.emotion_colors = {
            'angry': (0, 0, 255),       # red
            'disgust': (0, 128, 255),   # orange
            'fear': (0, 0, 180),        # dark red
            'happy': (0, 255, 0),       # green
            'neutral': (0, 255, 255),   # yellow
            'sad': (255, 0, 0),         # blue
            'surprise': (255, 0, 255),  # purple
        }
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if TORCH_AVAILABLE else None
        self.running = False
        self.thread = None
        self.current_question = ""
        self.current_answer = ""
        self.question_lock = threading.Lock()
        self.answer_lock = threading.Lock()
        self.exit_flag = False
        self.gui = None  # 用于存储GUI引用
        self._last_frame = None
        self.frame_queue = None  # 用于线程安全的帧传递
        self.available_models = self._discover_models()
        if self.available_models:
            self.model_name = self.available_models[0]
            self.set_emotion_model(self.model_name)
        else:
            self.model_name = "Unavailable"
            print("警告: 未找到可用表情识别模型，系统将仅显示摄像头和肩膀检测。")
        self.pose = None
        self.pose_tasks = None
        self.pose_tasks_closed = False
        self.pose_mode = "none"
        self.pose_frame_idx = 0
        self.pose_draw = None
        if MEDIAPIPE_AVAILABLE:
            self._init_pose_detector()
        self.record_lock = threading.Lock()
        self.recording_active = False
        self.record_output_dir = None
        self.video_writer = None
        self.video_path = None
        self.video_codec = None
        self.capture_interval = 10
        self.next_capture_ts = None
        self.snapshot_index = 0
        self.snapshot_records = []
        self.latest_emotion = None
        self.latest_emotion_conf = 0.0
        self.shoulder_lost = False
        self.session_start_ts = None

    def _ensure_pose_model(self):
        if os.path.exists(POSE_MODEL_PATH):
            return
        urllib.request.urlretrieve(POSE_MODEL_URL, POSE_MODEL_PATH)

    def _init_pose_detector(self):
        # Prefer newer MediaPipe Tasks API when available.
        try:
            if hasattr(mp, "tasks") and hasattr(mp.tasks, "vision"):
                self._ensure_pose_model()
                base_options = mp.tasks.BaseOptions(model_asset_path=POSE_MODEL_PATH)
                options = mp.tasks.vision.PoseLandmarkerOptions(
                    base_options=base_options,
                    running_mode=mp.tasks.vision.RunningMode.VIDEO,
                    num_poses=1,
                    min_pose_detection_confidence=0.5,
                    min_pose_presence_confidence=0.5,
                    min_tracking_confidence=0.5,
                )
                self.pose_tasks = mp.tasks.vision.PoseLandmarker.create_from_options(options)
                self.pose_tasks_closed = False
                self.pose_mode = "tasks"
                return
        except Exception:
            self.pose_tasks = None

        # Fallback for older MediaPipe package style.
        try:
            if hasattr(mp, "solutions"):
                self.pose = mp.solutions.pose.Pose(
                    static_image_mode=False,
                    model_complexity=0,
                    smooth_landmarks=True,
                    min_detection_confidence=0.5,
                    min_tracking_confidence=0.5
                )
                self.pose_draw = mp.solutions.drawing_utils
                self.pose_mode = "solutions"
                return
        except Exception:
            self.pose = None

        self.pose_mode = "none"

    def _discover_models(self):
        models = []
        if self.keras_model_path:
            models.append("Keras(H5)")
        if TORCH_AVAILABLE:
            self.pt_model_paths = self._discover_pt_checkpoints()
            models.extend(self.pt_model_paths.keys())
        if TORCH_AVAILABLE and os.path.exists("emotion_model.pth"):
            models.append("PyTorch(PTH)")
        return models

    def _find_keras_model_path(self):
        candidates = [Path("emotion_model.h5")]
        model_root = Path("emotion_model")
        if model_root.exists():
            candidates.extend(sorted(model_root.rglob("*.h5"), reverse=True))

        for path in candidates:
            if path.exists():
                return str(path)
        return None

    def _discover_pt_checkpoints(self):
        pt_map = {}
        root = Path("emotion_model")
        if not root.exists():
            return pt_map

        def _safe_add(display_name, ckpt_path):
            base_name = display_name
            idx = 2
            while display_name in pt_map and pt_map[display_name] != ckpt_path:
                display_name = f"{base_name}#{idx}"
                idx += 1
            pt_map[display_name] = ckpt_path

        for ckpt in sorted(root.rglob("best.pt"), reverse=True):
            rel = ckpt.relative_to(root).as_posix()
            # 去掉 emotion_model 前缀，同时保留完整文件名（best.pt）
            display = rel
            _safe_add(display, ckpt)
        for ckpt in sorted(root.rglob("last.pt"), reverse=True):
            rel = ckpt.relative_to(root).as_posix()
            # 去掉 emotion_model 前缀，同时保留完整文件名（last.pt）
            display = rel
            _safe_add(display, ckpt)
        return pt_map

    def _build_torchvision_model(self, model_name, num_classes):
        model_name = (model_name or "resnet18").lower()
        if model_name == "resnet18":
            model = tv_models.resnet18(weights=None)
            model.fc = torch.nn.Linear(model.fc.in_features, num_classes)
        elif model_name == "resnet34":
            model = tv_models.resnet34(weights=None)
            model.fc = torch.nn.Linear(model.fc.in_features, num_classes)
        elif model_name == "resnet50":
            model = tv_models.resnet50(weights=None)
            model.fc = torch.nn.Linear(model.fc.in_features, num_classes)
        elif model_name == "mobilenet_v2":
            model = tv_models.mobilenet_v2(weights=None)
            model.classifier[1] = torch.nn.Linear(model.classifier[1].in_features, num_classes)
        elif model_name == "googlenet":
            model = tv_models.googlenet(weights=None, aux_logits=False)
            model.fc = torch.nn.Linear(model.fc.in_features, num_classes)
        else:
            raise ValueError(f"不支持的 .pt 模型类型: {model_name}")
        return model

    def _load_pt_checkpoint_model(self, display_name):
        ckpt_path = self.pt_model_paths.get(display_name)
        if not ckpt_path or not ckpt_path.exists():
            raise FileNotFoundError(f"找不到模型权重: {display_name}")

        ckpt = torch.load(ckpt_path, map_location=self.device)
        model_name = ckpt.get("model_name", "resnet18")
        class_names = ckpt.get("class_names", self.emotion_labels)
        img_size = int(ckpt.get("img_size", 224))
        model = self._build_torchvision_model(model_name, num_classes=len(class_names))
        model.load_state_dict(ckpt["model_state"])
        model = model.to(self.device)
        model.eval()

        self.model = model
        self.emotion_labels = class_names
        self.transform = tv_transforms.Compose([
            tv_transforms.ToTensor(),
            tv_transforms.Resize((img_size, img_size)),
            tv_transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])

    def set_emotion_model(self, model_name):
        if model_name == "Unavailable":
            self.model = None
            self.transform = None
            self.model_name = "Unavailable"
            return
        if model_name in self.pt_model_paths:
            self._load_pt_checkpoint_model(model_name)
            self.model_name = model_name
            return
        if model_name == "PyTorch(PTH)" and "PyTorch(PTH)" in self.available_models:
            self._load_pytorch_model()
            self.model_name = "PyTorch(PTH)"
            return
        self._load_keras_model()
        self.model_name = "Keras(H5)"

    def _load_keras_model(self):
        self.keras_model_path = self._find_keras_model_path()
        if not self.keras_model_path:
            raise FileNotFoundError("未找到 Keras 模型文件（emotion_model.h5 或 emotion_model/**/*.h5）。")
        self.model = load_model(self.keras_model_path)
        self.emotion_labels = list(self.default_emotion_labels)
        self.transform = None

    def _load_pytorch_model(self):
        if not TORCH_AVAILABLE:
            raise RuntimeError("当前环境未安装 PyTorch/timm，无法使用 PyTorch 模型。")
        from torchvision import transforms

        model = timm.create_model('mobilenetv3_small_100', num_classes=7)
        model.conv_stem = torch.nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1, bias=False)
        state_dict = torch.load('emotion_model.pth', map_location=self.device)
        model.load_state_dict(state_dict)
        model = model.to(self.device)
        model.eval()
        self.model = model
        self.emotion_labels = list(self.default_emotion_labels)
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Resize((128, 128)),
            transforms.Normalize([0.485] * 3, [0.229] * 3)
        ])

    def start(self):
        self.running = True
        self.thread = threading.Thread(target=self._run_camera)
        self.thread.start()

    def start_interview_recording(self, output_dir, capture_interval=10):
        with self.record_lock:
            self.record_output_dir = Path(output_dir)
            self.record_output_dir.mkdir(parents=True, exist_ok=True)
            self.capture_interval = max(1, int(capture_interval))
            self.snapshot_index = 0
            self.snapshot_records = []
            self.video_writer = None
            self.video_path = str(self.record_output_dir / "interview_recording.mp4")
            self.next_capture_ts = time.time() + self.capture_interval
            self.recording_active = True
            self.session_start_ts = time.time()

    def stop_interview_recording(self):
        with self.record_lock:
            self.recording_active = False
            if self.video_writer is not None:
                self.video_writer.release()
                self.video_writer = None
            return {
                "video_path": self.video_path,
                "video_codec": self.video_codec,
                "snapshot_records": list(self.snapshot_records),
                "capture_interval": self.capture_interval,
            }

    def _record_frame_and_snapshot(self, frame):
        with self.record_lock:
            if not self.recording_active or self.record_output_dir is None:
                return

            if self.video_writer is None:
                h, w = frame.shape[:2]
                # 优先使用兼容性更好的 XVID/AVI，失败则回退 MP4V/MP4。
                codec_candidates = [
                    ("XVID", ".avi"),
                    ("MJPG", ".avi"),
                    ("mp4v", ".mp4"),
                ]
                for codec_name, ext in codec_candidates:
                    candidate_path = str(self.record_output_dir / f"interview_recording{ext}")
                    fourcc = cv2.VideoWriter_fourcc(*codec_name)
                    writer = cv2.VideoWriter(candidate_path, fourcc, 20.0, (w, h))
                    if writer is not None and writer.isOpened():
                        self.video_writer = writer
                        self.video_path = candidate_path
                        self.video_codec = codec_name
                        break

                if self.video_writer is None:
                    self.recording_active = False
                    print("警告: 无法初始化视频编码器，已跳过录像。")
                    return

            if self.video_writer is not None:
                self.video_writer.write(frame)

            now = time.time()
            if self.next_capture_ts is None or now < self.next_capture_ts:
                return

            self.snapshot_index += 1
            shot_name = f"screenshot_{self.snapshot_index:03d}.jpg"
            shot_path = self.record_output_dir / shot_name
            cv2.imwrite(str(shot_path), frame)

            ts_text = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            self.snapshot_records.append({
                "timestamp": ts_text,
                "screenshot": shot_name,
                "emotion": self.latest_emotion or "unknown",
                "emotion_confidence": round(float(self.latest_emotion_conf), 4),
                "shoulder_lost": bool(self.shoulder_lost),
            })
            self.next_capture_ts = now + self.capture_interval

    def update_question(self, question):
        with self.question_lock, self.answer_lock:
            self.current_question = question
            self.current_answer = ""  # 清除旧回答
            
            # 命令行模式刷新画面
            if hasattr(self, '_last_frame') and not self.gui:
                frame = self._last_frame.copy()
                frame = self._draw_question(frame)
                cv2.imshow('Emotion Detection', frame)
                cv2.waitKey(1)

    def update_answer(self, answer):
        with self.answer_lock:
            self.current_answer = answer
            # 命令行模式刷新画面
            if hasattr(self, '_last_frame') and not self.gui:
                frame = self._last_frame.copy()
                frame = self._draw_question(frame)
                cv2.imshow('Emotion Detection', frame)
                cv2.waitKey(1)

    def _draw_question(self, frame):
        """修改后的方法，不再显示问题和回答"""
        return frame

    def _run_camera(self):
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("无法打开摄像头")
            return

        while self.running:
            ret, frame = cap.read()
            if not ret:
                break

            # 保存当前帧
            self._last_frame = frame.copy()
            self.latest_emotion = None
            self.latest_emotion_conf = 0.0
            
            # 处理表情识别
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = self.face_cascade.detectMultiScale(gray, 1.3, 5)
            self._detect_shoulders(frame)

            for (x, y, w, h) in faces:
                try:
                    roi = cv2.resize(gray[y:y+h, x:x+w], (48, 48))
                except:
                    continue

                if self.model is None:
                    cv2.rectangle(frame, (x, y), (x+w, y+h), (128, 128, 128), 2)
                    cv2.putText(frame, "model unavailable",
                                (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (128, 128, 128), 2)
                    continue

                if self.model_name == "PyTorch(PTH)" or self.model_name in self.pt_model_paths:
                    face_rgb = cv2.cvtColor(roi, cv2.COLOR_GRAY2RGB)
                    face_tensor = self.transform(face_rgb).unsqueeze(0).to(self.device)
                    with torch.no_grad():
                        output = self.model(face_tensor)
                        preds = output[0].detach().cpu().numpy()
                else:
                    roi = roi.astype("float") / 255.0
                    roi = img_to_array(roi)
                    roi = np.expand_dims(roi, axis=0)
                    preds = self.model.predict(roi, verbose=0)[0]

                label = self.emotion_labels[np.argmax(preds)]
                conf = float(np.max(preds))
                if conf >= self.latest_emotion_conf:
                    self.latest_emotion = label
                    self.latest_emotion_conf = conf
                color = self.emotion_colors.get(label, (0, 255, 0))
                cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
                cv2.putText(frame, f"{label} ({conf*100:.1f}%",
                           (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

            self._record_frame_and_snapshot(frame)

            # 准备GUI更新数据
            if self.gui and hasattr(self.gui, 'update_camera_frame'):
                try:
                    # 控制更新频率为30fps
                    time.sleep(0.033)
                    # 转换颜色空间从BGR到RGB
                    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    # 将帧放入队列供GUI线程处理
                    self.gui.update_camera_frame(rgb_frame)
                except Exception:
                    # 忽略GUI组件已销毁的情况
                    pass
            else:
                # 如果没有GUI，使用OpenCV窗口显示
                cv2.imshow('Emotion Detection', frame)
                key = cv2.waitKey(1)
                if key & 0xFF == ord('q'):
                    self.exit_flag = True
                    break

        cap.release()
        with self.record_lock:
            if self.video_writer is not None:
                self.video_writer.release()
                self.video_writer = None
        if not self.gui:
            cv2.destroyAllWindows()
        self.running = False

    def _detect_shoulders(self, frame):
        """检测肩膀关键点并在画面中标注"""
        h, w = frame.shape[:2]

        if self.pose_mode == "none":
            self.shoulder_lost = True
            cv2.rectangle(frame, (0, 0), (w - 1, h - 1), (0, 0, 255), 8)
            cv2.putText(
                frame,
                "Shoulder: MediaPipe unavailable",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 255),
                2
            )
            return

        left_shoulder = None
        right_shoulder = None

        if self.pose_mode == "tasks" and self.pose_tasks:
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            self.pose_frame_idx += 1
            try:
                result = self.pose_tasks.detect_for_video(mp_image, self.pose_frame_idx * 33)
                if result.pose_landmarks:
                    landmarks = result.pose_landmarks[0]
                    left_shoulder = landmarks[mp.tasks.vision.PoseLandmark.LEFT_SHOULDER]
                    right_shoulder = landmarks[mp.tasks.vision.PoseLandmark.RIGHT_SHOULDER]
            except Exception:
                # 防止 MediaPipe 内部线程状态异常导致相机线程崩溃。
                self.pose_mode = "none"
                self._safe_close_pose_tasks()
        elif self.pose_mode == "solutions" and self.pose:
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = self.pose.process(rgb_frame)
            if result.pose_landmarks:
                landmarks = result.pose_landmarks.landmark
                left_shoulder = landmarks[mp.solutions.pose.PoseLandmark.LEFT_SHOULDER.value]
                right_shoulder = landmarks[mp.solutions.pose.PoseLandmark.RIGHT_SHOULDER.value]

        if left_shoulder is None or right_shoulder is None:
            self.shoulder_lost = True
            cv2.rectangle(frame, (0, 0), (w - 1, h - 1), (0, 0, 255), 8)
            cv2.putText(
                frame,
                "Shoulder: not detected",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 255),
                2
            )
            cv2.putText(
                frame,
                "ALERT: Shoulder Lost!",
                (10, 65),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 255),
                2
            )
            return

        left_ok = (
            0.0 <= left_shoulder.x <= 1.0
            and 0.0 <= left_shoulder.y <= 1.0
            and getattr(left_shoulder, "visibility", 0.0) >= SHOULDER_VISIBILITY_THRESHOLD
        )
        right_ok = (
            0.0 <= right_shoulder.x <= 1.0
            and 0.0 <= right_shoulder.y <= 1.0
            and getattr(right_shoulder, "visibility", 0.0) >= SHOULDER_VISIBILITY_THRESHOLD
        )

        if left_ok and right_ok:
            self.shoulder_lost = False
            left_point = (int(left_shoulder.x * w), int(left_shoulder.y * h))
            right_point = (int(right_shoulder.x * w), int(right_shoulder.y * h))
            cv2.circle(frame, left_point, 6, (255, 0, 0), -1)
            cv2.circle(frame, right_point, 6, (255, 0, 0), -1)
            cv2.line(frame, left_point, right_point, (255, 255, 0), 2)
            cv2.putText(
                frame,
                "Shoulder: detected",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )
            return

        self.shoulder_lost = True
        cv2.rectangle(frame, (0, 0), (w - 1, h - 1), (0, 0, 255), 8)
        cv2.putText(
            frame,
            "Shoulder: not detected",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 0, 255),
            2
        )
        cv2.putText(
            frame,
            "ALERT: Shoulder Lost!",
            (10, 65),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 255),
            2
        )

    def stop(self):
        self.running = False
        if self.thread and self.thread.is_alive():
            self.thread.join()
        if self.pose:
            try:
                self.pose.close()
            except Exception:
                pass
            self.pose = None
        self._safe_close_pose_tasks()

    def _safe_close_pose_tasks(self):
        """安全关闭 MediaPipe PoseLandmarker，避免解释器退出时触发 __del__ 异常。"""
        if self.pose_tasks is None:
            return
        if self.pose_tasks_closed:
            self.pose_tasks = None
            return
        try:
            self.pose_tasks.close()
        except Exception:
            # 关闭阶段可能遇到线程池已退出，忽略即可。
            pass
        finally:
            self.pose_tasks_closed = True
            self.pose_tasks = None
