import os
import urllib.request

import cv2
import mediapipe as mp


MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
)
MODEL_PATH = "pose_landmarker_lite.task"
SHOULDER_VISIBILITY_THRESHOLD = 0.5


def ensure_model_exists():
    if os.path.exists(MODEL_PATH):
        return
    print("未检测到姿态模型，正在下载...")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    print(f"模型下载完成：{MODEL_PATH}")


def main():
    ensure_model_exists()

    BaseOptions = mp.tasks.BaseOptions
    PoseLandmarker = mp.tasks.vision.PoseLandmarker
    PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
    RunningMode = mp.tasks.vision.RunningMode
    PoseLandmark = mp.tasks.vision.PoseLandmark

    options = PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("无法打开摄像头")
        return

    landmarker = PoseLandmarker.create_from_options(options)
    frame_idx = 0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("读取摄像头帧失败")
                break

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            frame_idx += 1
            timestamp_ms = frame_idx * 33
            result = landmarker.detect_for_video(mp_image, timestamp_ms)

            if result.pose_landmarks:
                landmarks = result.pose_landmarks[0]
                left = landmarks[PoseLandmark.LEFT_SHOULDER]
                right = landmarks[PoseLandmark.RIGHT_SHOULDER]

                left_ok = (
                    0.0 <= left.x <= 1.0 and
                    0.0 <= left.y <= 1.0 and
                    getattr(left, "visibility", 0.0) >= SHOULDER_VISIBILITY_THRESHOLD
                )
                right_ok = (
                    0.0 <= right.x <= 1.0 and
                    0.0 <= right.y <= 1.0 and
                    getattr(right, "visibility", 0.0) >= SHOULDER_VISIBILITY_THRESHOLD
                )

                if left_ok and right_ok:
                    h, w = frame.shape[:2]
                    left_pt = (int(left.x * w), int(left.y * h))
                    right_pt = (int(right.x * w), int(right.y * h))

                    cv2.circle(frame, left_pt, 6, (255, 0, 0), -1)
                    cv2.circle(frame, right_pt, 6, (255, 0, 0), -1)
                    cv2.line(frame, left_pt, right_pt, (255, 255, 0), 2)
                    cv2.putText(frame, "Shoulder: detected", (10, 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                else:
                    h, w = frame.shape[:2]
                    cv2.rectangle(frame, (0, 0), (w - 1, h - 1), (0, 0, 255), 10)
                    cv2.putText(frame, "Shoulder: not detected", (10, 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                    cv2.putText(frame, "ALERT: Shoulder Lost!", (10, 70),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
            else:
                h, w = frame.shape[:2]
                cv2.rectangle(frame, (0, 0), (w - 1, h - 1), (0, 0, 255), 10)
                cv2.putText(frame, "Shoulder: not detected", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                cv2.putText(frame, "ALERT: Shoulder Lost!", (10, 70),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)

            cv2.imshow("Shoulder Detection", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        landmarker.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
