import cv2
import torch
import timm
import numpy as np
from torchvision import transforms

def main():
    # 设备配置
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 加载模型
    model = timm.create_model('mobilenetv3_small_100', num_classes=7)
    model.conv_stem = torch.nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1, bias=False)
    model.load_state_dict(torch.load('emotion_model.pth'))
    model = model.to(device)
    model.eval()

    # 预处理配置（与训练一致）
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Resize((128, 128)),
        transforms.Normalize([0.485]*3, [0.229]*3)
    ])

    # 标签映射
    emotion_labels = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']
    
    # 初始化摄像头
    cap = cv2.VideoCapture(0)
    detector = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    
    # FPS计算
    fps = 0
    frame_count = 0
    start_time = cv2.getTickCount()
    
    # 创建可调整大小的窗口
    cv2.namedWindow('Real-time Emotion Detection', cv2.WINDOW_NORMAL)
    
    # 获取屏幕分辨率
    screen_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) * 2)
    screen_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) * 2)
    
    # 设置初始窗口大小
    cv2.resizeWindow('Real-time Emotion Detection', screen_width, screen_height)

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # 转换为灰度图
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # 人脸检测优化参数
        faces = detector.detectMultiScale(
            gray, 
            scaleFactor=1.1, 
            minNeighbors=5, 
            minSize=(100, 100),
            flags=cv2.CASCADE_SCALE_IMAGE
        )
        
        for (x, y, w, h) in faces:
            # 提取人脸区域并预处理
            face_roi = gray[y:y+h, x:x+w]
            face_rgb = cv2.cvtColor(face_roi, cv2.COLOR_GRAY2RGB)
            
            # 转换并归一化
            face_tensor = transform(face_rgb).unsqueeze(0).to(device)
            
            # 推理
            with torch.no_grad():
                output = model(face_tensor)
                pred = torch.argmax(output).item()
            
            # 显示结果
            label = emotion_labels[pred]
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            cv2.putText(frame, f"{label} ({output[0][pred]:.2f})", 
                       (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        
        # 计算FPS
        frame_count += 1
        if frame_count >= 10:
            end_time = cv2.getTickCount()
            fps = 10 * cv2.getTickFrequency() / (end_time - start_time)
            start_time = end_time
            frame_count = 0
            
        cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        
        # 显示自适应窗口
        cv2.imshow('Real-time Emotion Detection', frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    main()
