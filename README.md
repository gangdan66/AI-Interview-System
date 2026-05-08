# 智能面试系统

基于摄像头、语音与大模型的本地面试辅助应用：人脸与表情分析、姿态（肩部可见性）提示、语音采集与识别，以及面试问答分析与 PDF 报告生成。

## 注意：系统功能有待完善，建议只参考代码，模型要自己训练。数据集参考公开数据集

本说明假定仓库中**仅包含以下文件**（请放在同一项目根目录）：

| 文件 | 说明 |
|------|------|
| `main.py` | GUI 入口 |
| `gui.py` | 图形界面 |
| `interview_system.py` | 面试流程、DeepSeek API 调用 |
| `camera_module.py` | 摄像头、表情模型、MediaPipe 姿态 |
| `speech_processor.py` | 麦克风录音与语音识别 |
| `report_generator.py` | PDF 报告 |
| `config.py` | 职位配置；API Key 从环境读取 |
| `face_main.py` / `face_train.py` / `face_test.py` | 表情相关实验脚本（训练/测试/演示） |
| `shoulder_main.py` | 独立肩部姿态检测演示 |
| `.env.example` | 环境变量模板 |
| `.gitignore` | Git 忽略规则 |
| `emotion_model.h5` | Keras 表情分类权重（主流程默认） |
| `pose_landmarker_lite.task` | MediaPipe Pose Landmarker；缺失时程序可尝试自动下载 |
| `yolov8n.pt` / `yolo26n.pt` | YOLO 权重，供 `face_train.py` 等脚本使用（按需） |

## 环境要求

- Python 3.10+（建议 3.11）
- Windows 下推荐安装 **Visual C++ 运行库**；麦克风与摄像头权限需开启
- **可选** NVIDIA GPU + CUDA（PyTorch 若安装 GPU 版可加速表情 Torch 路径）

## 安装依赖

在项目根目录创建虚拟环境后，按需安装（版本可按本机环境微调）：

```bash
pip install opencv-python numpy pillow requests
pip install tensorflow keras
pip install torch torchvision timm
pip install mediapipe
pip install SpeechRecognition PyAudio
pip install reportlab
```

说明：`camera_module.py` 在未检测到本地 `pose_landmarker_lite.task` 时可能从网络拉取模型；请保证网络可用或使用已提交的 `.task` 文件。

## 配置密钥

1. 复制 `.env.example` 为 `.env`
2. 在 `.env` 中填写：`DEEPSEEK_API_KEY=<你的 DeepSeek API Key>`
3. **不要将 `.env` 提交到 Git**（模板仅提交 `.env.example`）

未配置密钥时，生成面试题目与回答分析会提示错误，其它本地视觉流程仍可部分运行。

## 运行方式

**启动完整 GUI（主程序）：**

```bash
python main.py
```

**肩部姿态单独演示：**

```bash
python shoulder_main.py
```

**表情推理脚本：** `face_main.py`、`face_test.py`（依赖训练产物路径，见下）。

### 表情识别训练（`face_train.py`）

使用 ImageFolder 格式数据集：**`--data-dir/train/<类别英文名>/<图片...>`**，可选 **`--data-dir/test/<类别>/`** 作为测试拷贝到 YOLO 流水线。

支持的 `--model`：`resnet18`、`resnet34`、`resnet50`、`mobilenet_v2`、`googlenet`（Torchvision）、`yolov8n`（Ultralytics 分类，需 `pip install ultralytics`）。训练时会自动下载 **`yolov8n-cls.pt`** 作为起点；仓库里的 `yolov8n.pt` / `yolo26n.pt` 多为检测权重，与该项分类训练无直接绑定。

通用参数（均可按需追加）：

| 参数 | 默认 | 说明 |
|------|------|------|
| `--data-dir` | `archive` | 数据集根目录（其下须有 `train/`） |
| `--out-dir` | `emotion_model` | 输出根目录 |
| `--img-size` | `224` | 输入边长 |
| `--batch-size` | `64` | 批大小 |
| `--epochs` | `30` | 训练轮数 |
| `--lr` | `0.001` | 学习率 |
| `--num-workers` | `4` | DataLoader 线程数 |
| `--val-ratio` | `0.2` | 从 train 中划出的验证比例 |
| `--seed` | `42` | 随机种子 |

**Torchvision 各类骨干（输出含 `best.pt` / `last.pt`，路径形如 `emotion_model/train/<模型名>/exp_时间戳/`）：**

```bash
python face_train.py --model resnet18 --data-dir path/to/your_dataset
python face_train.py --model resnet34 --data-dir path/to/your_dataset
python face_train.py --model resnet50 --data-dir path/to/your_dataset
python face_train.py --model mobilenet_v2 --data-dir path/to/your_dataset
python face_train.py --model googlenet --data-dir path/to/your_dataset
```

**YOLOv8 分类（需已安装 `ultralytics`）：**

```bash
pip install ultralytics
python face_train.py --model yolov8n --data-dir path/to/your_dataset --epochs 50 --batch-size 32
```

训练完成后，可将生成的 **`best.pt`** 保留在 `emotion_model/` 目录下（任意子路径均可），`camera_module` 会自动扫描 `emotion_model/**/best.pt` 与 `last.pt` 并在 GUI 中供切换；若仍使用 Keras，则将导出的 `emotion_model.h5` 放在项目根目录即可。

## 表情模型放置说明

- 将 **`emotion_model.h5`** 放在项目根目录（与 `camera_module.py` 同级），与当前上传清单一致即可被自动识别。
- 若改用 Torch 脚本路径，需额外提供代码中所述的 `emotion_model.pth`（**不在**上述 17 文件清单内，本 README 不假定存在）。

## PDF 与中文字体

`report_generator.py` 会尝试注册 Windows 下的宋体/黑体（如 `simsun.ttc`、`simhei.ttf`）。若无对应字体，会使用内置备选样式，可能出现中文显示不理想；可在系统中安装常见中文字体或自行修改注册路径。

## 隐私与安全

- 面试录音与缓存请勿与密钥一并公开上传。
- API Key 仅保存在本地 `.env` 或环境变量中。

## 许可证

未随仓库附许可证文件；如需开源请自行补充 `LICENSE`。
