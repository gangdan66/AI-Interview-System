import tkinter as tk
from tkinter import ttk, messagebox
from camera_module import CameraManager
from interview_system import InterviewSystem
import threading
import numpy as np
from PIL import Image, ImageTk

class InterviewGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("智能面试系统")
        self.root.geometry("800x600")
        
        # 初始化组件
        self.camera = CameraManager()
        self.camera.gui = self  # 设置GUI引用
        self.system = InterviewSystem(self.camera)
        self.frame_queue = []
        self.last_imgtk = None
        self.frame_check_after_id = None
        
        # 创建主界面
        self.create_main_interface()
        
    def create_main_interface(self):
        """创建主界面"""
        self.clear_frame()
        
        title = ttk.Label(self.root, text="智能面试系统", font=("Arial", 24))
        title.pack(pady=50)
        
        start_btn = ttk.Button(
            self.root, 
            text="开始面试", 
            command=self.create_settings_interface
        )
        start_btn.pack(pady=10)
        
        exit_btn = ttk.Button(
            self.root,
            text="退出程序",
            command=self.cleanup_and_exit
        )
        exit_btn.pack(pady=10)

    def create_settings_interface(self):
        """创建面试参数设置界面"""
        self.clear_frame()

        title = ttk.Label(self.root, text="面试参数设置", font=("Arial", 18))
        title.pack(pady=20)

        timeout_frame = ttk.Frame(self.root)
        timeout_frame.pack(pady=8)
        ttk.Label(timeout_frame, text="回答时间（30~300秒）：").pack(side=tk.LEFT, padx=(0, 8))

        self.answer_timeout_var = tk.IntVar(value=self.system.answer_timeout)
        timeout_spin = ttk.Spinbox(
            timeout_frame,
            from_=30,
            to=300,
            increment=10,
            textvariable=self.answer_timeout_var,
            width=8
        )
        timeout_spin.pack(side=tk.LEFT)

        model_frame = ttk.Frame(self.root)
        model_frame.pack(pady=8)
        ttk.Label(model_frame, text="表情识别模型：").pack(side=tk.LEFT, padx=(0, 8))

        self.model_var = tk.StringVar(value=self.camera.model_name)
        model_combo = ttk.Combobox(
            model_frame,
            textvariable=self.model_var,
            values=self.camera.available_models,
            state="readonly",
            width=20
        )
        model_combo.pack(side=tk.LEFT)

        speech_mode_frame = ttk.Frame(self.root)
        speech_mode_frame.pack(pady=8)
        ttk.Label(speech_mode_frame, text="语音识别引擎：").pack(side=tk.LEFT, padx=(0, 8))
        self.speech_mode_var = tk.StringVar(value=self._speech_mode_to_label(self.system.speech_mode))
        speech_mode_combo = ttk.Combobox(
            speech_mode_frame,
            textvariable=self.speech_mode_var,
            values=["自动（推荐）", "仅在线（Google）", "仅离线（Sphinx）"],
            state="readonly",
            width=20
        )
        speech_mode_combo.pack(side=tk.LEFT)

        test_btn = ttk.Button(
            self.root,
            text="测试语音识别",
            command=self.run_speech_test
        )
        test_btn.pack(pady=12)
        self.speech_test_btn = test_btn

        self.speech_test_result_var = tk.StringVar(value="语音测试结果：未测试")
        speech_result_label = ttk.Label(
            self.root,
            textvariable=self.speech_test_result_var,
            font=("Arial", 10)
        )
        speech_result_label.pack(pady=4)

        continue_btn = ttk.Button(
            self.root,
            text="保存参数并进入职业选择",
            command=self.apply_settings_and_next
        )
        continue_btn.pack(pady=10)

        back_btn = ttk.Button(
            self.root,
            text="返回首页",
            command=self.create_main_interface
        )
        back_btn.pack(pady=5)

    def apply_settings_and_next(self):
        """应用参数设置并进入职业选择"""
        timeout = self.answer_timeout_var.get()
        if timeout < 30 or timeout > 300:
            self.show_message("参数错误", "回答时间必须在30到300秒之间。")
            return

        self.system.answer_timeout = timeout

        selected_model = self.model_var.get().strip()
        try:
            self.camera.set_emotion_model(selected_model)
        except Exception as e:
            self.show_message("模型加载失败", f"无法加载模型：{e}")
            return

        self.system.speech_mode = self._label_to_speech_mode(self.speech_mode_var.get())
        self.create_job_selection()

    def run_speech_test(self):
        """执行语音识别测试"""
        self.system.speech_mode = self._label_to_speech_mode(self.speech_mode_var.get())
        mode_msg = self.system.configure_speech_engine()
        self.speech_test_result_var.set("语音测试结果：正在测试，请在8秒内开始说话，并保持5秒内表达完整句子...")
        self.speech_test_btn.configure(state=tk.DISABLED)
        self.show_message("语音模式", mode_msg)
        threading.Thread(target=self._speech_test_worker, daemon=True).start()

    def _speech_test_worker(self):
        try:
            text = self.system.speech_processor.test_recognition(phrase_time_limit=5)
            result_text = f"语音测试结果：识别成功：{text}"
            self.root.after(0, lambda: self._update_speech_test_result(result_text))
        except Exception as e:
            result_text = f"语音测试结果：识别失败：{e}"
            self.root.after(0, lambda: self._update_speech_test_result(result_text))

    def _update_speech_test_result(self, text):
        self.speech_test_result_var.set(text)
        if hasattr(self, "speech_test_btn"):
            self.speech_test_btn.configure(state=tk.NORMAL)

    def _label_to_speech_mode(self, label):
        mapping = {
            "自动（推荐）": "auto",
            "仅在线（Google）": "online",
            "仅离线（Sphinx）": "offline"
        }
        return mapping.get(label, "auto")

    def _speech_mode_to_label(self, mode):
        mapping = {
            "auto": "自动（推荐）",
            "online": "仅在线（Google）",
            "offline": "仅离线（Sphinx）"
        }
        return mapping.get(mode, "自动（推荐）")
        
    def create_job_selection(self):
        """创建职业选择界面"""
        self.clear_frame()
        
        title = ttk.Label(self.root, text="请选择职业", font=("Arial", 18))
        title.pack(pady=20)

        input_frame = ttk.Frame(self.root)
        input_frame.pack(pady=10)

        custom_job_label = ttk.Label(input_frame, text="输入自定义职业：")
        custom_job_label.pack(side=tk.LEFT, padx=(0, 8))

        self.custom_job_var = tk.StringVar()
        custom_job_entry = ttk.Entry(input_frame, textvariable=self.custom_job_var, width=30)
        custom_job_entry.pack(side=tk.LEFT)
        custom_job_entry.bind("<Return>", lambda event: self.start_custom_interview())
        
        # 创建职业选择按钮
        for idx, job in self.system.JOBS.items():
            btn = ttk.Button(
                self.root,
                text=f"{idx}. {job}",
                command=lambda j=job: self.start_interview(j)
            )
            btn.pack(pady=5)

        custom_start_btn = ttk.Button(
            self.root,
            text="按输入职业开始面试",
            command=self.start_custom_interview
        )
        custom_start_btn.pack(pady=15)

    def start_custom_interview(self):
        """通过输入职业开始面试"""
        custom_job = self.custom_job_var.get().strip()
        if not custom_job:
            self.show_message("提示", "请输入职业名称后再开始面试。")
            return
        self.start_interview(custom_job)
            
    def start_interview(self, job):
        """开始面试流程"""
        self.system.selected_job = job
        self.create_interview_interface()
        
        # 在新线程中运行面试流程
        threading.Thread(
            target=self.run_interview_process,
            daemon=True
        ).start()
        
    def run_interview_process(self):
        """运行面试流程"""
        self.system.generate_questions()
        self.system.conduct_interview()
        self.system.generate_report()
        
    def create_interview_interface(self):
        """创建面试界面"""
        self.clear_frame()
        
        # 创建上下两部分框架
        top_frame = ttk.Frame(self.root)
        top_frame.pack(fill=tk.X, expand=False)
        
        bottom_frame = ttk.Frame(self.root)
        bottom_frame.pack(fill=tk.BOTH, expand=True)
        
        # 上部分 - 文字显示（问题与回答）
        self.text_display = tk.Text(
            top_frame,
            wrap=tk.WORD,
            font=("Arial", 12),
            height=10)
        self.text_display.pack(fill=tk.BOTH, expand=True)

        # 下部分 - 表情识别
        self.camera_label = ttk.Label(bottom_frame)
        self.camera_label.pack(fill=tk.BOTH, expand=True)
        
        # 启动摄像头
        self.camera.start()
        # 启动帧更新检查
        self.check_frame_queue()
        
    def clear_frame(self):
        """清除当前界面"""
        if self.frame_check_after_id is not None:
            try:
                self.root.after_cancel(self.frame_check_after_id)
            except Exception:
                pass
            self.frame_check_after_id = None

        # 停止摄像头更新
        if hasattr(self, 'camera') and self.camera:
            self.camera.pause_updates = True
            
        # 销毁所有组件
        for widget in self.root.winfo_children():
            widget.destroy()
            
    def update_text_display(self, text):
        """更新文字显示区域"""
        self.text_display.insert(tk.END, text + "\n")
        self.text_display.see(tk.END)
        
    def show_message(self, title, message):
        """显示消息框"""
        messagebox.showinfo(title, message)
        
    def update_camera_frame(self, frame):
        """接收来自摄像头的帧数据"""
        self.frame_queue.append(frame)
        
    def check_frame_queue(self):
        """定期检查并处理帧队列"""
        if not self.root.winfo_exists():
            self.frame_check_after_id = None
            return

        label_available = (
            hasattr(self, "camera_label")
            and self.camera_label is not None
            and self.camera_label.winfo_exists()
        )

        if self.frame_queue and label_available:
            frame = self.frame_queue.pop(0)
            label_w = self.camera_label.winfo_width()
            label_h = self.camera_label.winfo_height()
            if label_w > 1 and label_h > 1:
                frame_h, frame_w = frame.shape[:2]
                scale = min(label_w / frame_w, label_h / frame_h)
                new_w = max(1, int(frame_w * scale))
                new_h = max(1, int(frame_h * scale))
                frame = np.array(Image.fromarray(frame).resize((new_w, new_h), Image.Resampling.BILINEAR))
            # 转换为PIL图像
            img = Image.fromarray(frame)
            # 转换为Tkinter兼容的图像
            self.last_imgtk = ImageTk.PhotoImage(image=img)
            # 更新GUI中的标签
            try:
                self.camera_label.configure(image=self.last_imgtk)
            except tk.TclError:
                pass

        # 每30ms检查一次队列 (约30fps)
        self.frame_check_after_id = self.root.after(30, self.check_frame_queue)
        
    def cleanup_and_exit(self):
        """清理资源并退出程序"""
        if self.frame_check_after_id is not None:
            try:
                self.root.after_cancel(self.frame_check_after_id)
            except Exception:
                pass
            self.frame_check_after_id = None

        # 停止摄像头
        if hasattr(self, 'camera') and self.camera:
            self.camera.stop()
            
        # 停止所有线程
        if hasattr(self, 'system') and self.system:
            self.system.stop_interview()
            
        # 销毁主窗口
        self.root.destroy()
