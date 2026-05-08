import requests
import time
import threading
import traceback
from datetime import datetime
from pathlib import Path
from config import JOBS, DEEPSEEK_API_KEY
from speech_processor import SpeechProcessor
from report_generator import ReportGenerator

class InterviewSystem:
    JOBS = {
        1: "前端开发工程师",
        2: "后端开发工程师", 
        3: "全栈开发工程师",
        4: "数据分析师",
        5: "机器学习工程师"
    }

    def __init__(self, camera_manager):
        self.camera = camera_manager
        self.speech_processor = SpeechProcessor()
        self.report_generator = ReportGenerator()
        self.questions = []
        self.answers = []
        self.problems = []
        self.analysis = []
        self.selected_job = None
        self.interview_active = False
        self.answer_timeout = 60
        self.speech_mode = "auto"
        self.session_dir = None
        self.interview_media = {}
        self.question_scores = []
        self.score_summary = {}

    def select_job(self):
        """处理职位选择"""
        print("\n" + "="*40)
        print("请选择职业：")
        for k, v in JOBS.items():
            print(f"{k}. {v}")
        while True:
            try:
                choice = int(input("\n请输入数字选择职业："))
                if choice in JOBS:
                    self.selected_job = JOBS[choice]
                    print(f"\n已选择：{self.selected_job}")
                    return
                print("⚠️ 输入无效，请重新输入")
            except ValueError:
                print("⚠️ 请输入有效数字")

    def generate_questions(self):
        """生成面试问题"""
        if self.camera.exit_flag:
            return

        if self.camera.gui:
            self.camera.gui.update_text_display("\n" + "="*40)
            self.camera.gui.update_text_display("正在生成面试问题...")
        else:
            print("\n" + "="*40)
            print("正在生成面试问题...")

        if not DEEPSEEK_API_KEY:
            error_msg = (
                "❌ 未配置 DeepSeek API：请设置环境变量 DEEPSEEK_API_KEY，"
                "或将 .env.example 复制为 .env 并填入密钥。"
            )
            if self.camera.gui:
                self.camera.gui.update_text_display(error_msg)
            else:
                print(error_msg)
            return

        headers = {
            "Authorization": f"Bearer {DEEPSEEK_API_KEY}",
            "Content-Type": "application/json"
        }
        try:
            response = requests.post(
                "https://api.deepseek.com/v1/chat/completions",
                json={
                    "model": "deepseek-chat",
                    "messages": [{
                        "role": "user",
                        "content": f"生成5个{self.selected_job}岗位的面试问题，用中文，用'||'分隔"
                    }]
                },
                headers=headers,
                timeout=15
            )
            raw_questions = response.json()['choices'][0]['message']['content'].split('||')
            self.questions = [q.strip() for q in raw_questions[:5] if q.strip()]
            
            if self.camera.gui:
                self.camera.gui.update_text_display("\n✅ 生成的面试问题：")
                for i, q in enumerate(self.questions, 1):
                    self.camera.gui.update_text_display(f"{i}. {q}")
            else:
                print("\n✅ 生成的面试问题：")
                for i, q in enumerate(self.questions, 1):
                    print(f"{i}. {q}")
                
        except Exception as e:
            error_msg = f"❌ 生成问题失败：{str(e)}"
            if self.camera.gui:
                self.camera.gui.update_text_display(error_msg)
            else:
                print(error_msg)
            self.questions = []

    def _check_network(self):
        """检查网络连接"""
        try:
            requests.get("https://www.baidu.com", timeout=3)
            return True
        except:
            return False

    def configure_speech_engine(self):
        """根据配置设置语音识别引擎并返回提示信息"""
        if self.speech_mode == "online":
            self.speech_processor.use_google = True
            return "✅ 语音识别模式：仅在线（Google）"
        if self.speech_mode == "offline":
            self.speech_processor.use_google = False
            return "✅ 语音识别模式：仅离线（Sphinx）"

        if self._check_network():
            self.speech_processor.use_google = True
            return "✅ 网络连接正常，自动选择在线语音识别"

        self.speech_processor.use_google = False
        return "⚠️ 网络不可用，自动切换为本地语音识别"

    def conduct_interview(self):
        """执行面试流程"""
        if self.camera.exit_flag or not self.questions:
            return

        if self.camera.gui:
            self.camera.gui.update_text_display("\n" + "="*40)
            self.camera.gui.update_text_display("面试即将开始...")
            
            self.camera.gui.update_text_display(self.configure_speech_engine())
        else:
            print("\n" + "="*40)
            print("面试即将开始...")
            print(self.configure_speech_engine())
            
        self.interview_active = True
        self.question_scores = []
        session_name = f"interview_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        self.session_dir = Path("interview_records") / session_name
        self.session_dir.mkdir(parents=True, exist_ok=True)
        self.camera.start_interview_recording(self.session_dir, capture_interval=10)
        time.sleep(1)
        
        try:
            for i, question in enumerate(self.questions):
                if self.camera.exit_flag:
                    msg = "\n⚠️ 用户终止面试流程"
                    if self.camera.gui:
                        self.camera.gui.update_text_display(msg)
                    else:
                        print(msg)
                    self.questions = self.questions[:i]
                    break
                
                # 初始化当前问题数据
                current_answer = "未回答"
                current_problem = "用户未在时间内回答"
                current_analysis = ""
                
                # 更新摄像头显示问题
                self.camera.update_question(f"{i+1}/{len(self.questions)} {question}")
                if self.camera.gui:
                    self.camera.gui.update_text_display(f"\n🔊 问题 {i+1}/{len(self.questions)}：{question}")
                    self.camera.gui.update_text_display(f"⏳ 你有{self.answer_timeout}秒时间开始回答...")
                else:
                    print(f"\n🔊 问题 {i+1}/{len(self.questions)}：{question}")
                    print(f"⏳ 你有{self.answer_timeout}秒时间开始回答...")
                
                # 重置超时标志
                self.speech_processor.timeout_flag = False
                
                # 设置回答计时器
                timer = threading.Timer(self.answer_timeout, self.speech_processor.set_timeout_flag)
                timer.start()
                
                # 开始录音并获取回答
                try:
                    answer, markers = self.speech_processor.record_answer()
                except Exception as e:
                    answer, markers = "", [f"- 录音异常: {e}"]
                
                # 处理回答结果
                if answer.strip():  # 优先检查是否有有效回答
                    timer.cancel()
                    current_answer = answer
                    current_problem = "检测到以下问题：\n" + "\n".join(markers) if markers else "无明显问题"
                    msg = f"✅ 回答内容：{current_answer}"
                    if self.camera.gui:
                        self.camera.gui.update_text_display(msg)
                    else:
                        print(msg)
                    self.camera.update_answer(current_answer)
                elif self.speech_processor.timeout_flag:
                    msg = "⏰ 回答超时，进入下一题"
                    if self.camera.gui:
                        self.camera.gui.update_text_display(msg)
                    else:
                        print(msg)
                    current_answer = "未回答"
                    current_problem = "检测到以下问题：\n- 回答超时"
                    self.camera.update_answer(current_answer)
                else:
                    timer.cancel()
                    msg = "⚠️ 语音识别失败，进入下一题"
                    if self.camera.gui:
                        self.camera.gui.update_text_display(msg)
                    else:
                        print(msg)
                    current_answer = "语音识别失败"
                    current_problem = "检测到以下问题：\n- 语音识别失败"
                    self.camera.update_answer(current_answer)
                
                # 记录回答数据
                self.answers.append(current_answer)
                self.problems.append(current_problem)
                self.question_scores.append(self._score_single_question(current_answer, markers))
                
                # 分析回答（仅当有实际回答内容时）
                if current_answer not in ["未回答", "语音识别失败"]:
                    analysis_result = self._analyze_answer(question, current_answer)
                    if "分析失败" in analysis_result:
                        analysis_result = f"语音识别成功但分析失败\n原始回答：{current_answer}"
                    self.analysis.append(analysis_result)
                else:
                    self.analysis.append("无分析结果")
                
                # 清除当前问题显示
                self.camera.update_question("")

        finally:
            self.interview_active = False
            self.interview_media = self.camera.stop_interview_recording()
            if not self.camera.exit_flag:
                self.camera.update_question("✅ 面试已完成！")
                time.sleep(2)
            self.camera.update_question("")

    def _score_single_question(self, answer, markers):
        if answer == "未回答":
            return 0
        if answer == "语音识别失败":
            return 2
        text_len = len(answer.strip())
        if text_len < 8:
            base = 4
        elif text_len < 20:
            base = 6
        elif text_len < 40:
            base = 8
        else:
            base = 10
        penalty = min(len(markers), 2)
        return max(0, min(10, base - penalty))

    def _calculate_final_score(self):
        negative_emotions = {"angry", "disgust", "fear", "sad"}
        snapshots = self.interview_media.get("snapshot_records", [])
        shoulder_lost_count = sum(1 for x in snapshots if x.get("shoulder_lost"))
        negative_emotion_count = sum(1 for x in snapshots if x.get("emotion") in negative_emotions)

        shoulder_penalty = min(10, shoulder_lost_count * 2)
        emotion_penalty = min(20, negative_emotion_count * 2)
        question_score_total = sum(self.question_scores)

        # 问题得分上限50分，基础50分，总分100分
        total_score = max(0, min(100, 50 + question_score_total - shoulder_penalty - emotion_penalty))
        return {
            "base_score": 50,
            "question_score_total": question_score_total,
            "question_scores": self.question_scores,
            "shoulder_lost_count": shoulder_lost_count,
            "negative_emotion_count": negative_emotion_count,
            "shoulder_penalty": shoulder_penalty,
            "emotion_penalty": emotion_penalty,
            "total_score": total_score,
        }

    def _analyze_answer(self, question, answer):
        """分析面试回答（支持未回答情况）"""
        if self.camera.exit_flag:
            return "分析被用户中断"
        
        msg = f"\n🔍 正在分析第{len(self.analysis)+1}题..."
        if self.camera.gui:
            self.camera.gui.update_text_display(msg)
        else:
            print(msg)
        
        # 根据回答状态生成不同的提示
        if answer == "未回答":
            prompt = f"""请用中文为以下未回答的问题提供专业分析：
            【问题】{question}
            【状态】候选人未作答
            
            请按以下格式提供：
            1. 问题考察重点分析
            2. 建议参考答案
            3. 回答策略建议
            保持结构清晰，使用以下模板：
            [考察重点]
            [参考答案]
            [回答建议]"""
        else:
            prompt = f"""请用中文分析以下面试回答：
            【问题】{question}
            【回答】{answer}
            
            请按以下格式提供：
            1. 回答质量评分（⭐️表示，1-5个）
            2. 三个具体改进建议
            3. 关键点覆盖分析
            使用模板：
            [评分] 
            [改进建议]
            1. 
            2. 
            3. 
            [关键点分析]"""

        if not DEEPSEEK_API_KEY:
            return "分析失败：未配置 DEEPSEEK_API_KEY（参见 .env.example）"

        try:
            response = requests.post(
                "https://api.deepseek.com/v1/chat/completions",
                json={
                    "model": "deepseek-chat",
                    "messages": [{
                        "role": "user",
                        "content": prompt
                    }]
                },
                headers={
                    "Authorization": f"Bearer {DEEPSEEK_API_KEY}",
                    "Content-Type": "application/json"
                },
                timeout=25
            )
            return response.json()['choices'][0]['message']['content']
        except Exception as e:
            return f"分析失败：{str(e)}"

    def stop_interview(self):
        """停止面试流程"""
        self.interview_active = False
        if hasattr(self, 'speech_processor') and self.speech_processor:
            self.speech_processor.stop_recording()
        
    def generate_report(self):
        """生成最终报告"""
        if self.camera.exit_flag or not self.questions:
            msg = "\n⚠️ 面试数据不完整，跳过报告生成"
            if self.camera.gui:
                self.camera.gui.update_text_display(msg)
            else:
                print(msg)
            return
            
        # 验证数据一致性
        valid_data = len(self.questions) == len(self.answers) == len(self.problems) == len(self.analysis)
        
        if not valid_data:
            msg = "\n⚠️ 数据不一致，报告可能不完整"
            if self.camera.gui:
                self.camera.gui.update_text_display(msg)
            else:
                print(msg)
            min_length = min(len(self.questions), len(self.answers), len(self.problems), len(self.analysis))
            self.questions = self.questions[:min_length]
            self.answers = self.answers[:min_length]
            self.problems = self.problems[:min_length]
            self.analysis = self.analysis[:min_length]
            self.question_scores = self.question_scores[:min_length]
            
        msg = "\n" + "="*40 + "\n正在生成分析报告..."
        if self.camera.gui:
            self.camera.gui.update_text_display(msg)
        else:
            print(msg)
        try:
            self.score_summary = self._calculate_final_score()
            report_file = self.report_generator.generate(
                job=self.selected_job,
                questions=self.questions,
                answers=self.answers,
                problems=self.problems,
                analysis=self.analysis,
                output_dir=self.session_dir,
                score_summary=self.score_summary,
                snapshot_records=self.interview_media.get("snapshot_records", []),
                video_path=self.interview_media.get("video_path")
            )
            report_abs_path = str(Path(report_file).resolve())
            session_abs_path = str(Path(self.session_dir).resolve()) if self.session_dir else ""
            info_msg = f"\n✅ 报告已生成: {report_abs_path}\n📁 会话目录: {session_abs_path}"
            print(info_msg)
            if self.camera.gui:
                self.camera.gui.update_text_display(info_msg)
                time.sleep(2)
                self.camera.gui.create_main_interface()
        except Exception as e:
            error_msg = f"❌ 报告生成失败：{str(e)}"
            print(error_msg)
            if self.session_dir:
                try:
                    self.session_dir.mkdir(parents=True, exist_ok=True)
                    error_log = self.session_dir / "report_error.log"
                    with open(error_log, "w", encoding="utf-8") as f:
                        f.write(f"time: {datetime.now().isoformat()}\n")
                        f.write(f"error: {str(e)}\n\n")
                        f.write(traceback.format_exc())
                    print(f"🧾 错误日志已保存: {error_log.resolve()}")
                except Exception as log_err:
                    print(f"写入 report_error.log 失败: {log_err}")
            if self.camera.gui:
                self.camera.gui.update_text_display(error_msg)
                if self.session_dir:
                    self.camera.gui.update_text_display(f"🧾 错误日志: {(self.session_dir / 'report_error.log').resolve()}")
                time.sleep(2)
                self.camera.gui.create_main_interface()
            else:
                print(error_msg)
