import speech_recognition as sr
import re
import time

class SpeechProcessor:
    def __init__(self):
        self.recognizer = sr.Recognizer()
        self.timeout_flag = False
        self.use_google = True

    def _open_microphone(self):
        """每次录音重新初始化麦克风，避免设备状态异常导致流失效。"""
        try:
            return sr.Microphone()
        except Exception as e:
            raise RuntimeError(f"麦克风初始化失败：{e}")

    def record_answer(self, max_retries=3):
        answer = ""
        markers = []
        last_word_time = time.time()
        
        try:
            with self._open_microphone() as source:
                self.recognizer.adjust_for_ambient_noise(source)
                print("开始录音...")

                while not self.timeout_flag:
                    try:
                        audio = self.recognizer.listen(source, timeout=1, phrase_time_limit=5)

                        # 尝试使用Google语音识别，带重试机制
                        for attempt in range(max_retries):
                            try:
                                if self.use_google:
                                    text = self.recognizer.recognize_google(audio, language='zh-CN')
                                else:
                                    text = self.recognizer.recognize_sphinx(audio, language='zh-CN')
                                break
                            except sr.RequestError:
                                if attempt == max_retries - 1:
                                    print("网络连接失败，尝试本地语音识别...")
                                    text = self.recognizer.recognize_sphinx(audio, language='zh-CN')
                                else:
                                    print(f"识别失败，正在重试({attempt + 1}/{max_retries})...")
                                    time.sleep(1)
                                    continue

                        fillers = re.findall(r'额+|嗯+|啊+', text)
                        if fillers:
                            markers.append(f"填充词：{','.join(set(fillers))}")

                        current_time = time.time()
                        if current_time - last_word_time > 2:
                            markers.append(f"长停顿：{round(current_time - last_word_time)}秒")
                        last_word_time = current_time

                        answer += text + "。"
                        print(f"识别到回答：{text}")

                    except sr.WaitTimeoutError:
                        if time.time() - last_word_time >= 2:
                            markers.append(f"长停顿：{round(time.time() - last_word_time)}秒")
                    except (sr.UnknownValueError, sr.RequestError):
                        continue
                    except Exception as e:
                        print(f"识别错误：{str(e)}")
                        print("请检查网络连接或麦克风设置")
                        break
        except Exception as e:
            print(f"录音设备错误：{e}")
            return "", ["- 麦克风初始化或访问失败"]
        
        return answer, markers

    def set_timeout_flag(self):
        self.timeout_flag = True
        
    def stop_recording(self):
        """停止当前录音过程"""
        self.timeout_flag = True

    def test_recognition(self, phrase_time_limit=5):
        """执行一次语音识别测试"""
        with self._open_microphone() as source:
            self.recognizer.adjust_for_ambient_noise(source, duration=0.5)
            try:
                # 放宽等待开始说话的时间，减少误判超时
                audio = self.recognizer.listen(source, timeout=8, phrase_time_limit=phrase_time_limit)
            except sr.WaitTimeoutError:
                raise RuntimeError("未检测到语音输入，请点击测试后在8秒内开始说话。")

        if self.use_google:
            try:
                return self.recognizer.recognize_google(audio, language='zh-CN')
            except sr.UnknownValueError:
                raise RuntimeError("识别不到清晰语音，请靠近麦克风并提高音量后重试。")
            except sr.RequestError:
                raise RuntimeError("在线语音识别服务不可用，请检查网络后重试。")

        try:
            return self.recognizer.recognize_sphinx(audio, language='zh-CN')
        except sr.UnknownValueError:
            raise RuntimeError("本地识别不到清晰语音，请靠近麦克风并提高音量后重试。")
