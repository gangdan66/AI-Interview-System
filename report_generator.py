from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import Paragraph
from reportlab.lib.enums import TA_JUSTIFY
from datetime import datetime
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from pathlib import Path

try:
    pdfmetrics.registerFont(TTFont('SimSun', 'C:/Windows/Fonts/simsun.ttc')) 
    pdfmetrics.registerFont(TTFont('SimHei', 'C:/Windows/Fonts/simhei.ttf'))
except:

    print("警告：使用备用中文字体，建议安装SimSun和SimHei字体")

class ReportGenerator:
    def __init__(self):
        self.styles = getSampleStyleSheet()
        self._create_custom_styles()

    def _create_custom_styles(self):
        # 创建自定义样式
        self.styles.add(ParagraphStyle(
            name='ChineseTitle',
            fontName='SimHei',
            fontSize=16,
            leading=22,
            spaceAfter=20,
            alignment=TA_JUSTIFY
        ))

        self.styles.add(ParagraphStyle(
            name='ChineseQuestion',
            fontName='SimHei',
            fontSize=12,
            leading=18,
            spaceAfter=6,
            textColor='#333333'
        ))

        self.styles.add(ParagraphStyle(
            name='ChineseContent',
            fontName='SimSun',
            fontSize=10,
            leading=15,
            spaceAfter=12,
            textColor='#666666'
        ))

    def generate(self, job, questions, answers, problems, analysis, output_dir=None, score_summary=None, snapshot_records=None, video_path=None):
        output_base = Path(output_dir) if output_dir else Path(".")
        output_base.mkdir(parents=True, exist_ok=True)
        filename = output_base / f"面试报告_{datetime.now().strftime('%Y%m%d%H%M%S')}.pdf"
        c = canvas.Canvas(str(filename), pagesize=letter)
        width, height = letter

        # 标题部分
        title = Paragraph(f"{job}岗位面试分析报告", self.styles['ChineseTitle'])
        title.wrapOn(c, width - 100, height)
        title.drawOn(c, 50, height - 50)

        y_position = height - 100
        score_summary = score_summary or {}
        snapshot_records = snapshot_records or []

        score_lines = [
            f"<b>面试总分：</b>{score_summary.get('total_score', 'N/A')} / 100",
            f"基础分：{score_summary.get('base_score', 50)}",
            f"题目得分总计：{score_summary.get('question_score_total', 0)}（每题10分）",
            f"肩膀消失次数：{score_summary.get('shoulder_lost_count', 0)}，扣分：-{score_summary.get('shoulder_penalty', 0)}",
            f"负面表情次数：{score_summary.get('negative_emotion_count', 0)}，扣分：-{score_summary.get('emotion_penalty', 0)}",
            f"视频文件：{Path(video_path).name if video_path else '无'}",
        ]
        score_text = "<br/>".join(score_lines)
        score_para = Paragraph(f"<font name='SimSun' size=10>{score_text}</font>", self.styles['ChineseContent'])
        score_para.wrapOn(c, width - 100, 140)
        score_para.drawOn(c, 50, y_position - score_para.height)
        y_position -= score_para.height + 18

        question_scores = score_summary.get("question_scores", [])
        content = [
            ("问题", questions),
            ("回答", answers),
            ("问题标记", problems),
            ("专家建议", analysis)
        ]

        for i in range(len(questions)):
            for section_idx, (section_name, data_list) in enumerate(content):
                if y_position < 100:
                    c.showPage()
                    y_position = height - 50

                if section_name == "问题":
                    q_score = question_scores[i] if i < len(question_scores) else "N/A"
                    section_title = f"<b>{section_name} {i + 1}（得分: {q_score}/10）:</b>"
                else:
                    section_title = f"<b>{section_name} {i + 1}:</b>"

                if section_name == "问题":
                    text = f"<font name='SimHei' size=12>{section_title} {data_list[i]}</font>"

                elif section_name == "回答":
                    answer_text = answers[i] if i < len(answers) else "未回答"
                    if answer_text == "未回答":
                        analysis_content = analysis[i] if i < len(analysis) else "无建议"
                        text = f"<font name='SimHei' size=10>{section_title}</font><br/>" + \
                               f"<font color='red'>⛔ 未回答</font><br/>" + \
                               f"<font name='SimSun' size=10>专家建议：{analysis_content}</font>"
                    elif not answer_text.strip():
                        text = f"<font name='SimHei' size=10>{section_title}</font><br/>" + \
                               f"<font color='orange'>⚠️ 识别失败</font><br/>" + \
                               f"<font name='SimSun' size=10>请检查麦克风或网络连接</font>"
                    else:
                        text = f"<font name='SimHei' size=10>{section_title}</font><br/>" + \
                               f"<font name='SimSun' size=10>{answer_text}</font>"

                elif section_name == "专家建议":
                    # 处理专家建议的特殊格式
                    analysis_text = data_list[i] if i < len(data_list) else '无建议'
                    # 规范化换行和格式，移除评分部分
                    analysis_text = analysis_text.replace('\n', '<br/>')
                    # 移除评分相关内容
                    if '[评分]' in analysis_text:
                        analysis_text = analysis_text.split('[改进建议]')[-1]
                    analysis_text = analysis_text.replace('[改进建议]', '<b>[改进建议]</b>')
                    analysis_text = analysis_text.replace('[关键点分析]', '<br/><b>[关键点分析]</b>')
                    text = f"<font name='SimHei' size=10>{section_title}</font><br/>" + \
                           f"<font name='SimSun' size=10>{analysis_text}</font>"
                else:
                    text = f"<font name='SimHei' size=10>{section_title}</font><br/>" + \
                           f"<font name='SimSun' size=10>{data_list[i] if i < len(data_list) else '无'}</font>"

                p = Paragraph(text, self.styles['ChineseContent'])
                p.wrapOn(c, width - 100, 50)
                p.drawOn(c, 50, y_position - p.height)
                y_position -= p.height + 15

            y_position -= 20  # 问题之间额外间距

        if y_position < 160:
            c.showPage()
            y_position = height - 50
        snapshot_title = Paragraph("<b>过程截图记录（每10秒）</b>", self.styles['ChineseQuestion'])
        snapshot_title.wrapOn(c, width - 100, 40)
        snapshot_title.drawOn(c, 50, y_position - snapshot_title.height)
        y_position -= snapshot_title.height + 10

        if not snapshot_records:
            snapshot_text = Paragraph("<font name='SimSun' size=10>无截图记录</font>", self.styles['ChineseContent'])
            snapshot_text.wrapOn(c, width - 100, 40)
            snapshot_text.drawOn(c, 50, y_position - snapshot_text.height)
            y_position -= snapshot_text.height + 10
        else:
            for idx, item in enumerate(snapshot_records, 1):
                if y_position < 90:
                    c.showPage()
                    y_position = height - 50
                row = (
                    f"{idx}. 时间: {item.get('timestamp', 'N/A')} | 截图: {item.get('screenshot', 'N/A')} | "
                    f"表情: {item.get('emotion', 'unknown')}({item.get('emotion_confidence', 0):.2f}) | "
                    f"肩膀消失: {'是' if item.get('shoulder_lost') else '否'}"
                )
                p = Paragraph(f"<font name='SimSun' size=9>{row}</font>", self.styles['ChineseContent'])
                p.wrapOn(c, width - 100, 35)
                p.drawOn(c, 50, y_position - p.height)
                y_position -= p.height + 6

        c.save()
        print(f"\n报告已生成：{filename}")
        return str(filename)
