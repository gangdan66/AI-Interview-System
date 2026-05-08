from gui import InterviewGUI
import tkinter as tk

def main():
    print("正在启动智能面试系统 GUI...")
    root = tk.Tk()
    app = InterviewGUI(root)
    print("GUI 已启动，请在窗口中操作。")
    root.mainloop()

if __name__ == "__main__":
    main()