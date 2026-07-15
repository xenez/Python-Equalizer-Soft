import sys
import time
import numpy as np
import soundcard as sc
import queue
from PyQt6.QtCore import QTimer, Qt, QThread
from PyQt6.QtGui import QPainter, QColor, QLinearGradient, QGuiApplication, QMouseEvent
from PyQt6.QtWidgets import QApplication, QWidget

audio_queue = queue.Queue()

class AudioStreamWorker(QThread):
    def __init__(self):
        super().__init__()
        self.running = True
        self.current_device_name = ""

    def run(self):
        """Main flow controls session"""
        while self.running:
            try:
                self.start_audio_session()
            except Exception as e:
                print(f"[AUDIO] Error or device is disconected: {e}. Reconecting in 1 sec...")
                time.sleep(1)

    def start_audio_session(self):
        """initialize sound"""
        default_speaker = sc.default_speaker()
        self.current_device_name = default_speaker.name
        mic = sc.get_microphone(id=str(self.current_device_name), include_loopback=True)
        
        with mic.recorder(samplerate=44100) as recorder:
            print(f"[AUDIO] Session was started: {self.current_device_name}")
            check_counter = 0
            
            while self.running:
                data = recorder.record(numframes=1024)
                if np.any(data):
                    mono_data = np.mean(data, axis=1)
                    audio_queue.put(mono_data.copy())
                    
                check_counter += 1
                if check_counter > 40:
                    check_counter = 0
                    
                    if sc.default_speaker().name != self.current_device_name:
                        print(f"[AUDIO] Device changed!...")
                        break 

    def stop(self):
        self.running = False
        self.wait()

# - - - Settings - - - 
NUM_BARS = 28               
FPS = 60
SMOOTHING = 0.18            
MAX_BAR_HEIGHT = 120        
MAX_BAR_WIDTH = 12          
BAR_SPACING = 3             
COLOR_TOP = "#8AB7DD"       
COLOR_BOTTOM = "#66A2D9"    
# - - - - - - - - - - - 

class TaskbarEqulizer(QWidget):
    def __init__(self):
        super().__init__()
        self.audio_data = np.zeros(NUM_BARS)
        self.smooth_data = np.zeros(NUM_BARS)
        self.max_history = 0.01  
        
        self.audio_worker = AudioStreamWorker()
        self.audio_worker.start()
        
        self.init_window_settings()
        
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.update_animation)
        self.timer.start(int(1000 / FPS))

    def init_window_settings(self):
        total_width = NUM_BARS * (MAX_BAR_WIDTH + BAR_SPACING) - BAR_SPACING
        self.resize(total_width, MAX_BAR_HEIGHT + 20)
        
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint | 
            Qt.WindowType.WindowStaysOnTopHint | 
            Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setStyleSheet("background-color: transparent;")
        self.setWindowTitle("Taskbar Equalizer")

        screen = QGuiApplication.primaryScreen()
        screen_geo = screen.geometry()          
        available_geo = screen.availableGeometry() 

        tx = int((screen_geo.width() - total_width) / 2)
        ty = available_geo.height() - self.height() + 30 

        self.move(tx, ty)

    def mousePressEvent(self, event: QMouseEvent):
        if event.button() == Qt.MouseButton.RightButton:
            print("[APP] Closing.")
            self.close()
        super().mousePressEvent(event)

    def update_animation(self):
        has_new_data = False
        last_data = None
        
        while not audio_queue.empty():
            try:
                last_data = audio_queue.get_nowait()
                has_new_data = True
            except queue.Empty:
                break
        
        if has_new_data and last_data is not None:
            try:
                fft_data = np.abs(np.fft.rfft(last_data))
                
                current_max = np.max(fft_data) if len(fft_data) > 0 else 0.001
                if current_max > self.max_history:
                    self.max_history = current_max 
                else:
                    self.max_history = self.max_history * 0.995 + current_max * 0.005 

                norm_factor = self.max_history if self.max_history > 0.0001 else 1.0
                
                if len(fft_data) > NUM_BARS:
                    min_idx = 1 
                    max_idx = len(fft_data) - 1
                    indices = np.logspace(np.log10(min_idx), np.log10(max_idx), NUM_BARS + 1).astype(int)
                    
                    audio_bars = []
                    for i in range(NUM_BARS):
                        start = indices[i]
                        end = indices[i+1]
                        if start == end: 
                            end += 1 
                        
                        chunk = fft_data[start:end]
                        val = np.max(chunk) if len(chunk) > 0 else 0
                        boost = 1.0 + (i / NUM_BARS) * 4.5 
                        
                        audio_bars.append((val * boost / norm_factor) * MAX_BAR_HEIGHT)
                        
                    self.audio_data = np.clip(np.array(audio_bars), 0, MAX_BAR_HEIGHT)
            except Exception as e:
                print(f"Помилка розрахунку: {e}")

        self.smooth_data = self.smooth_data + (self.audio_data - self.smooth_data) * SMOOTHING
        
        if not has_new_data:
            self.audio_data *= 0.92 

        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)

        for i in range(NUM_BARS):
            h = int(self.smooth_data[i])
            if h < 4: h = 4

            x = i * (MAX_BAR_WIDTH + BAR_SPACING)
            y = self.height() - h

            gradient = QLinearGradient(float(x), float(y), float(x), float(self.height()))
            gradient.setColorAt(0.0, QColor(COLOR_TOP))
            gradient.setColorAt(1.0, QColor(COLOR_BOTTOM))

            painter.setBrush(gradient)
            painter.drawRoundedRect(x, y, MAX_BAR_WIDTH, h, 3, 3)
        
    def closeEvent(self, event):
        self.audio_worker.stop()
        event.accept()

if __name__ == "__main__":
    app = QApplication(sys.argv)
    equalizer = TaskbarEqulizer()
    equalizer.show()
    sys.exit(app.exec())
