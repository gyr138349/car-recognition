import sys
import cv2
from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, 
                             QHBoxLayout, QPushButton, QLabel, QFileDialog, 
                             QGroupBox, QProgressBar, QSpinBox, QMessageBox)
from PyQt5.QtCore import Qt, QThread, pyqtSignal
from PyQt5.QtGui import QImage, QPixmap, QFont
from ultralytics import YOLO


class VideoDetectionThread(QThread):
    """视频检测线程"""
    frame_signal = pyqtSignal(object)  # 发送处理后的帧
    finished_signal = pyqtSignal()  # 检测完成信号

    def __init__(self, video_path, model, conf_threshold=0.5):
        super().__init__()
        self.video_path = video_path
        self.model = model
        self.conf_threshold = conf_threshold
        self.is_running = True

    def run(self):
        """运行检测线程"""
        cap = cv2.VideoCapture(self.video_path)
        if not cap.isOpened():
            return

        while self.is_running:
            ret, frame = cap.read()
            if not ret:
                break

            # 使用YOLO进行检测
            results = self.model(frame, conf=self.conf_threshold, verbose=False)
            
            # 绘制检测结果
            annotated_frame = results[0].plot()
            
            # 转换颜色空间 BGR -> RGB
            annotated_frame = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
            
            # 发送处理后的帧
            self.frame_signal.emit(annotated_frame)

            # 控制播放速度
            cv2.waitKey(30)

        cap.release()
        self.finished_signal.emit()

    def stop(self):
        """停止检测"""
        self.is_running = False


class VehicleDetectionSystem(QMainWindow):
    """车辆识别系统主窗口"""

    def __init__(self):
        super().__init__()
        self.video_path = None
        self.model = None
        self.detection_thread = None
        
        # 初始化UI
        self.init_ui()
        
        # 加载YOLO模型
        self.load_model()

    def init_ui(self):
        """初始化用户界面"""
        self.setWindowTitle('车辆识别系统 - YOLOv8')
        self.setGeometry(100, 100, 1200, 800)
        self.setStyleSheet("""
            QMainWindow {
                background-color: #f0f2f5;
            }
            QGroupBox {
                font-weight: bold;
                border: 2px solid #1890ff;
                border-radius: 8px;
                margin-top: 10px;
                padding-top: 10px;
                background-color: white;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 5px;
                color: #1890ff;
            }
            QPushButton {
                background-color: #1890ff;
                color: white;
                border: none;
                padding: 10px 20px;
                border-radius: 5px;
                font-size: 14px;
                font-weight: bold;
                min-width: 120px;
            }
            QPushButton:hover {
                background-color: #40a9ff;
            }
            QPushButton:pressed {
                background-color: #096dd9;
            }
            QPushButton:disabled {
                background-color: #d9d9d9;
                color: #8c8c8c;
            }
            #stopButton {
                background-color: #ff4d4f;
            }
            #stopButton:hover {
                background-color: #ff7875;
            }
            QLabel {
                font-size: 14px;
            }
            QSpinBox {
                padding: 5px;
                border: 1px solid #d9d9d9;
                border-radius: 4px;
            }
        """)
        
        # 创建中央部件
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QVBoxLayout(central_widget)
        main_layout.setSpacing(15)
        main_layout.setContentsMargins(20, 20, 20, 20)
        
        # 标题标签
        title_label = QLabel('🚗 智能车辆识别系统')
        title_label.setFont(QFont('Microsoft YaHei', 24, QFont.Bold))
        title_label.setStyleSheet('color: #1890ff; padding: 10px;')
        title_label.setAlignment(Qt.AlignCenter)
        main_layout.addWidget(title_label)
        
        # 控制面板组
        control_group = QGroupBox('控制面板')
        control_layout = QHBoxLayout(control_group)
        
        # 浏览按钮
        self.browse_button = QPushButton('📁 浏览视频')
        self.browse_button.clicked.connect(self.browse_video)
        control_layout.addWidget(self.browse_button)
        
        # 视频路径显示
        self.path_label = QLabel('未选择视频文件')
        self.path_label.setStyleSheet('padding: 5px 15px; color: #666;')
        self.path_label.setMinimumWidth(400)
        control_layout.addWidget(self.path_label)
        
        # 置信度阈值设置
        conf_layout = QHBoxLayout()
        conf_label = QLabel('置信度阈值:')
        conf_layout.addWidget(conf_label)
        self.conf_spinbox = QSpinBox()
        self.conf_spinbox.setRange(1, 99)
        self.conf_spinbox.setValue(50)
        self.conf_spinbox.setSuffix('%')
        self.conf_spinbox.setMaximumWidth(80)
        conf_layout.addWidget(self.conf_spinbox)
        control_layout.addLayout(conf_layout)
        
        # 开始/停止按钮
        self.start_button = QPushButton('▶ 开始识别')
        self.start_button.clicked.connect(self.start_detection)
        self.start_button.setEnabled(False)
        control_layout.addWidget(self.start_button)
        
        self.stop_button = QPushButton('⏹ 停止识别')
        self.stop_button.setObjectName('stopButton')
        self.stop_button.clicked.connect(self.stop_detection)
        self.stop_button.setEnabled(False)
        control_layout.addWidget(self.stop_button)
        
        main_layout.addWidget(control_group)
        
        # 视频显示区域
        display_group = QGroupBox('实时检测画面')
        display_layout = QVBoxLayout(display_group)
        
        self.video_label = QLabel()
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setMinimumSize(1100, 600)
        self.video_label.setStyleSheet("""
            background-color: #1a1a2e;
            border-radius: 8px;
            color: #ffffff;
            font-size: 18px;
        """)
        self.video_label.setText('请选择视频文件并点击"开始识别"')
        display_layout.addWidget(self.video_label)
        
        main_layout.addWidget(display_group)
        
        # 状态栏
        self.statusBar().showMessage('就绪 - 请选择视频文件')
        self.statusBar().setStyleSheet('font-size: 13px;')

    def load_model(self):
        """加载YOLOv8模型"""
        try:
            self.statusBar().showMessage('正在加载YOLO模型，请稍候...')
            QApplication.processEvents()
            # 使用预训练的yolov8n模型，自动下载
            self.model = YOLO('yolov8n.pt')
            self.statusBar().showMessage('模型加载完成 - 就绪')
        except Exception as e:
            QMessageBox.critical(self, '错误', f'模型加载失败:\n{str(e)}')
            self.statusBar().showMessage('模型加载失败')

    def browse_video(self):
        """浏览选择视频文件"""
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            '选择车辆监控视频',
            '',
            '视频文件 (*.mp4 *.avi *.mov *.mkv *.wmv);;所有文件 (*)'
        )
        
        if file_path:
            self.video_path = file_path
            file_name = file_path.split('/')[-1] if '/' in file_path else file_path.split('\\')[-1]
            self.path_label.setText(f'已选择: {file_name}')
            self.path_label.setToolTip(file_path)
            self.start_button.setEnabled(True)
            self.statusBar().showMessage(f'已选择视频: {file_name}')

    def start_detection(self):
        """开始车辆检测"""
        if not self.video_path or not self.model:
            return
            
        # 更新按钮状态
        self.start_button.setEnabled(False)
        self.stop_button.setEnabled(True)
        self.browse_button.setEnabled(False)
        
        # 启动检测线程
        conf_threshold = self.conf_spinbox.value() / 100.0
        self.detection_thread = VideoDetectionThread(
            self.video_path, 
            self.model, 
            conf_threshold
        )
        self.detection_thread.frame_signal.connect(self.update_frame)
        self.detection_thread.finished_signal.connect(self.detection_finished)
        self.detection_thread.start()
        
        self.statusBar().showMessage('正在检测车辆...')

    def stop_detection(self):
        """停止检测"""
        if self.detection_thread and self.detection_thread.isRunning():
            self.detection_thread.stop()
            self.detection_thread.wait()

    def update_frame(self, frame):
        """更新视频帧显示"""
        height, width, channel = frame.shape
        bytes_per_line = 3 * width
        q_image = QImage(frame.data, width, height, bytes_per_line, QImage.Format_RGB888)
        
        # 缩放图像以适应显示区域
        scaled_pixmap = QPixmap.fromImage(q_image).scaled(
            self.video_label.size(),
            Qt.KeepAspectRatio,
            Qt.SmoothTransformation
        )
        
        self.video_label.setPixmap(scaled_pixmap)

    def detection_finished(self):
        """检测完成处理"""
        self.start_button.setEnabled(True)
        self.stop_button.setEnabled(False)
        self.browse_button.setEnabled(True)
        self.statusBar().showMessage('检测完成')

    def closeEvent(self, event):
        """关闭窗口时清理资源"""
        if self.detection_thread and self.detection_thread.isRunning():
            self.detection_thread.stop()
            self.detection_thread.wait()
        event.accept()


def main():
    app = QApplication(sys.argv)
    
    # 设置应用程序样式
    app.setStyle('Fusion')
    
    window = VehicleDetectionSystem()
    window.show()
    
    sys.exit(app.exec_())


if __name__ == '__main__':
    main()
