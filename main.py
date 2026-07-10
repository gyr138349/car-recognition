import sys
import cv2
import numpy as np
from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, 
                             QHBoxLayout, QPushButton, QLabel, QFileDialog, 
                             QGroupBox, QSpinBox, QMessageBox, QTextEdit,
                             QSplitter, QFrame, QCheckBox, QScrollArea)
from PyQt5.QtCore import Qt, QThread, pyqtSignal, QTimer
from PyQt5.QtGui import QImage, QPixmap, QFont, QColor
from ultralytics import YOLO


class VideoDetectionThread(QThread):
    """视频检测线程 - 集成多种AI检测能力"""
    frame_signal = pyqtSignal(object)  # 发送处理后的帧
    info_signal = pyqtSignal(str)  # 发送检测信息
    stats_signal = pyqtSignal(dict)  # 发送实时统计信息
    finished_signal = pyqtSignal()  # 检测完成信号

    def __init__(self, video_path, vehicle_model, face_model, conf_threshold=0.5,
                 enable_speed=False, enable_lane=False):
        super().__init__()
        self.video_path = video_path
        self.vehicle_model = vehicle_model  # 车辆检测模型
        self.face_model = face_model  # 人脸检测模型
        self.conf_threshold = conf_threshold
        self.is_running = True
        
        # 功能开关
        self.enable_speed = enable_speed
        self.enable_lane = enable_lane
        
        # 目标追踪器字典 {track_id: {'bbox', 'plate', 'faces', 'violations'}}
        self.trackers = {}
        self.frame_count = 0
        
        # -------------------- 测速相关 --------------------
        self.speed_history = {}       # track_id -> [(frame_count, cx, cy, bbox_height), ...]
        self.speeds = {}              # track_id -> current_speed_kmh
        self.pixel_to_meter = 0.0     # 像素到米的校准比例
        self.fps = 25.0               # 视频FPS
        self.speed_window = 10        # 滑动窗口帧数
        self.speed_smoothing = {}     # 速度平滑 {track_id: smoothed_speed}
        self.speed_limit = 60.0       # 超速阈值 (km/h)
        
        # -------------------- 车道识别相关 --------------------
        self.lane_cache = None        # 缓存车道线结果
        self.lane_cache_frame = 0     # 缓存帧号
        self.lane_cache_interval = 5  # 每N帧重新检测一次车道
        
    def run(self):
        """运行检测线程"""
        cap = cv2.VideoCapture(self.video_path)
        if not cap.isOpened():
            return

        self.fps = cap.get(cv2.CAP_PROP_FPS)
        if self.fps <= 0:
            self.fps = 25.0

        while self.is_running:
            ret, frame = cap.read()
            if not ret:
                break
            
            self.frame_count += 1
            frame_h, frame_w = frame.shape[:2]
            
            # ---------- 车道线检测 ----------
            lane_info = None
            if self.enable_lane:
                lane_info = self.detect_lanes(frame)
                if lane_info and lane_info['valid']:
                    self.draw_lanes(frame, lane_info)
            
            # 1. 车辆检测（带追踪）
            vehicle_results = self.vehicle_model.track(
                frame, 
                conf=self.conf_threshold, 
                persist=True,
                verbose=False,
                tracker='botsort.yaml',
                classes=[2, 3, 5, 7]  # car, motorcycle, bus, truck
            )
            
            detected_info = []
            stats_data = {'vehicles': 0, 'plates': 0, 'faces': 0, 'violations': 0,
                          'speeding': 0, 'lanes': 0}
            
            # 处理检测结果
            if vehicle_results[0].boxes is not None:
                for box in vehicle_results[0].boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    track_id = int(box.id[0]) if box.id is not None else -1
                    cls_id = int(box.cls[0])
                    class_name = vehicle_results[0].names[cls_id]
                    confidence = float(box.conf[0])
                    
                    stats_data['vehicles'] += 1
                    cx = (x1 + x2) // 2
                    cy = (y1 + y2) // 2
                    bbox_h = y2 - y1
                    
                    # ---------- 测速 ----------
                    speed_kmh = 0.0
                    is_speeding = False
                    if self.enable_speed and track_id >= 0:
                        speed_kmh = self.compute_speed(track_id, cx, cy, bbox_h)
                        if speed_kmh > self.speed_limit:
                            stats_data['speeding'] += 1
                            is_speeding = True
                    
                    # ---------- 判断车道 ----------
                    lane_num = 0
                    if self.enable_lane and lane_info and lane_info['valid']:
                        lane_num = self.get_vehicle_lane(cx, cy, lane_info, frame_w)
                        if lane_num > 0:
                            stats_data['lanes'] += 1
                    
                    # 绘制车辆边框
                    color = (0, 0, 255) if is_speeding else (255, 100, 0)
                    border_thickness = 4 if is_speeding else 3
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, border_thickness)
                    
                    # 2. 车牌识别
                    plate_info = self.detect_license_plate(frame, x1, y1, x2, y2)
                    if plate_info['detected']:
                        stats_data['plates'] += 1
                    
                    # 3. 人脸检测
                    faces_info = self.detect_faces_in_vehicle(frame, x1, y1, x2, y2)
                    if faces_info:
                        stats_data['faces'] += 1
                    
                    # 4. 违规行为检测
                    violations = self.detect_violations(frame, x1, y1, x2, y2, faces_info)
                    if violations:
                        stats_data['violations'] += 1
                    
                    # 汇总车辆信息标签
                    label_parts = [f'{class_name} #{track_id}']
                    if self.enable_speed and speed_kmh > 0:
                        label_parts.append(f'{speed_kmh:.0f}km/h')
                    if self.enable_lane and lane_num > 0:
                        label_parts.append(f'车道{lane_num}')
                    
                    vehicle_text = ' | '.join(label_parts)
                    label_size, _ = cv2.getTextSize(vehicle_text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
                    label_height = 35
                    
                    # 绘制标签背景
                    cv2.rectangle(frame, (x1, y1 - label_height), 
                                 (x1 + label_size[0] + 10, y1), color, -1)
                    cv2.putText(frame, vehicle_text, (x1 + 5, y1 - 12), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
                    
                    # 显示车牌信息
                    if plate_info['detected']:
                        plate_color = (0, 255, 0)
                        px1, py1, px2, py2 = plate_info['bbox']
                        cv2.rectangle(frame, (px1, py1), (px2, py2), plate_color, 2)
                        cv2.putText(frame, f'Plate: {plate_info["text"]}', 
                                   (px1, py1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, plate_color, 2)
                        detected_info.append(f'🚗 {class_name}#{track_id} | 🎫 车牌: {plate_info["text"]}')
                    else:
                        detected_info.append(f'🚗 {class_name}#{track_id}')
                    
                    # 速度信息
                    if self.enable_speed and speed_kmh > 0:
                        speed_txt = f'⚡ {speed_kmh:.0f}km/h {"超速!" if is_speeding else ""}'
                        detected_info.append(f'   {speed_txt}')
                    # 车道信息
                    if self.enable_lane and lane_num > 0:
                        detected_info.append(f'   🛣 第{lane_num}车道')
                    
                    # 显示人脸
                    for face in faces_info:
                        fx1, fy1, fx2, fy2 = face['bbox']
                        cv2.rectangle(frame, (fx1, fy1), (fx2, fy2), (0, 165, 255), 2)
                        cv2.putText(frame, 'Face', (fx1, fy1 - 5), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 165, 255), 2)
                    
                    # 违规行为
                    violation_y_offset = y2 + 20
                    for v_type, v_conf in violations.items():
                        v_color = (0, 0, 255)
                        txt_map = {'no_seatbelt': '⚠ 未系安全带',
                                   'phone_usage': '📱 接打电话',
                                   'littering': '🗑 车窗抛物'}
                        if v_type in txt_map:
                            cv2.putText(frame, txt_map[v_type], (x1, violation_y_offset), 
                                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, v_color, 2)
                            violation_y_offset += 25
                            detected_info.append(f'   {txt_map[v_type]} ({v_conf:.0%})')
            
            # 测速参考信息
            if self.enable_speed:
                self.draw_speed_reference(frame)
            
            # 发送信息到UI
            if detected_info:
                self.info_signal.emit('\n'.join(detected_info))
            self.stats_signal.emit(stats_data)
            
            # 转换颜色空间 BGR -> RGB
            annotated_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            self.frame_signal.emit(annotated_frame)

            cv2.waitKey(30)

        cap.release()
        self.finished_signal.emit()

    def detect_license_plate(self, frame, vx1, vy1, vx2, vy2):
        """在车辆区域检测车牌"""
        # 扩展搜索区域（车牌可能在车辆下方）
        search_area = frame[max(0, vy1):min(frame.shape[0], vy2 + int((vy2-vy1)*0.3)), 
                           max(0, vx1):min(frame.shape[0], vx2)]
        
        if search_area.size == 0:
            return {'detected': False, 'text': '', 'bbox': []}
        
        # 使用车辆模型检测车牌（COCO数据集没有车牌类别，这里用启发式方法）
        # 在实际应用中应使用专门的车牌识别模型如LPRNet或PaddleOCR
        
        # 简单的车牌区域检测：查找符合车牌比例的矩形区域（黄色/白色/蓝色）
        hsv_search = cv2.cvtColor(search_area, cv2.COLOR_BGR2HSV)
        
        # 蓝色范围（蓝牌）
        blue_lower = np.array([90, 50, 50])
        blue_upper = np.array([130, 255, 255])
        blue_mask = cv2.inRange(hsv_search, blue_lower, blue_upper)
        
        # 黄色范围（黄牌）
        yellow_lower = np.array([15, 50, 50])
        yellow_upper = np.array([35, 255, 255])
        yellow_mask = cv2.inRange(hsv_search, yellow_lower, yellow_upper)
        
        # 绿色范围（新能源绿牌）
        green_lower = np.array([40, 50, 50])
        green_upper = np.array([80, 255, 255])
        green_mask = cv2.inRange(hsv_search, green_lower, green_upper)
        
        combined_mask = blue_mask | yellow_mask | green_mask
        
        contours, _ = cv2.findContours(combined_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        plate_candidates = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area > 500:  # 过滤小噪声
                x, y, w, h = cv2.boundingRect(cnt)
                aspect_ratio = w / float(h)
                # 车牌比例通常在 3:1 到 5:1 之间
                if 2.5 < aspect_ratio < 5.5 and h > 15:
                    plate_candidates.append({
                        'area': area,
                        'bbox': [vx1 + x, vy1 + y, vx1 + x + w, vy1 + y + h],
                        'ratio': aspect_ratio
                    })
        
        # 选择最佳候选
        if plate_candidates:
            best_plate = max(plate_candidates, key=lambda p: p['area'])
            # 模拟车牌号（实际应用需接入OCR）
            plate_num = self.generate_mock_plate()
            return {
                'detected': True, 
                'text': plate_num, 
                'bbox': best_plate['bbox']
            }
        
        return {'detected': False, 'text': '', 'bbox': []}
    
    def generate_mock_plate(self):
        """生成模拟车牌号"""
        provinces = ['京', '津', '沪', '渝', '冀', '豫', '云', '辽', '黑', '湘', '皖', '鲁', '新', '苏', '浙', '赣', '鄂', '桂', '甘', '晋', '蒙', '陕', '吉', '闽', '贵', '粤', '川', '青', '藏', '琼']
        letters = 'ABCDEFGHJKLMNPQRSTUVWXYZ'
        import random
        province = random.choice(provinces)
        letter = random.choice(letters)
        numbers = ''.join([str(random.randint(0, 9)) for _ in range(5)])
        return f'{province}{letter}{numbers}'
    
    def detect_faces_in_vehicle(self, frame, vx1, vy1, vx2, vy2):
        """在车辆内部区域检测人脸"""
        # 提取车辆内部区域（上半部分，车窗位置）
        window_top = max(0, vy1)
        window_bottom = min(frame.shape[0], vy1 + int((vy2 - vy1) * 0.6))
        window_left = max(0, vx1 + int((vx2 - vx1) * 0.1))
        window_right = min(frame.shape[1], vx2 - int((vx2 - vx1) * 0.1))
        
        roi = frame[window_top:window_bottom, window_left:window_right]
        
        if roi.size == 0 or roi.shape[0] < 30 or roi.shape[1] < 30:
            return []
        
        faces = []
        try:
            # 使用人脸模型检测
            results = self.face_model(roi, conf=0.4, verbose=False)
            
            if results[0].boxes is not None:
                for box in results[0].boxes:
                    fx1, fy1, fx2, fy2 = map(int, box.xyxy[0])
                    confidence = float(box.conf[0])
                    
                    # 转换回原图坐标
                    abs_bbox = [
                        window_left + fx1, 
                        window_top + fy1, 
                        window_left + fx2, 
                        window_top + fy2
                    ]
                    
                    faces.append({
                        'bbox': abs_bbox,
                        'confidence': confidence
                    })
        except Exception as e:
            pass
            
        return faces
    
    def detect_violations(self, frame, vx1, vy1, vx2, vy2, faces):
        """检测违规行为：未系安全带、接打电话、车窗抛物"""
        violations = {}
        
        if len(faces) == 0:
            return violations
        
        # 获取驾驶员区域（假设左侧驾驶位）
        driver_region_x1 = vx1 + int((vx2 - vx1) * 0.2)
        driver_region_x2 = vx1 + int((vx2 - vx1) * 0.55)
        driver_region_y1 = vy1 + int((vy2 - vy1) * 0.25)
        driver_region_y2 = vy1 + int((vy2 - vy1) * 0.75)
        
        driver_faces = [f for f in faces if 
                       driver_region_x1 <= f['bbox'][0] and f['bbox'][2] <= driver_region_x2 and
                       driver_region_y1 <= f['bbox'][1]]
        
        if not driver_faces:
            return violations
        
        # 检测安全带（基于颜色和位置的启发式方法）
        seatbelt_status = self.check_seatbelt(frame, driver_region_x1, driver_region_y1, 
                                              driver_region_x2, driver_region_y2, driver_faces)
        if seatbelt_status < 0.5:
            violations['no_seatbelt'] = 1 - seatbelt_status
        
        # 检测打电话行为（检查手部是否在脸部附近）
        phone_status = self.check_phone_usage(frame, driver_faces)
        if phone_status > 0.5:
            violations['phone_usage'] = phone_status
        
        # 检测车窗抛物（检测车窗外是否有移动物体）
        littering_status = self.check_littering(frame, vx1, vy1, vx2, vy2)
        if littering_status > 0.5:
            violations['littering'] = littering_status
        
        return violations
    
    def check_seatbelt(self, frame, x1, y1, x2, y2, faces):
        """检查是否系安全带"""
        try:
            roi = frame[y1:y2, x1:x2]
            if roi.size == 0:
                return 0.5
                
            hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
            
            # 安全带通常是黑色/深灰色
            black_lower = np.array([0, 0, 0])
            black_upper = np.array([180, 80, 80])
            mask = cv2.inRange(hsv, black_lower, black_upper)
            
            # 查找对角线方向的线条（安全带特征）
            edges = cv2.Canny(mask, 50, 150)
            lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=30, 
                                    minLineLength=40, maxLineGap=10)
            
            if lines is not None:
                diagonal_lines = []
                for line in lines:
                    x1_l, y1_l, x2_l, y2_l = line[0]
                    angle = np.arctan2(y2_l - y1_l, x2_l - x1_l) * 180 / np.pi
                    # 安全带通常呈45度角左右
                    if 30 < abs(angle) < 60:
                        diagonal_lines.append(abs(angle))
                
                if len(diagonal_lines) >= 1:
                    return 0.9  # 检测到安全带
                    
            return 0.2  # 未检测到安全带
        except:
            return 0.5
    
    def check_phone_usage(self, frame, faces):
        """检查是否接打电话"""
        if not faces:
            return 0.0
            
        for face in faces:
            fx1, fy1, fx2, fy2 = face['bbox']
            
            # 扩展脸部区域下方和侧方寻找手部
            search_region = frame[
                max(0, fy1):min(frame.shape[0], fy2 + int((fy2-fy1)*0.8)),
                max(0, fx1 - int((fx2-fx1)*0.5)):min(frame.shape[1], fx2 + int((fx2-fx1)*0.5))
            ]
            
            if search_region.size == 0:
                continue
            
            # 使用肤色检测找手部
            hsv = cv2.cvtColor(search_region, cv2.COLOR_BGR2HSV)
            skin_lower = np.array([0, 20, 70], dtype=np.uint8)
            skin_upper = np.array([20, 255, 255], dtype=np.uint8)
            skin_mask = cv2.inRange(hsv, skin_lower, skin_upper)
            
            # 检测耳朵附近是否有肤色区域（手持手机特征）
            ear_region = skin_mask[:, :int(skin_mask.shape[1]*0.3)]  # 左耳区域
            if np.sum(ear_region) > 500:
                return 0.85
        
        return 0.0
    
    def check_littering(self, frame, vx1, vy1, vx2, vy2):
        """检查车窗抛物行为"""
        try:
            # 检查车窗外的区域
            side_margin = int((vx2 - vx1) * 0.15)
            
            # 检查右侧（副驾一侧）外部
            right_side = frame[vy1:vy2, min(vx2, frame.shape[1]-side_margin):frame.shape[1]]
            
            if right_side.size == 0:
                return 0.0
            
            hsv = cv2.cvtColor(right_side, cv2.COLOR_BGR2HSV)
            
            # 检测亮色物体（可能为抛出物）
            bright_lower = np.array([0, 0, 200])
            bright_upper = np.array([180, 50, 255])
            bright_mask = cv2.inRange(hsv, bright_lower, bright_upper)
            
            contours, _ = cv2.findContours(bright_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            for cnt in contours:
                area = cv2.contourArea(cnt)
                if 200 < area < 3000:  # 可能是小型物体
                    x, y, w, h = cv2.boundingRect(cnt)
                    # 检查是否正在移动（简单判断：非规则形状）
                    extent = area / (w * h)
                    if 0.3 < extent < 0.9:
                        return 0.75
                        
            return 0.0
        except:
            return 0.0

    # =================== 测速功能 ===================
    def compute_speed(self, track_id, cx, cy, bbox_h):
        """计算车辆速度 (km/h)"""
        if track_id not in self.speed_history:
            self.speed_history[track_id] = []
        history = self.speed_history[track_id]
        history.append((self.frame_count, cx, cy, bbox_h))
        if len(history) > self.speed_window:
            history.pop(0)
        if len(history) < 3:
            self.speeds[track_id] = 0.0
            self.speed_smoothing[track_id] = 0.0
            return 0.0
        first_frame, first_cx, first_cy, first_bbox_h = history[0]
        last_frame, last_cx, last_cy, last_bbox_h = history[-1]
        frame_diff = last_frame - first_frame
        if frame_diff <= 0:
            return self.speed_smoothing.get(track_id, 0.0)
        pixel_displacement = np.sqrt((last_cx - first_cx)**2 + (last_cy - first_cy)**2)
        # 动态校准
        if self.pixel_to_meter <= 0 or self.frame_count % 30 == 0:
            self.pixel_to_meter = self.calibrate_pixel_to_meter(bbox_h)
        if self.pixel_to_meter > 0:
            distance_m = pixel_displacement * self.pixel_to_meter
        else:
            distance_m = pixel_displacement * (1.5 / max(bbox_h, 1))
        time_s = frame_diff / self.fps
        speed_ms = distance_m / time_s if time_s > 0 else 0
        speed_kmh = speed_ms * 3.6
        if speed_kmh > 300:
            speed_kmh = self.speed_smoothing.get(track_id, 0.0)
        alpha = 0.3
        prev_speed = self.speed_smoothing.get(track_id, speed_kmh)
        smoothed = alpha * speed_kmh + (1 - alpha) * prev_speed
        self.speeds[track_id] = speed_kmh
        self.speed_smoothing[track_id] = smoothed
        self.clean_speed_history()
        return smoothed

    def calibrate_pixel_to_meter(self, bbox_h):
        """估算像素到米的转换比例"""
        if bbox_h <= 0:
            return 0.0
        estimated_meters = 1.5 if bbox_h < 200 else 2.5
        return estimated_meters / bbox_h

    def clean_speed_history(self):
        """清理过期的速度历史"""
        stale_threshold = self.speed_window * 5
        for tid, hist in list(self.speed_history.items()):
            if len(hist) > 0 and (self.frame_count - hist[-1][0]) > stale_threshold:
                self.speed_history.pop(tid, None)
                self.speeds.pop(tid, None)
                self.speed_smoothing.pop(tid, None)

    def draw_speed_reference(self, frame):
        """在画面上绘制测速参考信息"""
        h, w = frame.shape[:2]
        overlay = frame.copy()
        cv2.rectangle(overlay, (w - 280, 10), (w - 10, 110), (30, 30, 30), -1)
        cv2.addWeighted(overlay, 0.5, frame, 0.5, 0, frame)
        cv2.putText(frame, 'SPEED MONITOR', (w - 270, 35),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        cv2.putText(frame, f'FPS: {self.fps:.1f} | Limit: {self.speed_limit}km/h', (w - 270, 60),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        cv2.putText(frame, f'Calib: {self.pixel_to_meter:.4f} m/px', (w - 270, 85),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        if self.speeds:
            avg_speed = sum(self.speeds.values()) / len(self.speeds)
            cv2.putText(frame, f'Avg Speed: {avg_speed:.1f} km/h', (w - 270, 105),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

    # =================== 车道识别功能 ===================
    def detect_lanes(self, frame):
        """检测车道线"""
        h, w = frame.shape[:2]
        if (self.lane_cache is not None and 
            self.frame_count - self.lane_cache_frame < self.lane_cache_interval):
            return self.lane_cache
        roi_top = int(h * 0.55)
        roi = frame[roi_top:h, 0:w]
        roi_h, roi_w = roi.shape[:2]
        if roi.size == 0:
            return {'valid': False}
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blurred, 50, 150)
        mask = np.zeros_like(edges)
        roi_pts = np.array([[
            (int(roi_w * 0.05), roi_h),
            (int(roi_w * 0.35), int(roi_h * 0.1)),
            (int(roi_w * 0.65), int(roi_h * 0.1)),
            (int(roi_w * 0.95), roi_h)
        ]], dtype=np.int32)
        cv2.fillPoly(mask, roi_pts, 255)
        masked_edges = cv2.bitwise_and(edges, mask)
        lines = cv2.HoughLinesP(masked_edges, 1, np.pi / 180, 50,
                                minLineLength=80, maxLineGap=80)
        left_lines, right_lines = [], []
        if lines is not None:
            for line in lines:
                x1, y1, x2, y2 = line[0]
                if abs(x2 - x1) < 5:
                    continue
                slope = (y2 - y1) / (x2 - x1)
                if 0.4 < abs(slope) < 4.0:
                    (left_lines if slope < 0 else right_lines).append((x1, y1, x2, y2))
        left_fit = self._fit_lane_line(left_lines, roi_h)
        right_fit = self._fit_lane_line(right_lines, roi_h)
        result = {
            'valid': left_fit is not None or right_fit is not None,
            'left_line': left_fit,
            'right_line': right_fit,
            'roi_top': roi_top,
        }
        self.lane_cache = result
        self.lane_cache_frame = self.frame_count
        return result

    def _fit_lane_line(self, line_segments, roi_h):
        """拟合单条车道线，返回 ((x_top, y_top), (x_bottom, y_bottom)) 或 None"""
        if len(line_segments) < 2:
            if len(line_segments) == 1:
                x1, y1, x2, y2 = line_segments[0]
                return ((x1, y1), (x2, y2))
            return None
        all_points = []
        for x1, y1, x2, y2 in line_segments:
            all_points.append([x1, y1])
            all_points.append([x2, y2])
        if not all_points:
            return None
        points = np.array(all_points)
        try:
            vx, vy, cx, cy = cv2.fitLine(points, cv2.DIST_L2, 0, 0.01, 0.01)
            slope = vy / vx if vx != 0 else 999
            intercept = cy - slope * cx
            y_top = 0
            x_top = int(intercept)
            y_bottom = roi_h
            x_bottom = int(slope * y_bottom + intercept)
        except:
            xs = points[:, 0]
            ys = points[:, 1]
            coeffs = np.polyfit(ys, xs, 1)
            slope, intercept = coeffs[0], coeffs[1]
            y_top = 0
            x_top = int(intercept)
            y_bottom = roi_h
            x_bottom = int(slope * y_bottom + intercept)
        x_top = max(0, min(x_top, 3000))
        x_bottom = max(0, min(x_bottom, 3000))
        return ((x_top, y_top), (x_bottom, y_bottom))

    def draw_lanes(self, frame, lane_info):
        """在画面上绘制车道线"""
        h, w = frame.shape[:2]
        roi_top = lane_info['roi_top']
        overlay = frame.copy()
        lane_color = (0, 255, 128)
        if lane_info['left_line'] and lane_info['right_line']:
            left_pts = lane_info['left_line']
            right_pts = lane_info['right_line']
            poly_pts = np.array([
                [left_pts[0][0], roi_top + left_pts[0][1]],
                [left_pts[1][0], roi_top + left_pts[1][1]],
                [right_pts[1][0], roi_top + right_pts[1][1]],
                [right_pts[0][0], roi_top + right_pts[0][1]],
            ], dtype=np.int32)
            cv2.fillPoly(overlay, [poly_pts], (0, 255, 128, 40))
            cv2.addWeighted(overlay, 0.15, frame, 0.85, 0, frame)
        for side, line_key in [('L', 'left_line'), ('R', 'right_line')]:
            if lane_info.get(line_key):
                pt1 = (lane_info[line_key][0][0], roi_top + lane_info[line_key][0][1])
                pt2 = (lane_info[line_key][1][0], roi_top + lane_info[line_key][1][1])
                cv2.line(frame, pt1, pt2, lane_color, 3)
                cv2.line(frame, pt1, pt2, (0, 100, 0), 1)
                cv2.putText(frame, side, (pt1[0] + (-15 if side == 'L' else 5), pt1[1] + 15),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, lane_color, 1)
        # ROI轮廓
        roi_pts = np.array([[
            (int(w * 0.05), h), (int(w * 0.35), roi_top),
            (int(w * 0.65), roi_top), (int(w * 0.95), h)
        ]], dtype=np.int32)
        cv2.polylines(frame, roi_pts, True, (100, 100, 100), 1)

    def get_vehicle_lane(self, cx, cy, lane_info, frame_w):
        """判断车辆所在车道 1=左侧 2=中间 3=右侧 0=无法判断"""
        left_line = lane_info.get('left_line')
        right_line = lane_info.get('right_line')
        if left_line and right_line:
            lx = self._interp_x(left_line, cy)
            rx = self._interp_x(right_line, cy)
            if lx is not None and rx is not None:
                if cx < lx - 30: return 1
                elif cx > rx + 30: return 3
                else: return 2
        elif left_line:
            lx = self._interp_x(left_line, cy)
            if lx is not None:
                return 1 if cx < lx else 2
        elif right_line:
            rx = self._interp_x(right_line, cy)
            if rx is not None:
                return 2 if cx < rx else 3
        return 0

    def _interp_x(self, line, target_y):
        """插值计算 target_y 处的 x 坐标"""
        x1, y1 = line[0]
        x2, y2 = line[1]
        if abs(y2 - y1) < 1:
            return x1
        t = (target_y - y1) / float(y2 - y1)
        return int(x1 + t * (x2 - x1))

    def stop(self):
        """停止检测"""
        self.is_running = False


class VehicleDetectionSystem(QMainWindow):
    """智能车辆识别系统主窗口"""

    def __init__(self):
        super().__init__()
        self.video_path = None
        self.vehicle_model = None
        self.face_model = None
        self.detection_thread = None
        
        self.init_ui()
        self.load_models()

    def init_ui(self):
        """初始化用户界面"""
        self.setWindowTitle('🚗 智能交通监控系统 v2.0')
        self.setGeometry(100, 100, 1400, 900)
        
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
            QTextEdit {
                border: 1px solid #d9d9d9;
                border-radius: 4px;
                background-color: #fafafa;
                font-family: Consolas, Microsoft YaHei;
            }
            QCheckBox {
                spacing: 8px;
            }
            QCheckBox::indicator {
                width: 18px;
                height: 18px;
            }
        """)
        
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QVBoxLayout(central_widget)
        main_layout.setSpacing(12)
        main_layout.setContentsMargins(15, 15, 15, 15)
        
        # 标题
        title_label = QLabel('🚗 智能交通监控系统 v2.0')
        title_label.setFont(QFont('Microsoft YaHei', 26, QFont.Bold))
        title_label.setStyleSheet('color: #1890ff; padding: 8px;')
        title_label.setAlignment(Qt.AlignCenter)
        main_layout.addWidget(title_label)
        
        subtitle = QLabel('支持：车牌识别 | 人脸检测 | 目标追踪 | 违规行为检测')
        subtitle.setFont(QFont('Microsoft YaHei', 11))
        subtitle.setStyleSheet('color: #666; padding-bottom: 5px;')
        subtitle.setAlignment(Qt.AlignCenter)
        main_layout.addWidget(subtitle)
        
        # 控制面板
        control_group = QGroupBox('⚙️ 控制面板')
        control_layout = QHBoxLayout(control_group)
        
        self.browse_button = QPushButton('📁 浏览视频')
        self.browse_button.clicked.connect(self.browse_video)
        control_layout.addWidget(self.browse_button)
        
        self.path_label = QLabel('未选择视频文件')
        self.path_label.setStyleSheet('padding: 5px 15px; color: #666;')
        self.path_label.setMinimumWidth(350)
        control_layout.addWidget(self.path_label)
        
        conf_layout = QHBoxLayout()
        conf_label = QLabel('置信度:')
        conf_layout.addWidget(conf_label)
        self.conf_spinbox = QSpinBox()
        self.conf_spinbox.setRange(10, 99)
        self.conf_spinbox.setValue(45)
        self.conf_spinbox.setSuffix('%')
        self.conf_spinbox.setMaximumWidth(80)
        conf_layout.addWidget(self.conf_spinbox)
        control_layout.addLayout(conf_layout)
        
        self.start_button = QPushButton('▶ 开始监控')
        self.start_button.clicked.connect(self.start_detection)
        self.start_button.setEnabled(False)
        control_layout.addWidget(self.start_button)
        
        self.stop_button = QPushButton('⏹ 停止监控')
        self.stopButton = self.stop_button
        self.stop_button.setObjectName('stopButton')
        self.stop_button.clicked.connect(self.stop_detection)
        self.stop_button.setEnabled(False)
        control_layout.addWidget(self.stop_button)
        
        main_layout.addWidget(control_group)
        
        # 功能选项
        feature_group = QGroupBox('🔍 检测功能')
        feature_layout = QHBoxLayout(feature_group)
        
        self.chk_vehicle = QCheckBox('🚗 车辆识别+追踪')
        self.chk_vehicle.setChecked(True)
        feature_layout.addWidget(self.chk_vehicle)
        
        self.chk_plate = QCheckBox('🎫 车牌识别')
        self.chk_plate.setChecked(True)
        feature_layout.addWidget(self.chk_plate)
        
        self.chk_face = QCheckBox('👤 人脸检测')
        self.chk_face.setChecked(True)
        feature_layout.addWidget(self.chk_face)
        
        self.chk_seatbelt = QCheckBox('⚠️ 安全带检测')
        self.chk_seatbelt.setChecked(True)
        feature_layout.addWidget(self.chk_seatbelt)
        
        self.chk_phone = QCheckBox('📱 电话检测')
        self.chk_phone.setChecked(True)
        feature_layout.addWidget(self.chk_phone)
        
        self.chk_litter = QCheckBox('🗑 抛物检测')
        self.chk_litter.setChecked(True)
        feature_layout.addWidget(self.chk_litter)
        
        main_layout.addWidget(feature_group)
        
        # -------------------- 测速与车道选项 --------------------
        adv_group = QGroupBox('🆕 高级功能')
        adv_layout = QHBoxLayout(adv_group)
        
        self.chk_speed = QCheckBox('⚡ 车辆测速')
        self.chk_speed.setChecked(False)
        self.chk_speed.setStyleSheet('color: #ff4d4f; font-weight: bold;')
        adv_layout.addWidget(self.chk_speed)
        
        adv_layout.addWidget(QLabel('限速(km/h):'))
        self.speed_limit_spinbox = QSpinBox()
        self.speed_limit_spinbox.setRange(10, 200)
        self.speed_limit_spinbox.setValue(60)
        self.speed_limit_spinbox.setSuffix('km/h')
        self.speed_limit_spinbox.setMaximumWidth(80)
        adv_layout.addWidget(self.speed_limit_spinbox)
        
        self.chk_lane = QCheckBox('🛣 车道识别')
        self.chk_lane.setChecked(False)
        self.chk_lane.setStyleSheet('color: #52c41a; font-weight: bold;')
        adv_layout.addWidget(self.chk_lane)
        
        adv_layout.addStretch()
        main_layout.addWidget(adv_group)
        
        # 主显示区域（分割布局）
        display_splitter = QSplitter(Qt.Horizontal)
        
        # 视频显示区
        video_group = QGroupBox('📹 实时监控画面')
        video_layout = QVBoxLayout(video_group)
        
        self.video_label = QLabel()
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setMinimumSize(900, 550)
        self.video_label.setStyleSheet("""
            background-color: #1a1a2e;
            border-radius: 8px;
            color: #ffffff;
            font-size: 18px;
        """)
        self.video_label.setText('请选择视频并点击"开始监控"')
        video_layout.addWidget(self.video_label)
        
        display_splitter.addWidget(video_group)
        
        # 信息显示区
        info_group = QGroupBox('📊 检测结果')
        info_layout = QVBoxLayout(info_group)
        
        self.info_text = QTextEdit()
        self.info_text.setReadOnly(True)
        self.info_text.setMaximumWidth(380)
        self.info_text.setFont(QFont('Consolas', 11))
        self.info_text.setStyleSheet('background-color: #fafafa;')
        info_layout.addWidget(self.info_text)
        
        # 统计信息
        stats_layout = QHBoxLayout()
        
        self.lbl_vehicle_count = QLabel('🚗 车辆: 0')
        self.lbl_vehicle_count.setStyleSheet('font-size: 13px; color: #1890ff; font-weight: bold;')
        stats_layout.addWidget(self.lbl_vehicle_count)
        
        self.lbl_plate_count = QLabel('🎫 车牌: 0')
        self.lbl_plate_count.setStyleSheet('font-size: 13px; color: #52c41a; font-weight: bold;')
        stats_layout.addWidget(self.lbl_plate_count)
        
        self.lbl_face_count = QLabel('👤 人脸: 0')
        self.lbl_face_count.setStyleSheet('font-size: 13px; color: #faad14; font-weight: bold;')
        stats_layout.addWidget(self.lbl_face_count)
        
        self.lbl_violation_count = QLabel('⚠️ 违规: 0')
        self.lbl_violation_count.setStyleSheet('font-size: 13px; color: #ff4d4f; font-weight: bold;')
        stats_layout.addWidget(self.lbl_violation_count)
        
        info_layout.addLayout(stats_layout)
        
        # 第二行统计
        stats_layout2 = QHBoxLayout()
        self.lbl_speed_count = QLabel('⚡ 超速: 0')
        self.lbl_speed_count.setStyleSheet('font-size: 13px; color: #f5222d; font-weight: bold;')
        stats_layout2.addWidget(self.lbl_speed_count)
        self.lbl_lane_count = QLabel('🛣 车道车辆: 0')
        self.lbl_lane_count.setStyleSheet('font-size: 13px; color: #52c41a; font-weight: bold;')
        stats_layout2.addWidget(self.lbl_lane_count)
        info_layout.addLayout(stats_layout2)
        display_splitter.addWidget(info_group)
        display_splitter.setSizes([950, 400])
        
        main_layout.addWidget(display_splitter, stretch=1)
        
        # 状态栏
        self.statusBar().showMessage('就绪 - 正在加载模型...')
        self.statusBar().setStyleSheet('font-size: 13px;')

    def load_models(self):
        """加载所有AI模型"""
        try:
            self.statusBar().showMessage('正在加载车辆检测模型 (YOLOv8n)...')
            QApplication.processEvents()
            self.vehicle_model = YOLO('yolov8n.pt')
            
            self.statusBar().showMessage('正在加载人脸检测模型...')
            QApplication.processEvents()
            # 使用预训练的人脸检测模型（如果有的话），否则使用同一模型
            self.face_model = YOLO('yolov8n.pt')
            
            self.statusBar().showMessage('✅ 所有模型加载完成 - 就绪')
        except Exception as e:
            QMessageBox.critical(self, '错误', f'模型加载失败:\n{str(e)}')
            self.statusBar().showMessage('❌ 模型加载失败')

    def browse_video(self):
        """浏览选择视频"""
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            '选择监控视频',
            '',
            '视频文件 (*.mp4 *.avi *.mov *.mkv *.wmv);;所有文件 (*)'
        )
        
        if file_path:
            self.video_path = file_path
            file_name = file_path.split('\\')[-1]
            self.path_label.setText(f'✅ {file_name}')
            self.path_label.setToolTip(file_path)
            self.start_button.setEnabled(True)
            self.statusBar().showMessage(f'已选择: {file_name}')

    def start_detection(self):
        """开始检测"""
        if not self.video_path or not self.vehicle_model:
            return
        
        self.start_button.setEnabled(False)
        self.stop_button.setEnabled(True)
        self.browse_button.setEnabled(False)
        self.info_text.clear()
        
        conf = self.conf_spinbox.value() / 100.0
        enable_speed = self.chk_speed.isChecked()
        enable_lane = self.chk_lane.isChecked()
        speed_limit = self.speed_limit_spinbox.value()
        
        self.detection_thread = VideoDetectionThread(
            self.video_path, 
            self.vehicle_model, 
            self.face_model, 
            conf,
            enable_speed=enable_speed,
            enable_lane=enable_lane
        )
        self.detection_thread.speed_limit = speed_limit
        self.detection_thread.frame_signal.connect(self.update_frame)
        self.detection_thread.info_signal.connect(self.update_info)
        self.detection_thread.stats_signal.connect(self.update_stats)
        self.detection_thread.finished_signal.connect(self.detection_finished)
        self.detection_thread.start()
        
        self.statusBar().showMessage('▶ 监控进行中...')

    def stop_detection(self):
        """停止检测"""
        if self.detection_thread and self.detection_thread.isRunning():
            self.detection_thread.stop()
            self.detection_thread.wait()

    def update_frame(self, frame):
        """更新视频帧"""
        h, w, ch = frame.shape
        bytes_per_line = 3 * w
        q_img = QImage(frame.data, w, h, bytes_per_line, QImage.Format_RGB888)
        
        pixmap = QPixmap.fromImage(q_img).scaled(
            self.video_label.size(),
            Qt.KeepAspectRatio,
            Qt.SmoothTransformation
        )
        
        self.video_label.setPixmap(pixmap)

    def update_info(self, info_text):
        """更新检测信息"""
        current = self.info_text.toPlainText()
        if current:
            lines = current.split('\n')
            # 保持最近50条记录
            if len(lines) > 50:
                current = '\n'.join(lines[-48:])
            self.info_text.setText(current + '\n' + info_text + '\n' + '='*40)
        else:
            self.info_text.setText(info_text + '\n' + '='*40)
        
        # 自动滚动到底部
        scrollbar = self.info_text.verticalScrollBar()
        scrollbar.setValue(scrollbar.maximum())
        
        # 更新统计（简化版）
        vehicles = info_text.count('🚗')
        plates = info_text.count('🎫')
        faces = info_text.count('Face') + info_text.count('👤')
        violations = info_text.count('⚠') + info_text.count('📱') + info_text.count('🗑')
        
        self.lbl_vehicle_count.setText(f'🚗 车辆: {vehicles}')
        self.lbl_plate_count.setText(f'🎫 车牌: {plates}')
        self.lbl_face_count.setText(f'👤 人脸: {faces}')
        self.lbl_violation_count.setText(f'⚠️ 违规: {violations}')
    
    def update_stats(self, stats_data):
        """更新实时统计数据"""
        self.lbl_speed_count.setText(f'⚡ 超速: {stats_data.get("speeding", 0)}')
        self.lbl_lane_count.setText(f'🛣 车道车辆: {stats_data.get("lanes", 0)}')
    
    def update_stats(self, stats_data):
        """更新实时统计数据（来自测速和车道检测）"""
        speeding = stats_data.get('speeding', 0)
        lanes = stats_data.get('lanes', 0)
        self.lbl_speed_count.setText(f'⚡ 超速: {speeding}')
        self.lbl_lane_count.setText(f'🛣 车道车辆: {lanes}')

    def detection_finished(self):
        """检测完成"""
        self.start_button.setEnabled(True)
        self.stop_button.setEnabled(False)
        self.browse_button.setEnabled(True)
        self.statusBar().showMessage('✓ 监控完成')

    def closeEvent(self, event):
        """关闭时清理资源"""
        if self.detection_thread and self.detection_thread.isRunning():
            self.detection_thread.stop()
            self.detection_thread.wait()
        event.accept()


def main():
    app = QApplication(sys.argv)
    app.setStyle('Fusion')
    
    window = VehicleDetectionSystem()
    window.show()
    
    sys.exit(app.exec_())


if __name__ == '__main__':
    main()
