import requests
import threading
import time
import queue
import cv2
import numpy as np
from collections import deque
import struct
import win32file
import pywintypes
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort
import dearpygui.dearpygui as dpg
import torch  # 用于CUDA设备检测
import logging  # 新增：日志模块
from functools import wraps  # 新增：用于装饰器

# ==================== Global Config ====================
PIPE_NAME = r'\\.\pipe\EB3F2E4B_52E2_40F9_A17D_B4A2588F23AB'
MODEL_PATH = 'yolo11s-0620-800size.onnx'  # ONNX模型路径
MAIN_TARGET_CLASS = "LightSpot"       # 主检测目标
ROI_TARGET_CLASS = "TargetBead"      # ROI分析目标
MODEL_INPUT_SIZE = 800
DISPLAY_SIZE = 800
THREAD_COUNT = 1  
DEEP_SORT_MAX_AGE = 10  # DeepSort跟踪器最大跟踪年龄

SIGNAL_GENERATOR_HOST = "http://localhost:11688"  
SIGNAL_GENERATOR_INFO_URL = f"{SIGNAL_GENERATOR_HOST}/Device/SignalGenerator/Info"
SPOT_API_URL = "/ShapeControl/ShapeInfo"  
SPOT_RADIUS_API = "/ShapeControl/SpotRadius/Alter"  
SPOT_VELOCITY_API = "/ShapeControl/SpotVelocity/Alter"  
SIGNAL_GENERATOR_SET_API = "/Device/SignalGenerator/Set"  

RADIUS_STEP = 60     
RADIUS_MAX = 100          
VOLTAGE_STEP = 1         
VOLTAGE_MAX = 20         
ESCAPE_INTERVAL = 0.1      
ESCAPE_PROB_THRESHOLD = 0.6  
DISTANCE_THRESHOLD_RATIO = 0.3  
VELOCITY_SCALE = 0.5     
MIN_VELOCITY = 20       # 最小速度阈值

# ==================== 新增：日志配置 ====================
def setup_logging():
    """配置日志，同时输出到文件和控制台，分离系统日志和API日志"""
    # 主系统日志配置
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s.%(msecs)03d - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S',
        handlers=[
            logging.FileHandler("system_logs.log", encoding='utf-8'),  # 系统日志文件
            logging.StreamHandler()  # 同时输出到控制台
        ]
    )
    
    # 新增：API请求专用日志器
    api_logger = logging.getLogger("api_requests")
    api_logger.setLevel(logging.INFO)
    api_logger.propagate = False  # 不传播到主日志
    api_handler = logging.FileHandler("api_requests.log", encoding='utf-8')
    api_formatter = logging.Formatter(
        '%(asctime)s.%(msecs)03d - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    api_handler.setFormatter(api_formatter)
    api_logger.addHandler(api_handler)
    return api_logger

# 初始化API日志器
api_logger = setup_logging()

# ==================== 新增：API请求日志装饰器 ====================
def log_api_request(func):
    """装饰器：记录所有API请求的详细信息"""
    @wraps(func)
    def wrapper(*args, **kwargs):
        start_time = time.time()
        request_id = f"req_{int(start_time * 1000)}"  # 生成唯一请求ID
        
        # 提取请求基本信息
        url = args[0] if args else "unknown"
        method = "POST" if func.__name__ == "logged_post" else "GET"
        # 提取参数（GET取params，POST取json）
        params = kwargs.get("params", {}) if method == "GET" else kwargs.get("json", {})
        
        # 记录请求信息
        api_logger.info(
            f"REQUEST [{request_id}] - {method} {url} | "
            f"Params: {params}"
        )
        
        try:
            # 执行请求
            response = func(*args, **kwargs)
            response_time = (time.time() - start_time) * 1000  # 毫秒
            
            # 记录响应信息（限制内容长度，避免日志过大）
            content = response.text[:500] + ('...' if len(response.text) > 500 else '')
            api_logger.info(
                f"RESPONSE [{request_id}] - {response.status_code} | "
                f"Time: {response_time:.2f}ms | "
                f"Content: {content}"
            )
            return response
            
        except Exception as e:
            # 记录异常信息
            error_time = (time.time() - start_time) * 1000
            api_logger.error(
                f"ERROR [{request_id}] - {type(e).__name__} | "
                f"Time: {error_time:.2f}ms | "
                f"Message: {str(e)}"
            )
            raise  # 继续抛出异常供业务逻辑处理
        
    return wrapper

# ==================== 新增：带日志的HTTP请求函数 ====================
@log_api_request
def logged_get(*args, **kwargs):
    return requests.get(*args, **kwargs)

@log_api_request
def logged_post(*args, **kwargs):
    return requests.post(*args, **kwargs)



# ==================== Latest Frame Buffer ====================
class LatestFrameBuffer:
    def __init__(self):
        self._lock = threading.Lock()
        self._frame = None
        self._updated = False  

    def put(self, frame):
        with self._lock:
            self._frame = frame
            self._updated = True

    def get(self):
        with self._lock:
            if self._updated:
                self._updated = False
                return self._frame
            return None


# ==================== Spot Analyzer Thread ====================
class SpotAnalyzer(threading.Thread):
    def __init__(self, track_id, roi_image, result_queue, yolo_model, device, spot_manager, processor):
        super().__init__(daemon=True)
        self._roi_lock = threading.Lock()
        self.track_id = track_id
        self.result_queue = result_queue
        self._stop_event = threading.Event()
        self.yolo_model = yolo_model
        self.device = device
        self.roi_code = track_id  # 与track_id一致，用于标识目标
        self.prev_laplacians = None
        self.prev_position = None
        self.spot_manager = spot_manager
        self.processor = processor
        self.update_roi(roi_image)

        self._state_lock = threading.Lock()

        # 初始化逃逸状态
        self.escape_state = {
            "is_escaping": False,
            "adjustment_phase": 0,
            "last_escape_time": 0,
            "disabled_params": set()
        }
        # 新增：记录当前轮次的检测耗时（仅用于逃逸轮次）
        self.current_detection_time = 0.0  
        print(f"[AnalyzerThread] Created thread {self.roi_code}")

    def update_roi(self, new_roi):
        with self._roi_lock:
            if new_roi is not None and new_roi.size > 0:
                self._current_roi = new_roi.copy()
                self.roi_size = new_roi.shape[:2]
            else:
                print(f"[Warning] {self.roi_code} Tried to update with empty ROI, ignored")

    def run(self):
        print(f"[AnalyzerThread] {self.roi_code} started")
        try:
            while not self.stopped():
                with self._roi_lock:
                    if self._current_roi is None or self._current_roi.size == 0:
                        time.sleep(0.05)
                        continue

                with self._roi_lock:
                    current_roi = self._current_roi.copy()

                distance, speed, escape_prob = self._process_roi(current_roi)

                if self.result_queue.qsize() < 10:
                    self.result_queue.put({
                        'roi_code': self.roi_code,
                        'distance': float(distance),
                        'speed': float(speed),
                        'escape_prob': float(escape_prob),
                        'timestamp': time.time()
                    })
                self.handle_escape(escape_prob, distance, speed, current_roi)
                time.sleep(0.1)
        except Exception as e:
            print(f"[AnalyzerThreadError] {self.roi_code} Exception: {str(e)}")
            time.sleep(0.1)
        finally:
            print(f"[AnalyzerThread] {self.roi_code} exited")

    def _process_roi(self, roi):
        # 新增：记录检测开始时间
        start_time = time.time()  
        if roi is None or roi.size == 0:
            print(f"[Warning] {self.roi_code} Processing empty ROI, returning defaults")
            self.current_detection_time = 0.0  # 重置
            return 0, 0, 0

        try:
            # 保存原始ROI和锐化图像（原有逻辑）
            import os
            save_root = "focus_debug_images"
            roi_dir = os.path.join(save_root, f"roi_{self.roi_code}")
            os.makedirs(roi_dir, exist_ok=True)
            
            orig_path = os.path.join(roi_dir, "roi_origin.png")
            cv2.imwrite(orig_path, roi)

            # 锐化处理
            kernels = [
                np.array([[-1, -1, -1], [-1, 15, -1], [-1, -1, -1]]),
                np.array([[-1, -1, -1], [-1, 16, -1], [-1, -1, -1]]),
                np.array([[-1, -1, -1], [-1, 17, -1], [-1, -1, -1]])
            ]
            kernel_names = ["15", "16", "17"]
            sharpened_rois = []
            for kernel, name in zip(kernels, kernel_names):
                try:
                    sharpened = cv2.filter2D(roi, -1, kernel)
                    sharpened_rois.append(sharpened)
                    sharp_path = os.path.join(roi_dir, f"roi_{name}.png")
                    cv2.imwrite(sharp_path, sharpened)
                except Exception as e:
                    print(f"[Warning] {self.roi_code} Sharpening failed: {str(e)}")
                    sharpened_rois.append(roi)

            # 计算失焦概率
            laplacian_energies = []
            for roi_img in sharpened_rois:
                try:
                    gray = cv2.cvtColor(roi_img, cv2.COLOR_BGR2GRAY)
                    laplacian = cv2.Laplacian(gray, cv2.CV_64F).var()
                    laplacian_energies.append(laplacian)
                except Exception as e:
                    print(f"[Warning] {self.roi_code} Laplacian failed: {str(e)}")
                    laplacian_energies.append(0)

            # 计算逃逸概率
            if self.prev_laplacians is not None:
                ratios = [
                    max(0, (prev - curr) / prev) if prev > 0 else 0
                    for prev, curr in zip(self.prev_laplacians, laplacian_energies)
                ]
                escape_prob = 0.6 * ratios[2] + 0.35 * ratios[1] + 0.05 * ratios[0]
            else:
                escape_prob = 0
            self.prev_laplacians = laplacian_energies.copy()

            # 计算距离和速度
            zoom_ratio = 1.5
            h, w = roi.shape[:2]
            zoomed_roi = cv2.resize(roi, (int(w * zoom_ratio), int(h * zoom_ratio)), interpolation=cv2.INTER_LINEAR)
            canvas = np.zeros((800, 800, 3), dtype=np.uint8)
            start_x = (800 - zoomed_roi.shape[1]) // 2
            start_y = (800 - zoomed_roi.shape[0]) // 2
            canvas[start_y:start_y+zoomed_roi.shape[0], start_x:start_x+zoomed_roi.shape[1]] = zoomed_roi

            results = self.yolo_model.predict(
                canvas, 
                iou=0.4, 
                imgsz=800, 
                device=self.device,
                verbose=False,
                classes=[self._get_class_id(self.yolo_model, ROI_TARGET_CLASS)],
            )
            distance, speed = 0, 0

            for box in results[0].boxes:
                class_name = self.yolo_model.names[int(box.cls)]
                if class_name == ROI_TARGET_CLASS:
                    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                    orig_x1 = (x1 - start_x) / zoom_ratio
                    orig_y1 = (y1 - start_y) / zoom_ratio
                    orig_x2 = (x2 - start_x) / zoom_ratio
                    orig_y2 = (y2 - start_y) / zoom_ratio

                    target_center = ((orig_x1 + orig_x2)/2, (orig_y1 + orig_y2)/2)
                    distance = np.sqrt((target_center[0]-w/2)** 2 + (target_center[1]-h/2)**2)

                    current_time = time.time()
                    if self.prev_position is not None:
                        time_diff = current_time - self.prev_position[0]
                        if time_diff > 0:
                            prev_dist = np.sqrt(
                                (self.prev_position[1][0]-w/2)** 2 +
                                (self.prev_position[1][1]-h/2)**2
                            )
                            speed = (distance - prev_dist) / time_diff
                    self.prev_position = (current_time, target_center)
                    break

            # 新增：计算当前轮次的检测耗时（仅用于逃逸场景）
            self.current_detection_time = time.time() - start_time
            return distance, speed, escape_prob

        except Exception as e:
            print(f"[Error] {self.roi_code} ROI processing failed: {str(e)}")
            self.current_detection_time = 0.0  # 异常时重置
            return 0, 0, 0

    def _get_class_id(self, model, class_name):
        names = model.names
        if isinstance(names, dict):
            for class_id, name in names.items():
                if name == class_name:
                    return class_id
            raise ValueError(f"Class {class_name} not found")
        elif isinstance(names, list):
            return names.index(class_name)
        else:
            raise TypeError(f"Unsupported names type: {type(names)}")

    def handle_escape(self, escape_prob, distance, speed, roi):
        state = self.escape_state
        current_time = time.time()
        roi_width = roi.shape[1]

        # 逃逸条件判断（保持原有判断逻辑）
        escape_condition = (
            (
                (
                    escape_prob > ESCAPE_PROB_THRESHOLD and 
                    (distance > roi_width * DISTANCE_THRESHOLD_RATIO or distance == 0) and  # 移除转换因子
                    speed >= 0 
                )
                or
                (
                    distance > roi_width * 0.35  # 移除转换因子
                )
            )
            and 
            current_time - state["last_escape_time"] > ESCAPE_INTERVAL
        )

        # 状态重置条件：如果当前没有逃逸风险且不在调整阶段，重置所有状态
        if not escape_condition and state["adjustment_phase"] == 0:
            state["is_escaping"] = False
            state["disabled_params"] = set()
            self.current_detection_time = 0.0
            return

        if escape_condition and not state["is_escaping"]:
            # 首次触发逃逸，初始化调整阶段
            state["is_escaping"] = True
            state["last_escape_time"] = current_time
            state["adjustment_phase"] = 1  # 开始第一阶段调整
            # 记录原始参数（用于后续恢复）
            state["original_radius"] = self.spot_manager.get_current_spot_data().get(self.roi_code, {}).get('radius', 0)
            # 新增：记录真实原始速度（逃逸前的速度）
            state["real_original_velocity"] = self.spot_manager.get_current_spot_data().get(self.roi_code, {}).get('velocity', 0)
            # 临时修改的速度（阶段1会修改为1）
            state["original_velocity"] = state["real_original_velocity"]
            state["current_step"] = 0  # 用于缩小光圈的步骤计数
            state["last_radius_adjust_time"] = current_time  # 新增：记录上次调整半径的时间
            state["last_velocity_adjust_time"] = current_time  # 新增：记录上次调整速度的时间
            
            # 保存逃逸瞬间图像
            import os
            save_dir = "escape_snapshots"
            os.makedirs(save_dir, exist_ok=True)
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            roi_filename = f"{save_dir}/escape_roi_{self.roi_code}_{timestamp}.png"
            frame_filename = f"{save_dir}/escape_frame_{self.roi_code}_{timestamp}.png"
            cv2.imwrite(roi_filename, roi)
            if self.processor.original_frame is not None:
                cv2.imwrite(frame_filename, self.processor.original_frame)
            print(f"[Escape Snapshot] 已保存逃逸瞬间图像 - ROI: {roi_filename}")

        # 处理调整阶段
        if state["is_escaping"]:
            # 记录控制阶段开始时间
            control_start = time.time()
            spot_data = self.spot_manager.get_current_spot_data().get(self.roi_code, {})
            current_radius = spot_data.get('radius', 0)
            current_velocity = spot_data.get('velocity', 0)
            current_voltage = self.processor.signal_generator_data.get('amp', 0.0)

            # 阶段1：速度停止为1，扩充光斑半径
            if state["adjustment_phase"] == 1:
                # 速度设为1（仅在当前速度不为1时执行）
                if current_velocity != 1:
                    self.adjust_spot_velocity(1)
                    # 记录修改后的速度作为新的“原始速度”
                    state["original_velocity"] = 1
                    print(f"[Escape] 阶段1: 速度已设置为 1 (原速度: {current_velocity})")
                
                # 扩充半径（+1个step）
                target_radius = state["original_radius"] + RADIUS_STEP
                if current_radius < target_radius:
                    self.adjust_spot_radius(target_radius)
                    print(f"[Escape] 阶段1: 半径已扩充至 {target_radius} (原半径: {state['original_radius']})")
                else:
                    # 用distance判断小球是否在ROI内（distance有效且小于阈值）
                    # 阈值设为ROI宽度的15%（可根据实际场景调整）
                    distance_threshold = roi_width * 0.4
                    if distance > 0 and distance < distance_threshold:
                        state["adjustment_phase"] = 2
                        state["last_radius_adjust_time"] = current_time  # 重置时间记录
                        print(f"[Escape] 阶段1完成: 小球在ROI内 (distance={distance:.2f} < {distance_threshold:.2f})，进入阶段2")
                    else:
                        print(f"[Escape] 阶段1: 等待小球进入ROI... (当前distance={distance:.2f})")

            # 阶段2：电压+1，开始缩小光圈（添加时间间隔和条件判断）
            elif state["adjustment_phase"] == 2:
                # 电压+1（仅执行一次）
                if "voltage_increased" not in state:
                    new_voltage = min(VOLTAGE_MAX, current_voltage + VOLTAGE_STEP)
                    self.adjust_voltage(new_voltage)
                    state["voltage_increased"] = True
                    print(f"[Escape] 阶段2: 电压已增加至 {new_voltage}V (原电压: {current_voltage}V)")
                
                # 计算缩小步距（总步距=RADIUS_STEP，分10步缩小，确保平滑过渡）
                step_count = 10  # 缩小的总步数
                step_size = RADIUS_STEP // step_count
                if step_size == 0:
                    step_size = 1  # 确保步距至少为1
                
                # 计算当前步骤的目标半径
                current_target_radius = state["original_radius"] + RADIUS_STEP - (state["current_step"] + 1) * step_size
                current_target_radius = max(state["original_radius"], current_target_radius)  # 不小于原始半径
                
                # 判断时间间隔是否达到1秒，并且满足条件
                time_since_last_adjust = current_time - state["last_radius_adjust_time"]
                distance_threshold = roi_width * 0.35  # 距离阈值
                
                if time_since_last_adjust >= 1.0 and escape_prob < 0.6 and distance < distance_threshold:
                    if current_radius > current_target_radius:
                        self.adjust_spot_radius(current_target_radius)
                        state["current_step"] += 1
                        state["last_radius_adjust_time"] = current_time  # 更新时间记录
                        print(f"[Escape] 阶段2: 缩小光圈至 {current_target_radius} (步骤 {state['current_step']}/{step_count})")
                    else:
                        print(f"[Escape] 阶段2: 当前半径已小于目标半径，跳过调整")
                elif time_since_last_adjust < 1.0:
                    print(f"[Escape] 阶段2: 等待时间间隔（剩余{1.0 - time_since_last_adjust:.2f}秒）")
                elif escape_prob >= 0.6:
                    print(f"[Escape] 阶段2: 失焦概率({escape_prob:.2f})不满足条件（需<0.6）")
                elif distance >= distance_threshold:
                    print(f"[Escape] 阶段2: 距离({distance:.2f})不满足条件（需<{distance_threshold:.2f}）")
                
                # 检查是否恢复到原始半径
                if current_radius <= state["original_radius"]:
                    state["adjustment_phase"] = 3
                    state["last_velocity_adjust_time"] = current_time  # 重置速度调整时间
                    print(f"[Escape] 阶段2完成: 光圈已恢复或小于原始半径 {state['original_radius']}，进入阶段3")

            # 阶段3：按比例减速，恢复正常运行（修复速度调整逻辑）
            elif state["adjustment_phase"] == 3:
                # 新增：记录上一次的目标速度（用于判断是否需要继续调整）
                if "last_target_velocity" not in state:
                    state["last_target_velocity"] = max(MIN_VELOCITY, int(state["original_velocity"] * 0.5))
                
                # 从当前速度开始按比例减速（每次减少当前速度的50%）
                target_velocity = max(MIN_VELOCITY, int(current_velocity * 0.5))
                
                # 如果目标速度比上次的还小，则使用上次的目标速度（避免速度过低）
                if target_velocity < state["last_target_velocity"]:
                    target_velocity = state["last_target_velocity"]
                
                # 如果目标速度计算后仍小于MIN_VELOCITY，直接用MIN_VELOCITY
                if target_velocity < MIN_VELOCITY:
                    target_velocity = MIN_VELOCITY
                    print(f"[Escape] 阶段3: 目标速度低于最小阈值，强制设为 {MIN_VELOCITY}")
                
                # 新增：添加速度调整的时间间隔（0.5秒）
                time_since_last_velocity_adjust = current_time - state["last_velocity_adjust_time"]
                
                if current_velocity > target_velocity and time_since_last_velocity_adjust >= 0.5:
                    # 逐步减速（每次减5，避免突变）
                    new_velocity = max(target_velocity, current_velocity - 5)
                    self.adjust_spot_velocity(new_velocity)
                    state["last_target_velocity"] = target_velocity  # 更新最后一次目标速度
                    state["last_velocity_adjust_time"] = current_time  # 更新时间记录
                    print(f"[Escape] 阶段3: 按比例减速至 {new_velocity} (当前速度: {current_velocity}, 目标速度: {target_velocity})")
                elif time_since_last_velocity_adjust < 0.5:
                    print(f"[Escape] 阶段3: 等待速度调整时间间隔（剩余{0.5 - time_since_last_velocity_adjust:.2f}秒）")
                else:
                    # 恢复正常运行，使用最后一次计算的目标速度
                    if current_velocity != state["last_target_velocity"]:
                        self.adjust_spot_velocity(state["last_target_velocity"])
                        print(f"[Escape] 阶段3: 恢复至降速后的目标速度: {state['last_target_velocity']}")
                    
                    # 清理临时状态
                    state.pop("last_target_velocity", None)
                    state.pop("last_velocity_adjust_time", None)
                    
                    state["is_escaping"] = False
                    state["adjustment_phase"] = 0
                    state.pop("voltage_increased", None)  # 清除电压增加标记
                    state["current_step"] = 0
                    #print(f"[Escape] 阶段3完成: 恢复正常运行 (最终速度: {state['last_target_velocity']})")

            # 计算控制耗时并记录日志
            control_time = time.time() - control_start
            total_time = self.current_detection_time + control_time
            logging.info(
                f"逃逸轮次 - ID:{self.roi_code} "
                f"阶段:{state['adjustment_phase']} "
                f"检测耗时:{self.current_detection_time:.6f}s "
                f"控制耗时:{control_time:.6f}s "
                f"总耗时:{total_time:.6f}s"
            )
            self.current_detection_time = 0.0

    def adjust_spot_radius(self, radius):
        url = f"{SIGNAL_GENERATOR_HOST}{SPOT_RADIUS_API}"
        data = {"id": self.track_id - 1, "radius": radius}  
        try:
            # 替换：使用带日志的POST请求
            response = logged_post(url, json=data, timeout=0.1)
            response.raise_for_status()
            print(f"[Spot Control] Spot {self.roi_code} Radius adjusted to {radius}")
        except Exception as e:
            print(f"[Spot Control] Spot {self.roi_code} Radius adjustment failed: {str(e)}")

    def adjust_spot_velocity(self, velocity):
        url = f"{SIGNAL_GENERATOR_HOST}{SPOT_VELOCITY_API}"
        data = {"id": self.track_id - 1, "velocity": velocity}  
        try:
            # 替换：使用带日志的POST请求
            response = logged_post(url, json=data, timeout=0.1)
            response.raise_for_status()
            print(f"[Spot Control] Spot {self.roi_code} Velocity adjusted to {velocity}")
        except Exception as e:
            print(f"[Spot Control] Spot {self.roi_code} Velocity adjustment failed: {str(e)}")

    def adjust_voltage(self, voltage):
        current_frequency = self.processor.signal_generator_data.get('frequency', 0)
        current_wave_type = self.processor.signal_generator_data.get('waveType', 0)
        
        url = f"{SIGNAL_GENERATOR_HOST}{SIGNAL_GENERATOR_SET_API}"
        data = {
            "enable": True,
            "waveType": current_wave_type,
            "amp": voltage,
            "frequency": current_frequency,
        }
        
        try:
            # 替换：使用带日志的POST请求
            response = logged_post(url, json=data, timeout=0.1)
            response.raise_for_status()
            print(f"[Voltage Control] Spot {self.roi_code} Voltage adjusted to {voltage}V, Frequency: {current_frequency}Hz")
        except Exception as e:
            print(f"[Voltage Control] Spot {self.roi_code} Voltage adjustment failed: {str(e)}")

    def stopped(self):
        return self._stop_event.is_set()

    def stop(self):
        self._stop_event.set()
        print(f"[AnalyzerThread] {self.roi_code} stop signal sent")


# ==================== Spot Data Manager ====================
class SpotDataManager:
    def __init__(self):
        self.spot_api_url = SPOT_API_URL
        self.spot_data = {}  # 存储光斑位置、半径、速度
        self.running = True
        self.query_thread = threading.Thread(target=self._periodic_query, daemon=True)
        self.query_thread.start()

    def _periodic_query(self):
        while self.running:
            try:
                full_url = f"{SIGNAL_GENERATOR_HOST}{self.spot_api_url}"
                response = logged_get(full_url, timeout=0.2)

                if response.status_code == 200:
                    result = response.json()
                    # 根据接口文档，成功code应为0
                    if result.get("code") == 3001:
                        new_spot_data = {}
                        for spot in result.get("data", []):
                            spot_id = spot.get("id") + 1
                            structure = spot.get("structure")
                            velocity = spot.get("velocity", 0)  # 直接从spot层级获取速度
                            if spot_id and structure:
                                center_pos = structure.get("centerPos")
                                # 半径处理：根据光斑类型，若为圆（type=0），取circleRadius第一个值作为半径
                                radius = 0
                                if spot.get("type") == 0:
                                    circle_radiuses = structure.get("circleRadius", [])
                                    radius = circle_radiuses[0] if circle_radiuses else 0
                                
                                if isinstance(center_pos, list) and len(center_pos) >= 2:
                                    new_spot_data[spot_id] = {
                                        "position": (center_pos[0], center_pos[1]),
                                        "radius": radius,
                                        "velocity": velocity
                                    }
                        self.spot_data = new_spot_data
                        # print(f"[SpotAPI] Successfully updated {len(new_spot_data)} spots")
                    else:
                        error_msg = result.get('message', 'Unknown error')
                        print(f"[SpotAPI] Error - Code: {result.get('code')}, Message: {error_msg}")
                else:
                    print(f"[SpotAPI] Request failed with status: {response.status_code}")

            except requests.RequestException as e:
                print(f"[SpotAPI] Connection error: {str(e)}")
            except Exception as e:
                print(f"[SpotAPI] Data parsing error: {str(e)}")

            time.sleep(0.2)  # 每0.1秒查询一次

    def get_current_spot_data(self):
        """返回包含位置、半径、速度等信息的完整Spot数据"""
        return self.spot_data.copy()

    def stop(self):
        self.running = False
        self.query_thread.join(timeout=2)


# ==================== Video Processor ====================
class VideoProcessor:
    def __init__(self):
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        print(f"[System] Using device: {self.device}")
        self.running = True
        self.tracking_data = {}
        self.class_id = -1
        self.original_frame = None
        self.analysis_threads = {}
        self.analysis_queue = queue.Queue(maxsize=20)
        self.signal_generator_data = {
            'enable': False,
            'waveType': 'None',
            'amp': 0.0,  # 电压
            'frequency': 0.0,  # 频率（默认值设为0）
            'updateTime': None
        }
        self.spot_manager = SpotDataManager()
        self.setup_models()
        print("[VideoProcessor] Initialized")
        
        # 初始化DeepSort跟踪器，根据设备设置GPU选项
        self.tracker = DeepSort(
            max_age=DEEP_SORT_MAX_AGE,
            nms_max_overlap=1.0,
            embedder_gpu=True if self.device == 'cuda' else False,  # 设置是否使用GPU
            embedder="mobilenet",
            half=True  # 启用半精度以优化性能
        )
        # 新增：初始化分析结果字典
        self.analysis_results = {}  # 存储每个ROI的最新分析结果

    def update_signal_generator_data(self, data):
        try:
            inner_data = data.get('data', {})
            self.signal_generator_data = {
                'enable': inner_data.get('enable', False),
                'waveType': inner_data.get('waveType', 'None'),
                'amp': float(inner_data.get('amp', 0.0)),  # 电压
                'frequency': float(inner_data.get('frequency', 0.0)),  # 频率
                'updateTime': time.strftime("%Y-%m-%d %H:%M:%S")
            }
            # print(f"[SignalGenerator] Updated - "
            #       f"Enable: {self.signal_generator_data['enable']}, "
            #       f"Wave: {self.signal_generator_data['waveType']}, "
            #       f"Amp: {self.signal_generator_data['amp']:.2f}, "
            #       f"Freq: {self.signal_generator_data['frequency']:.2f}")
        except Exception as e:
            print(f"[Error] Failed to update signal generator data: {str(e)}")

    def setup_models(self):
        print(f"[System] Loading model: {MODEL_PATH}")
        try:
            # 检查CUDA是否可用
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
            print(f"[System] Using device: {self.device}")
            
            # 创建主检测模型 - 用于检测LightSpot
            self.main_model = YOLO(MODEL_PATH)
            
            # 创建ROI分析模型 - 用于检测TargetBead
            self.roi_model = YOLO(MODEL_PATH)

            if not hasattr(self.main_model, 'names') or not hasattr(self.roi_model, 'names'):
                raise RuntimeError("Model has no class definitions")

            # 确保两个模型的类别定义一致
            if self.main_model.names != self.roi_model.names:
                raise RuntimeError("Main model and ROI model class definitions do not match")

            self.class_ids = {}
            required_classes = {
                "main_target": MAIN_TARGET_CLASS,
                "roi_target": ROI_TARGET_CLASS
            }

            for key, name in required_classes.items():
                # 使用辅助方法获取类别ID，兼容names为列表或字典
                self.class_ids[key] = self._get_class_id(self.main_model, name)
                print(f"[Success] Found class '{name}' (ID:{self.class_ids[key]})")

            print("All model classes:", self.main_model.names)

        except Exception as e:
            print(f"[Error] Model initialization failed: {str(e)}")
            raise

    def _get_class_id(self, model, class_name):
        """辅助方法：兼容names为列表或字典的情况获取类别ID"""
        names = model.names
        if isinstance(names, dict):
            # 如果names是字典，遍历查找类别名称对应的ID
            for class_id, name in names.items():
                if name == class_name:
                    return class_id
            raise ValueError(f"Class {class_name} not found")
        elif isinstance(names, list):
            # 如果names是列表，使用index方法
            return names.index(class_name)
        else:
            raise TypeError(f"Unsupported names type: {type(names)}")

    def process_frame(self, frame):
        try:
            self.original_frame = frame.copy()
            h, w = frame.shape[:2]

            self.original_height = h
            self.original_width = w

            scale = min(800 / h, 800 / w)
            processed = cv2.resize(frame, (int(w * scale), int(h * scale)))

            # 使用主模型进行推理，明确检测LightSpot
            results = self.main_model.predict(
                processed,
                imgsz=800,
                verbose=False,
                conf=0.4,
                classes=[self.class_ids["main_target"]],
                device=self.device
            )[0]

            detections = []
            if hasattr(results, 'boxes') and results.boxes is not None:
                for box in results.boxes:
                    x1, y1, x2, y2 = [x / scale for x in box.xyxy[0].tolist()]
                    width = x2 - x1
                    height = y2 - y1
                    detections.append((
                        [x1, y1, width, height],
                        float(box.conf.item()),
                        int(box.cls.item())
                    ))

            # 更新跟踪器，传入检测结果
            tracks = self.tracker.update_tracks(detections, frame=self.original_frame)
            self.update_tracking_data(tracks)

            return self.visualize_results()

        except Exception as e:
            print(f"[ProcessingError] Frame processing failed: {str(e)}")
            error_frame = np.zeros((800, 800, 3), dtype=np.uint8)
            cv2.putText(error_frame, f"Error: {str(e)}", (50, 50),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            return error_frame

    def update_tracking_data(self, tracks):
        valid_spots = self.spot_manager.get_current_spot_data()

        current_ids = set()
        for track in tracks:
            if not track.is_confirmed():
                continue

            original_track_id = str(track.track_id)
            ltrb = track.to_ltrb()
            x1, y1, x2, y2 = map(int, ltrb)

            x1 = max(0, min(x1, self.original_width - 1))
            y1 = max(0, min(y1, self.original_height - 1))
            x2 = max(0, min(x2, self.original_width))
            y2 = max(0, min(y2, self.original_height))

            is_roi_valid = False
            target_spot_id = None
            for spot_id, spot_info in valid_spots.items():  # 获取完整的spot信息
                if x1 < (spot_info["position"][0] * 512 / 1540) < x2 and y1 < (spot_info["position"][1] * 512 / 1540) < y2:
                    is_roi_valid = True
                    target_spot_id = spot_id
                    break

            if not is_roi_valid:
                continue

            track_id = target_spot_id
            current_ids.add(track_id)

            roi = None
            try:
                roi = self.original_frame[y1:y2, x1:x2].copy()
                if roi is None or roi.size == 0:
                    print(f"[Warning] {track_id} ROI is invalid, skipped")
                    continue
            except Exception as e:
                print(f"[Warning] {track_id} ROI cropping failed: {e}, skipped")
                continue

            if track_id in self.analysis_threads:
                thread = self.analysis_threads[track_id]
                if not thread.stopped() and roi is not None:
                    thread.update_roi(roi)
                elif thread.stopped():
                    print(f"[Cleanup] Removing stopped thread {track_id}")
                    del self.analysis_threads[track_id]
            elif roi is not None:
                print(f"[Tracking] Creating analyzer thread for spot {track_id}")
                self.analysis_threads[track_id] = SpotAnalyzer(
                    track_id=track_id,
                    roi_image=roi,
                    result_queue=self.analysis_queue,
                    yolo_model=self.roi_model,  # 使用ROI模型
                    device=self.device,
                    spot_manager=self.spot_manager,  # 传递spot_manager给分析线程
                    processor=self  # 传递processor给分析线程，用于获取电压等数据
                )
                self.analysis_threads[track_id].start()

            if track_id not in self.tracking_data:
                self.tracking_data[track_id] = {
                    "position": ltrb,
                    "stats": {
                        "first_seen": time.time(),
                        "last_detection": time.time()
                    }
                }
            else:
                self.tracking_data[track_id].update({
                    "position": ltrb,
                    "stats.last_detection": time.time()
                })

        # 清理无效线程
        dead_ids = [tid for tid in self.analysis_threads if tid not in current_ids]
        for tid in dead_ids:
            print(f"[Cleanup] Removing invalid thread {tid}")
            self.analysis_threads[tid].stop()
            del self.analysis_threads[tid]

        # 清理超时跟踪目标
        current_time = time.time()
        timeout_ids = [
            tid for tid, data in self.tracking_data.items()
            if tid not in current_ids and
            current_time - data["stats"]["last_detection"] > DEEP_SORT_MAX_AGE
        ]
        for tid in timeout_ids:
            print(f"[Cleanup] Removing timed-out target {tid}")
            del self.tracking_data[tid]

    def visualize_results(self):
        # 处理分析结果队列，更新最新数据
        while not self.analysis_queue.empty():
            try:
                result = self.analysis_queue.get(block=False)
                roi_code = result['roi_code']
                self.analysis_results[roi_code] = result
            except queue.Empty:
                continue
        
        h, w = self.original_frame.shape[:2]
        scale = 800 / max(h, w)
        display_frame = np.zeros((800, 800, 3), dtype=np.uint8)

        resized_h = int(h * scale)
        resized_w = int(w * scale)
        resized_frame = cv2.resize(self.original_frame, (resized_w, resized_h))

        y_offset = (800 - resized_h) // 2
        x_offset = (800 - resized_w) // 2
        display_frame[y_offset:y_offset+resized_h, x_offset:x_offset+resized_w] = resized_frame

        for track_id, data in self.tracking_data.items():
            x1, y1, x2, y2 = map(int, data["position"])
            x1_disp = int(x1 * scale) + x_offset
            y1_disp = int(y1 * scale) + y_offset
            x2_disp = int(x2 * scale) + x_offset
            y2_disp = int(y2 * scale) + y_offset

            # 确定边框颜色
            analyzer = self.analysis_threads.get(track_id)
            is_escaping = analyzer.escape_state["is_escaping"] if analyzer else False
            color = (0, 0, 255) if is_escaping else (0, 255, 0)

            # 绘制检测框
            cv2.rectangle(display_frame, (x1_disp, y1_disp), (x2_disp, y2_disp), color, 2)
            
            # 获取分析结果（与ROI严格对应）
            analysis_result = self.analysis_results.get(track_id, {})
            escape_prob = analysis_result.get('escape_prob', 0.0)
            distance = analysis_result.get('distance', 0.0)  # ROI内部计算的distance
            speed = analysis_result.get('speed', 0.0)        # ROI内部计算的speed
            
            # 获取光斑半径
            spot_info = self.spot_manager.get_current_spot_data().get(track_id, {})
            radius = spot_info.get('radius', 0)

            # 第一行：显示逃逸概率
            prob_text = f"Escape Prob: {escape_prob:.2f}"
            cv2.putText(
                display_frame,
                prob_text,
                (x1_disp, y1_disp - 50),  # 位置调整为上方50像素
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                2
            )

            # 第二行：显示distance和speed
            dist_speed_text = f"Distance: {distance:.1f} | Speed: {speed:.1f}"
            cv2.putText(
                display_frame,
                dist_speed_text,
                (x1_disp, y1_disp - 30),  # 位置调整为上方30像素
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                2
            )

            # 第三行：显示半径
            radius_text = f"Radius: {radius:.1f}"
            cv2.putText(
                display_frame,
                radius_text,
                (x1_disp, y1_disp - 10),  # 位置调整为上方10像素
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                2
            )

        return display_frame

    def stop(self):
        print("[VideoProcessor] Stopping all analysis threads")
        for tid, thread in self.analysis_threads.items():
            thread.stop()
            try:
                thread.join(timeout=1.0)
            except Exception as e:
                print(f"[Warning] Thread {tid} join exception: {e}")
        self.analysis_threads.clear()
        self.spot_manager.stop()
        print("[VideoProcessor] All resources cleaned up")


# ==================== Pipe Reader ====================
def pipe_reader(processor, input_buffer):
    print("[PipeReader] Thread started")
    IMAGE_SIZE = 512 * 512
    BUFFER_SIZE = IMAGE_SIZE + 4

    while processor.running:
        try:
            pipe = win32file.CreateFile(
                PIPE_NAME,
                win32file.GENERIC_READ,
                0, None,
                win32file.OPEN_EXISTING,
                0, None
            )
            print("[VideoStream] Pipe connected successfully")

            while processor.running:
                try:
                    hr, data = win32file.ReadFile(pipe, BUFFER_SIZE, None)

                    if len(data) == BUFFER_SIZE:
                        frame_num = struct.unpack('<I', data[:4])[0]
                        img_data = np.frombuffer(data[4:], dtype=np.uint8)
                        frame = img_data.reshape((512, 512))
                        frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
                        input_buffer.put(frame)

                except pywintypes.error as e:
                    if e.winerror == 232:
                        print("[VideoStream] Client disconnected")
                        break
                    print(f"[PipeError] Read failed: {e}")
                    break
                except Exception as e:
                    print(f"[Error] Data processing exception: {e}")
                    break

        except pywintypes.error as e:
            if e.winerror == 2:
                print("[VideoStream] Waiting for pipe creation...")
                time.sleep(1)
            else:
                print(f"[PipeError] Connection failed: {e}")
                time.sleep(1)
        except Exception as e:
            print(f"[Error] Unknown exception: {e}")
            time.sleep(1)
        finally:
            if 'pipe' in locals():
                try:
                    win32file.CloseHandle(pipe)
                    print("[VideoStream] Pipe closed")
                except:
                    pass
    print("[PipeReader] Thread exited")


# ==================== Signal Generator Poller ====================
def signal_generator_poller(processor):
    print("[SignalGeneratorPoller] Thread started")

    while processor.running:
        try:
            response = logged_get(SIGNAL_GENERATOR_INFO_URL, timeout=0.5)

            if response.status_code == 200:
                try:
                    data = response.json()
                    processor.update_signal_generator_data(data)
                except ValueError:
                    print("[SignalGenerator] Invalid JSON response")
            else:
                print(f"[SignalGenerator] Request failed, status code: {response.status_code}")

        except requests.exceptions.RequestException as e:
            print(f"[SignalGenerator] Connection error: {str(e)}")

        time.sleep(1.0)

    print("[SignalGeneratorPoller] Thread exited")


# ==================== GUI Interface ====================
class AppInterface:
    def __init__(self, processor, result_buffer):
        self.processor = processor
        self.result_buffer = result_buffer
        self._latest_results = {}
        self.frame_count = 0
        self.last_time = time.time()
        self.setup_gui()
        print("[GUI] Initialized")

    def setup_gui(self):
        dpg.create_context()

        main_window_width = 1400
        main_window_height = 900

        dpg.create_viewport(
            title="LightSpot Tracker",
            width=main_window_width,
            height=main_window_height,
            resizable=False
        )

        with dpg.texture_registry():
            dpg.add_raw_texture(
                width=800, height=800,
                default_value=np.zeros((800, 800, 3), dtype=np.float32),
                tag="video_texture",
                format=dpg.mvFormat_Float_rgb
            )

        with dpg.window(label="Main Window", width=main_window_width, height=main_window_height):
            with dpg.group(horizontal=True):
                # 左侧视频区域
                with dpg.child_window(width=800, height=800):
                    dpg.add_image("video_texture", width=790, height=790, tag="main_video")
                    dpg.add_text("Main Video")  # 移除 pos，使用默认位置

                # 右侧信息面板
                with dpg.child_window(width=580, height=800):
                    with dpg.group(horizontal=True):
                        dpg.add_text("System Status")
                        dpg.add_text("FPS: --", tag="fps_text")  # 右侧 FPS 文本，自动右对齐

                    dpg.add_separator()

                    # 信号发生器信息（使用自动布局，不手动设置 pos）
                    with dpg.group(horizontal=True):
                        dpg.add_text("Signal Generator:")
                        dpg.add_text("Status: --", tag="generator_status")  # 自动排列在右侧

                    with dpg.group(horizontal=True):
                        dpg.add_text("Wave Type:")
                        dpg.add_text("--", tag="wave_type")

                    with dpg.group(horizontal=True):
                        dpg.add_text("Voltage:")
                        dpg.add_text("-- V", tag="voltage_text")

                    with dpg.group(horizontal=True):
                        dpg.add_text("Frequency:")
                        dpg.add_text("-- Hz", tag="frequency_text")

                    dpg.add_separator()

                    dpg.add_text("Tracking Information")
                    dpg.add_separator()

                    with dpg.child_window(width=560, height=600):
                        dpg.add_text("No tracking data available", tag="tracking_info_text")

                # 底部按钮区域
                with dpg.group(horizontal=True):
                    dpg.add_button(label="Start", width=100, callback=self.start_processing)
                    dpg.add_button(label="Stop", width=100, callback=self.stop_processing)
                    dpg.add_button(label="Exit", width=100, callback=self.exit_application)
                    dpg.add_text("System: Stopped", tag="system_status")

        dpg.setup_dearpygui()
        dpg.show_viewport()

    def start_processing(self):
        self.processor.running = True
        dpg.set_value("system_status", "System: Running")
        dpg.configure_item("Start", enabled=False)
        dpg.configure_item("Stop", enabled=True)
        print("[GUI] Processing started")

    def stop_processing(self):
        self.processor.running = False
        dpg.set_value("system_status", "System: Stopped")
        dpg.configure_item("Start", enabled=True)
        dpg.configure_item("Stop", enabled=False)
        print("[GUI] Processing stopped")

    def exit_application(self):
        self.processor.running = False
        dpg.stop_dearpygui()
        print("[GUI] Application exited")

    def update_gui(self, frame):
        self.frame_count += 1
        current_time = time.time()
        elapsed_time = current_time - self.last_time
        
        if elapsed_time > 1.0:
            fps = self.frame_count / elapsed_time
            dpg.set_value("fps_text", f"FPS: {fps:.1f}")
            self.frame_count = 0
            self.last_time = current_time

            # 在 AppInterface.update_gui 中修改信号发生器状态更新部分：
            gen_data = self.processor.signal_generator_data
            enable_status = gen_data.get('enable', False)
            wave_type = gen_data.get('waveType', 'None')
            voltage = gen_data.get('amp', 0.0)
            frequency = gen_data.get('frequency', 0.0)

            # 用 configure_item 替代 set_value，强制刷新
            dpg.configure_item("generator_status", default_value=f"Status: {'ON' if enable_status else 'OFF'}")
            dpg.configure_item("wave_type", default_value=f"{wave_type}")
            dpg.configure_item("voltage_text", default_value=f"{voltage:.2f} V")
            dpg.configure_item("frequency_text", default_value=f"{frequency:.2f} Hz")
            
            # 更新跟踪信息
            tracking_info = self.processor.tracking_data
            if tracking_info:
                info_text = ""
                for track_id, data in tracking_info.items():
                    x1, y1, x2, y2 = map(int, data["position"])
                    width = x2 - x1
                    height = y2 - y1
                    
                    # 获取光斑的半径、速度和电压信息
                    spot_info = self.processor.spot_manager.get_current_spot_data().get(track_id, {})
                    radius = spot_info.get('radius', 0)
                    velocity = spot_info.get('velocity', 0)
                    voltage = self.processor.signal_generator_data.get('amp', 0)
                    
                    # 获取逃逸状态
                    analyzer = self.processor.analysis_threads.get(track_id)
                    escape_status = "Escaping" if analyzer and analyzer.escape_state["is_escaping"] else "Normal"
                    
                    # 获取调整阶段信息
                    adjustment_phase = analyzer.escape_state["adjustment_phase"] if analyzer else 0
                    adjustment_info = {
                        0: "Not Adjusted",
                        1: "Speed Adjusted",
                        2: "Voltage Adjusted",
                        3: "Radius Adjusted"
                    }.get(adjustment_phase, "Unknown")
                    
                    info_text += f"ID: {track_id}\n"
                    info_text += f"  Position: ({x1}, {y1}) - ({x2}, {y2})\n"
                    info_text += f"  Size: {width}x{height}\n"
                    info_text += f"  Radius: {radius:.1f}\n"
                    info_text += f"  Velocity: {velocity:.1f}\n"
                    info_text += f"  Status: {escape_status}\n"
                    info_text += f"  adjustment_phase: {adjustment_info}\n\n"
                
                dpg.set_value("tracking_info_text", info_text)
            else:
                dpg.set_value("tracking_info_text", "No tracking data available")

        # 更新视频帧
        if frame is not None:
            frame = cv2.resize(frame, (800, 800))
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame = frame.astype(np.float32) / 255.0
            dpg.set_value("video_texture", frame.flatten())

    def run(self):
        print("[GUI] Started main loop")
        while dpg.is_dearpygui_running():
            frame = self.result_buffer.get()
            self.update_gui(frame)
            dpg.render_dearpygui_frame()
        print("[GUI] Exited main loop")


# ==================== Main Application ====================
def main():
    print("[System] Starting LightSpot Tracker...")
    
    # 新增：初始化日志
    setup_logging()
    
    # 初始化视频处理器
    processor = VideoProcessor()
    
    # 创建输入和输出缓冲区
    input_buffer = LatestFrameBuffer()
    output_buffer = LatestFrameBuffer()
    
    # 启动管道读取线程
    pipe_thread = threading.Thread(target=pipe_reader, args=(processor, input_buffer), daemon=True)
    pipe_thread.start()
    
    # 启动信号发生器轮询线程
    generator_thread = threading.Thread(target=signal_generator_poller, args=(processor,), daemon=True)
    generator_thread.start()
    
    # 启动主处理线程
    processing_thread = threading.Thread(target=processing_loop, args=(processor, input_buffer, output_buffer), daemon=True)
    processing_thread.start()
    
    # 初始化GUI
    app = AppInterface(processor, output_buffer)
    
    # 运行GUI主循环
    app.run()
    
    # 清理资源
    processor.stop()
    print("[System] LightSpot Tracker stopped")


# ==================== Processing Loop ====================
def processing_loop(processor, input_buffer, output_buffer):
    print("[ProcessingLoop] Started")
    while processor.running:
        try:
            frame = input_buffer.get()
            if frame is not None:
                processed_frame = processor.process_frame(frame)
                output_buffer.put(processed_frame)
            else:
                time.sleep(0.01)
        except Exception as e:
            print(f"[ProcessingLoop] Error: {str(e)}")
            time.sleep(0.1)
    print("[ProcessingLoop] Exited")


if __name__ == "__main__":
    main()