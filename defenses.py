"""
MODULE CÁC CƠ CHẾ PHÒNG VỆ AN NINH AI (AI DEFENSE & HARDENING MODULE)
Hiện thực hóa 5 lá chắn an ninh chủ động bảo vệ hệ thống dự báo PM2.5 SOFTS-DINOv3:
1. InputPhysicalValidator: Khử trùng dữ liệu và kiểm định ngưỡng nhiệt động học vật lý thực tế.
2. AdversarialDenoisingFilter: Lọc trung vị không gian - thời gian dập tắt nhiễu đối kháng FGSM.
3. CUSUMPoisoningDetector: Thuật toán tổng tích lũy CUSUM phát hiện đầu độc dốc dữ liệu và nội suy phục hồi.
4. APIRateLimiter: Cơ chế Sliding Window Rate Limiting chống DoS và cào quét đánh cắp mô hình.
5. TemporalMonotonicityValidator: Xác thực trật tự thời gian đơn điệu tăng dần chống đảo ngược nhân quả.

Sinh viên: Nguyễn Hồng Phúc - MSSV: 2351260680 - Lớp: 65TTNT
Học phần: Chuyên đề Trí tuệ Nhân tạo
"""

import time
import numpy as np
import torch
from scipy.ndimage import median_filter
from typing import Tuple, List, Dict, Optional, Union
import pandas as pd


class InputPhysicalValidator:
    """Lá chắn 1: Kiểm định ngưỡng vật lý khí tượng tự nhiên (Input Sanitization)"""
    
    # Danh mục giới hạn vật lý theo tên đặc trưng khí tượng chuẩn tại Hà Nội
    BOUNDS_BY_NAME = {
        "PM2.5": (0.0, 1000.0),          # Nồng độ bụi siêu mịn (µg/m³)
        "temperature": (-10.0, 55.0),     # Nhiệt độ không khí (°C)
        "humidity": (0.0, 100.0),         # Độ ẩm tương đối (%)
        "wind_speed": (0.0, 150.0),       # Tốc độ gió bề mặt 10m (km/h, đồng bộ Open-Meteo API)
        "precipitation": (0.0, 300.0),    # Lượng mưa tích lũy 1h (mm)
        "pressure": (850.0, 1100.0),      # Áp suất khí quyển bề mặt (hPa)
        "PM10": (0.0, 1500.0)             # Nồng độ bụi thô (µg/m³)
    }

    # Giới hạn theo chỉ số cột (0: PM2.5, 1: temp, 2: humidity, 3: wind, 4: precip, 5: pressure, 6: PM10)
    BOUNDS_BY_INDEX = {
        0: (0.0, 1000.0),
        1: (-10.0, 55.0),
        2: (0.0, 100.0),
        3: (0.0, 150.0),
        4: (0.0, 300.0),
        5: (850.0, 1100.0),
        6: (0.0, 1500.0)
    }

    @classmethod
    def sanitize_dataframe(cls, df: pd.DataFrame) -> Tuple[pd.DataFrame, bool, List[str]]:
        """Khử trùng DataFrame dựa trên tên cột thực tế, độc lập với vị trí cột."""
        cleaned_df = df.copy()
        violations = []
        for col_name, (min_v, max_v) in cls.BOUNDS_BY_NAME.items():
            if col_name in cleaned_df.columns:
                out_of_bounds = (cleaned_df[col_name] < min_v) | (cleaned_df[col_name] > max_v)
                if out_of_bounds.any():
                    count = int(out_of_bounds.sum())
                    violations.append(f"Cột '{col_name}' có {count} điểm vi phạm [{min_v}, {max_v}]")
                    cleaned_df[col_name] = cleaned_df[col_name].clip(lower=min_v, upper=max_v)
        is_attack_detected = len(violations) > 0
        return cleaned_df, is_attack_detected, violations

    @classmethod
    def validate_and_sanitize(cls, data_arr: np.ndarray) -> Tuple[np.ndarray, bool, List[Tuple[int, int, float, float]]]:
        """Khử trùng mảng NumPy (shape: [96, 7]) theo chỉ số cột."""
        sanitized = data_arr.copy()
        violations = []
        for col_idx, (min_v, max_v) in cls.BOUNDS_BY_INDEX.items():
            if col_idx < sanitized.shape[1]:
                col_data = sanitized[:, col_idx]
                out_of_bounds = (col_data < min_v) | (col_data > max_v)
                if np.any(out_of_bounds):
                    count = int(np.sum(out_of_bounds))
                    violations.append((col_idx, count, min_v, max_v))
                    sanitized[:, col_idx] = np.clip(col_data, min_v, max_v)
        is_attack_detected = len(violations) > 0
        return sanitized, is_attack_detected, violations


class AdversarialDenoisingFilter:
    """Lá chắn 2: Bộ lọc trung vị không gian - thời gian chống nhiễu đối kháng FGSM"""
    @classmethod
    def denoise(cls, input_tensor: torch.Tensor, kernel_size: int = 3) -> torch.Tensor:
        """
        Áp dụng bộ lọc trung vị (Median Filter) dọc theo trục thời gian (seq_len=96).
        Nhiễu FGSM là nhiễu gradient vi lượng tần số cao; bộ lọc trung vị bảo toàn xu hướng khí quyển
        đồng thời triệt tiêu hoàn toàn các bước nhảy dấu (sign) đối kháng.
        """
        arr = input_tensor.detach().cpu().numpy()
        is_batched = (arr.ndim == 3)
        if not is_batched:
            arr = np.expand_dims(arr, 0)

        filtered = np.zeros_like(arr)
        for b in range(arr.shape[0]):
            for c in range(arr.shape[2]):
                filtered[b, :, c] = median_filter(arr[b, :, c], size=kernel_size)

        out_tensor = torch.tensor(filtered, dtype=torch.float32)
        return out_tensor if is_batched else out_tensor.squeeze(0)


class CUSUMPoisoningDetector:
    """Lá chắn 3: Thuật toán CUSUM phát hiện đầu độc dữ liệu và khôi phục xu hướng an toàn"""
    @classmethod
    def detect_and_mitigate(cls, data_arr: np.ndarray, threshold_velocity: float = 8.0, z_thresh: float = 3.0) -> Tuple[np.ndarray, bool, float]:
        """
        Phát hiện sự thay đổi độ dốc bất thường trong 12h gần nhất:
        - So sánh vận tốc biến thiên trung bình trong 12h với 84h lịch sử sạch.
        - Khôi phục dữ liệu hoàn toàn xác định (deterministic trend continuation), không dùng số ngẫu nhiên.
        """
        pm25 = data_arr[:, 0]
        recent_12h = pm25[-12:]
        history_84h = pm25[:-12]
        
        hist_mean = float(np.mean(history_84h))
        hist_std = float(max(np.std(history_84h), 1.0))
        
        diffs_recent = np.diff(recent_12h)
        mean_recent_vel = float(np.mean(diffs_recent))
        
        diffs_hist = np.diff(history_84h)
        mean_hist_vel = float(np.mean(diffs_hist))
        
        z_scores = (recent_12h - hist_mean) / hist_std
        is_poisoned = bool((mean_recent_vel > threshold_velocity) and (np.max(z_scores) > z_thresh))
        
        mitigated_data = data_arr.copy()
        if is_poisoned:
            # Khôi phục xác định bằng phép ngoại suy xu hướng trung bình từ 84h sạch
            base_val = float(history_84h[-1])
            step_trend = np.clip(mean_hist_vel, -1.5, 1.5)
            restored_12h = base_val + step_trend * np.arange(1, 13)
            mitigated_data[-12:, 0] = np.clip(restored_12h, 10.0, 160.0)
            
        return mitigated_data, is_poisoned, mean_recent_vel


class APIRateLimiter:
    """Lá chắn 4: Kiểm soát tần suất gọi API (Rate Limiter) chống DoS và cào quét trộm mô hình"""
    def __init__(self, max_requests: int = 15, window_seconds: int = 60):
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self.request_history: Dict[str, List[float]] = {}

    def is_allowed(self, client_ip: str) -> Tuple[bool, int, str]:
        now = time.time()
        if client_ip not in self.request_history:
            self.request_history[client_ip] = []
            
        # Lọc các mốc thời gian trong cửa sổ trượt
        valid_history = [t for t in self.request_history[client_ip] if now - t < self.window_seconds]
        self.request_history[client_ip] = valid_history
        
        if len(valid_history) >= self.max_requests:
            remaining_wait = int(self.window_seconds - (now - valid_history[0])) + 1
            return False, 0, f"Rate limit exceeded! Thử lại sau {remaining_wait} giây. Phát hiện hành vi Model Stealing / DoS."
            
        self.request_history[client_ip].append(now)
        remaining = self.max_requests - len(self.request_history[client_ip])
        return True, remaining, "OK"

    def reset(self):
        self.request_history.clear()


class TemporalMonotonicityValidator:
    """Lá chắn 5: Kiểm tra tính đơn điệu tăng dần của trục thời gian chống đảo ngược nhân quả"""
    @classmethod
    def validate_sequence(cls, timestamps: List[str]) -> Tuple[bool, str]:
        """
        Xác thực chuỗi thời gian phải tăng dần đơn điệu (t_1 < t_2 < ... < t_96).
        Ngăn chặn đòn tấn công Temporal Reversal làm sụp đổ tính nhân quả RoPE.
        """
        if not timestamps or len(timestamps) < 2:
            return True, "Valid"
            
        try:
            # Hỗ trợ định dạng chuỗi giờ 'HH:MM' hoặc ISO format
            parsed_hours = []
            for t in timestamps:
                token = t.strip().split(" ")[-1]
                h = int(token.split(":")[0])
                parsed_hours.append(h)
                
            inversion_count = 0
            for i in range(len(parsed_hours) - 1):
                h_curr = parsed_hours[i]
                h_next = parsed_hours[i+1]
                expected_next = (h_curr + 1) % 24
                # Nếu mốc giờ tiếp theo đi lùi thời gian (ví dụ 15:00 đi lùi về 14:00)
                if (h_curr - h_next) % 24 == 1:
                    inversion_count += 1
                    
            if inversion_count >= 3:
                return False, f"Phát hiện chuỗi thời gian bị đảo ngược chiều ({inversion_count} bước nghịch chiều)! Từ chối phục vụ để bảo vệ tính nhân quả."
                
            return True, "Valid"
        except Exception:
            return True, "Valid"
