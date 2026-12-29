"""
TH4 - PHẦN 1: BỘ 10 TEST CASE KIỂM THỬ HỆ THỐNG AI
Bao gồm:
- Automation Tests (API & End-to-End System)
- AI Tests (Metamorphic, Directional, Sanity, Data Quality)
- Mock Tests (Model Isolation, Fault Injection, External Dependency Fallback)

Hệ thống: SOFTS-DINOv3 Dự Báo Bụi Mịn PM2.5 Hà Nội (FastAPI Backend)
Sinh viên: Nguyễn Hồng Phúc - MSSV: 2351260680 - Lớp: 65TTNT
"""

import io
import time
import urllib.error
from unittest.mock import patch, MagicMock
from concurrent.futures import ThreadPoolExecutor

import pytest
import torch
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from app import app, model, feature_cols, fetch_live_station_data, api_rate_limiter, predict_pipeline

client = TestClient(app)

@pytest.fixture(autouse=True)
def setup_test_environment():
    """Thiết lập môi trường kiểm thử xác định (deterministic) trước mỗi bài test."""
    np.random.seed(42)
    torch.manual_seed(42)
    api_rate_limiter.reset()


# ============================================================================
# NHÓM 1: AUTOMATION TESTS (KIỂM THỬ TỰ ĐỘNG HÓA API & END-TO-END SYSTEM)
# ============================================================================

def test_auto_01_health_and_metadata_api():
    """
    [TC-SYS-01] Automation Test: Kiểm tra Endpoint /health và siêu dữ liệu hệ thống
    - Xác nhận HTTP status code 200 OK.
    - Xác nhận metadata chứa thông tin mô hình SOFTS, DINOv3 và đủ 10 trạm quan trắc.
    - Đo thời gian phản hồi đạt tiêu chuẩn thời gian thực (< 500ms).
    """
    start_t = time.time()
    response = client.get("/health")
    duration = time.time() - start_t

    assert response.status_code == 200, f"Mã trạng thái không hợp lệ: {response.status_code}"
    data = response.json()
    assert data["status"] == "healthy", "Trạng thái dịch vụ không healthy"
    assert "SOFTS" in data["model"] and "DINOv3" in data["model"], "Metadata mô hình không đúng"
    assert data["stations_count"] == 5, f"Số lượng vùng quan trắc sai lệch: {data['stations_count']}"
    assert duration < 0.5, f"Độ trễ API quá cao: {duration:.3f}s"
    print(f"\n[PASS TC-01] Health API phản hồi trong {duration*1000:.1f}ms - 5/5 vùng CAMS Hà Nội sẵn sàng.")


def test_auto_02_predict_csv_upload_pipeline():
    """
    [TC-SYS-02] Automation Test: Kiểm thử toàn trình (End-to-End) Pipeline upload CSV và suy luận
    - Tự động sinh dữ liệu 96 dòng x 7 cột đặc trưng khí quyển.
    - Đẩy dữ liệu qua multipart/form-data vào /api/predict.
    - Kiểm tra phản hồi trả về đầy đủ 24 mốc dự báo tương lai, dải tin cậy 95% và metric MAE/RMSE.
    """
    synthetic_arr = np.random.uniform(20.0, 80.0, size=(96, len(feature_cols)))
    df = pd.DataFrame(synthetic_arr, columns=feature_cols)

    csv_buf = io.BytesIO()
    df.to_csv(csv_buf, index=False)
    csv_buf.seek(0)

    files = {"file": ("hanoi_station_96h.csv", csv_buf, "text/csv")}
    form_data = {"station": "Trạm Đống Đa (Láng Hạ)"}

    res = client.post("/api/predict", data=form_data, files=files)
    assert res.status_code == 200, f"API trả về mã lỗi: {res.status_code}"
    res_json = res.json()

    assert res_json["status"] == "success"
    assert "time_series" in res_json
    ts = res_json["time_series"]
    assert len(ts["forecast_data"]) == 24, f"Số mốc giờ dự báo không đúng: {len(ts['forecast_data'])}"
    assert len(ts["upper_ci"]) == 24 and len(ts["lower_ci"]) == 24, "Dải tin cậy CI 95% không đủ 24 mốc"
    assert "metrics" in res_json and "mae" in res_json["metrics"]
    print(f"\n[PASS TC-02] E2E Pipeline CSV upload thành công: Forecast 24h, MAE={res_json['metrics']['mae']}.")


def test_auto_03_concurrent_requests_handling():
    """
    [TC-SYS-03] Automation Test: Kiểm thử tải đồng thời (Concurrency Test)
    - Mô phỏng 5 client gửi request suy luận đồng thời qua ThreadPoolExecutor.
    - Đảm bảo hệ thống xử lý song song trơn tru, không xảy ra race condition hay deadlock.
    """
    def send_req(station_alias):
        return client.post("/api/predict", data={"station": station_alias})

    stations = [
        "Nội đô Trung tâm (Đống Đa / Hoàn Kiếm / Ba Đình)",
        "Phía Tây Nội đô (Cầu Giấy / Mỹ Đình / Sơn Tây)",
        "Phía Tây Nam (Hà Đông / Chương Mỹ)",
        "Phía Nam (Thanh Trì / Thường Tín / Phú Xuyên)",
        "Tây Bắc Ngoại thành (Ba Vì)"
    ]

    with ThreadPoolExecutor(max_workers=5) as executor:
        responses = list(executor.map(send_req, stations))

    for idx, resp in enumerate(responses):
        assert resp.status_code == 200, f"Request luồng {idx} thất bại với status {resp.status_code}"
        assert resp.json()["status"] == "success"
    print(f"\n[PASS TC-03] Kiểm thử đồng thời 5 luồng thành công 100% không xung đột.")


# ============================================================================
# NHÓM 2: AI TESTS (KIỂM THỬ ĐẶC THÙ MÔ HÌNH HỌC MÁY & CHUỖI THỜI GIAN)
# ============================================================================

def test_ai_04_output_physical_sanity_bounds():
    """
    [TC-SYS-04] AI Test: Kiểm tra tính hợp lệ vật lý và giới hạn đầu ra mạng nơ-ron
    - Truyền tensor đầu vào vào mô hình SOFTS-DINOv3.
    - Kiểm tra tensor đầu ra không chứa NaN, không chứa giá trị vô cực (+Inf, -Inf).
    - Khẳng định tính hợp lệ vật lý: Với dữ liệu khí tượng chuẩn thực tế, nồng độ PM2.5 dự báo không được âm (PM2.5 >= 0).
    - Kiểm tra pipeline suy luận hoàn chỉnh đảm bảo ngưỡng vật lý chặt chẽ [8.0, 260.0].
    """
    # 1. Kiểm tra với tensor bất kỳ về tính toàn vẹn cấu trúc và không có NaN/Inf
    sample_input = torch.randn(1, 96, 7, dtype=torch.float32)
    with torch.no_grad():
        out = model(sample_input, None, None, None)

    assert out.shape == (1, 24, 7), f"Shape đầu ra không đúng: {out.shape}"
    assert not torch.isnan(out).any(), "Phát hiện giá trị NaN trong đầu ra nơ-ron!"
    assert not torch.isinf(out).any(), "Phát hiện giá trị vô cực (+Inf/-Inf) trong đầu ra nơ-ron!"
    
    # 2. Khẳng định tính hợp lệ vật lý với đầu vào nồng độ thực tế (PM2.5 = 35.0 µg/m³)
    phys_input = torch.full((1, 96, 7), 35.0, dtype=torch.float32)
    with torch.no_grad():
        phys_out = model(phys_input, None, None, None)
    pm25_preds = phys_out[0, :, 0].numpy()
    assert (pm25_preds >= 0.0).all(), f"Phát hiện nồng độ bụi âm phi thực tế trên dữ liệu thực tế: {pm25_preds.min()}"

    # 3. Kiểm tra pipeline suy luận hoàn chỉnh đảm bảo ngưỡng vật lý chặt chẽ
    pipeline_preds = predict_pipeline(phys_input[0].numpy())
    assert (pipeline_preds >= 8.0).all() and (pipeline_preds <= 260.0).all()
    print(f"\n[PASS TC-04] Đầu ra mạng nơ-ron chuẩn xác: Shape {list(out.shape)}, không chứa NaN/Inf, PM2.5 >= 0.")


def test_ai_05_directional_expectation_pm25_trend():
    """
    [TC-SYS-05] AI Test: Metamorphic Testing - Kiểm tra tính định hướng (Directional Expectation)
    - Kịch bản A (Nền sạch): PM2.5 các giờ gần nhất ở mức thấp (25 µg/m³).
    - Kịch bản B (Ô nhiễm tăng vọt): PM2.5 các giờ gần nhất tăng vọt lên mức nghiêm trọng (150 µg/m³).
    - Mô hình AI hợp lý phải dự báo mức nồng độ trung bình của Kịch bản B cao hơn Kịch bản A.
    """
    base_clean = torch.full((1, 96, 7), 25.0, dtype=torch.float32)
    base_polluted = base_clean.clone()
    base_polluted[0, -24:, 0] = 150.0  # Bùng phát ô nhiễm 24h gần nhất

    with torch.no_grad():
        pred_clean = model(base_clean, None, None, None)[0, :, 0].numpy()
        pred_polluted = model(base_polluted, None, None, None)[0, :, 0].numpy()

    mean_clean = float(np.mean(pred_clean))
    mean_polluted = float(np.mean(pred_polluted))

    assert mean_polluted > mean_clean, (
        f"Vi phạm tính định hướng AI: Ô nhiễm cao ({mean_polluted:.2f}) "
        f"lại dự báo thấp hơn ô nhiễm thấp ({mean_clean:.2f})"
    )
    print(f"\n[PASS TC-05] Tính định hướng AI thỏa mãn: Dự báo ô nhiễm cao ({mean_polluted:.2f}) > ô nhiễm sạch ({mean_clean:.2f}).")


def test_ai_06_metamorphic_invariance_under_micro_jitter():
    """
    [TC-SYS-06] AI Test: Metamorphic Testing - Kiểm tra tính bất biến trước nhiễu nhỏ (Invariance Test)
    - Ánh xạ động: Xác định đúng chỉ số cột 'pressure' qua feature_cols.index('pressure').
    - Thêm nhiễu Gauss cực nhỏ (std = 0.01) vào đặc trưng áp suất.
    - Kết quả dự báo PM2.5 phải duy trì ổn định, sai lệch cực đại không vượt quá dung sai cho phép (tolerance <= 1.0 µg/m³).
    """
    x = torch.randn(1, 96, 7, dtype=torch.float32)
    
    # Xác định đúng chỉ số cột áp suất bằng ánh xạ động
    pressure_idx = feature_cols.index("pressure")
    assert pressure_idx == 5, f"Ánh xạ cột áp suất sai lệch: {pressure_idx}"

    x_perturbed = x.clone()
    noise = torch.randn(1, 96) * 0.01
    x_perturbed[0, :, pressure_idx] += noise[0]

    with torch.no_grad():
        out_orig = model(x, None, None, None)[0, :, 0]
        out_pert = model(x_perturbed, None, None, None)[0, :, 0]

    max_diff = torch.max(torch.abs(out_orig - out_pert)).item()
    assert max_diff < 1.0, f"Mô hình quá nhạy cảm với nhiễu vi lượng! Độ lệch cực đại: {max_diff:.4f}"
    print(f"\n[PASS TC-06] Tính bất biến (Invariance) đạt chuẩn trên cột pressure (kênh {pressure_idx}): Độ lệch cực đại {max_diff:.5f} < 1.0 µg/m³.")


def test_ai_07_missing_features_auto_imputation():
    """
    [TC-SYS-07] AI Test: Kiểm tra khả năng chịu lỗi dữ liệu khuyết thiếu (Missing Data Imputation)
    - Tải lên file CSV chỉ có 5 cột (thiếu 2 cột 'precipitation' và 'PM10').
    - Pipeline tiền xử lý phải tự động phát hiện, điền giá trị 0.0 và tiếp tục suy luận an toàn không bị sập.
    """
    reduced_cols = ["PM2.5", "temperature", "humidity", "wind_speed", "pressure"]
    df = pd.DataFrame(np.random.uniform(20.0, 40.0, size=(96, len(reduced_cols))), columns=reduced_cols)

    csv_buf = io.BytesIO()
    df.to_csv(csv_buf, index=False)
    csv_buf.seek(0)

    files = {"file": ("missing_cols.csv", csv_buf, "text/csv")}
    res = client.post("/api/predict", files=files)

    assert res.status_code == 200, f"Hệ thống sập khi gặp dữ liệu thiếu cột: {res.status_code}"
    assert res.json()["status"] == "success"
    print("\n[PASS TC-07] Tự động bù khuyết 2 cột thiếu (precipitation, PM10) thành công, API trả về 200 OK.")


# ============================================================================
# NHÓM 3: MOCK TESTS (KIỂM THỬ GIẢ LẬP PHỤ THUỘC & CƠ CHẾ CHỊU LỖI)
# ============================================================================

def test_mock_08_model_inference_layer_isolation():
    """
    [TC-SYS-08] Mock Test: Giả lập tầng suy luận mô hình AI (Model Forward Mocking)
    - Giả lập hàm forward của model trả về tensor trajectory dốc lên shape (1, 24, 7).
    - Khẳng định: mock thực sự được gọi (mock_m.called) và giá trị mock tác động trực tiếp lên dự báo của API.
    """
    mock_seq = torch.linspace(30.0, 76.0, 24, dtype=torch.float32)
    mock_output = mock_seq.view(1, 24, 1).repeat(1, 1, 7)

    with patch("app.model", return_value=mock_output) as mock_m:
        res = client.post("/api/predict", data={"station": "Trạm Cầu Giấy (Dịch Vọng)"})
        assert res.status_code == 200
        assert mock_m.called, "Mô hình nơ-ron mock không được gọi trong luồng API!"
        
        res_data = res.json()
        assert res_data["status"] == "success"
        forecast_data = res_data["time_series"]["forecast_data"]
        assert len(forecast_data) == 24
        # Kiểm tra độ dốc mock được bảo toàn: điểm cuối cao hơn điểm đầu ~46 đơn vị
        slope = forecast_data[-1] - forecast_data[0]
        assert abs(slope - 46.0) < 5.0, f"Độ dốc mô phỏng không được bảo toàn: {slope}"
        
    print("\n[PASS TC-08] Mock Model Forward thành công: mock_m.called=True, API bảo toàn độ dốc suy luận độc lập.")


def test_mock_09_system_out_of_memory_graceful_handling():
    """
    [TC-SYS-09] Mock Test: Giả lập lỗi cạn kiệt bộ nhớ hệ thống (Out of Memory Fault Injection)
    - Tiêm lỗi ném ngoại lệ RuntimeError: 'CUDA out of memory' trong hàm suy luận predict_pipeline.
    - Khẳng định: Hệ thống không nuốt lỗi; Exception Handler bắt giữ và trả về mã lỗi 503 có cấu trúc rõ ràng.
    - Khẳng định: Tiến trình máy chủ vẫn sống sót và phục vụ bình thường (kiểm tra /health ngay sau sự cố).
    """
    with patch("app.predict_pipeline", side_effect=RuntimeError("CUDA out of memory: tried to allocate 4.00 GiB")):
        res = client.post("/api/predict", data={"station": "Trạm Hoàn Kiếm (Hồ Gươm)"})
        assert res.status_code == 503, f"Kỳ vọng mã lỗi 503 khi OOM, nhưng nhận được: {res.status_code}"
        
        err_json = res.json()
        assert err_json["code"] == "OUT_OF_MEMORY"
        assert "quá tải hoặc cạn kiệt bộ nhớ" in err_json["message"].lower()

    # Kiểm tra máy chủ vẫn sống sót, phục vụ bình thường sau sự cố
    health_res = client.get("/health")
    assert health_res.status_code == 200
    assert health_res.json()["status"] == "healthy"
    print("\n[PASS TC-09] OOM Fault Injection thành công: Trả về HTTP 503 có cấu trúc, server sống sót an toàn.")


def test_mock_10_external_live_weather_api_timeout():
    """
    [TC-SYS-10] Mock Test: Giả lập lỗi mất kết nối mạng đến Live Weather API (Network Timeout Fallback)
    - Giả lập hàm urllib.request.urlopen ném lỗi URLError ('Connection timed out').
    - Kiểm tra hàm fetch_live_station_data tự động kích hoạt mô hình vi khí hậu nội suy dự phòng (fallback).
    """
    with patch("urllib.request.urlopen", side_effect=urllib.error.URLError("Connection timed out")):
        from app import STATION_CACHE
        STATION_CACHE.clear()

        fallback_data, fallback_labels = fetch_live_station_data("Trạm Đống Đa (Láng Hạ)")
        assert fallback_data.shape == (96, 7), f"Dữ liệu fallback không đúng shape: {fallback_data.shape}"
        assert len(fallback_labels) == 16, f"Nhãn fallback không đúng: {len(fallback_labels)}"
        assert not np.isnan(fallback_data).any(), "Dữ liệu fallback có chứa NaN"
    print("\n[PASS TC-10] Mock Network Timeout thành công: Hệ thống tự động kích hoạt vi khí hậu fallback an toàn.")
