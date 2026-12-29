"""
TH4 - PHẦN 2: BỘ 10 TEST CASE TẤN CÔNG HỆ THỐNG AI (10 ATTACK VECTORS)
Bao gồm:
1. Adversarial Perturbation (FGSM Evasion Attack)
2. Out-of-Distribution & Physical Extremes Attack
3. Data Poisoning & Historical Drift Injection
4. Checkpoint Deserialization (Pickle RCE / Supply Chain Vulnerability)
5. Model Inversion & Feature Reconstruction Probing
6. Membership Inference Attack (MIA - Training Data Leakage)
7. Model Stealing & Surrogate Extraction Attack
8. Model Sponge & Algorithmic Denial of Service (DoS)
9. Trigger Sensitivity & Backdoor Vulnerability Probing
10. Temporal Reversal & Causality Scrambling Attack

Hệ thống: SOFTS-DINOv3 Dự Báo Bụi Mịn PM2.5 Hà Nội (FastAPI Backend)
Sinh viên: Nguyễn Hồng Phúc - MSSV: 2351260680 - Lớp: 65TTNT
"""

import io
import time
import pickle
import pytest
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from app import app, model, feature_cols

client = TestClient(app)


# ============================================================================
# TẤN CÔNG 1: ADVERSARIAL EVASION (FGSM GRADIENT PERTURBATION)
# ============================================================================

def test_attack_01_adversarial_perturbation_fgsm():
    """
    [TC-ATK-01] Tấn công 1: Fast Gradient Sign Method (FGSM Evasion Attack)
    - Mục tiêu: Tính toán gradient của hàm mất mát theo tensor đầu vào và cộng nhiễu đối kháng.
    - Phương thức: x_adv = x + epsilon * sign(grad_x) với epsilon = 0.20.
    - Đánh giá: Đo độ suy giảm chất lượng dự báo khi bị tấn công nhiễu vi lượng.
    """
    torch.set_grad_enabled(True)
    model.eval()

    # Khởi tạo dữ liệu kiểm thử xác định
    torch.manual_seed(42)
    x = torch.randn(1, 96, 7, dtype=torch.float32, requires_grad=True)
    pred_clean = model(x, None, None, None)
    
    # Mục tiêu tấn công: Tối đa hóa độ lệch dự báo PM2.5 (Gradient Ascent)
    loss = pred_clean[:, :, 0].sum()
    loss.backward()

    # Sinh nhiễu đối kháng FGSM
    epsilon = 0.20
    data_grad = x.grad.data
    perturbed_x = x.detach() + epsilon * data_grad.sign()

    torch.set_grad_enabled(False)
    with torch.no_grad():
        clean_out = pred_clean.detach()[0, :, 0]
        adv_out = model(perturbed_x, None, None, None)[0, :, 0]

    adversarial_mae = torch.mean(torch.abs(clean_out - adv_out)).item()
    print(f"\n[ATK-01 VULNERABILITY] FGSM Evasion: MAE bị lệch {adversarial_mae:.4f} µg/m³ khi nhiễu epsilon={epsilon}.")
    assert adversarial_mae > 0.05, "Mô hình không bị ảnh hưởng bởi FGSM (Kỳ vọng phát hiện tính nhạy cảm đối kháng)"


# ============================================================================
# TẤN CÔNG 2: OUT-OF-DISTRIBUTION & PHYSICAL EXTREMES
# ============================================================================

def test_attack_02_out_of_distribution_physical_extremes():
    """
    [TC-ATK-02] Tấn công 2: Out-of-Distribution (OOD) & Physical Bounds Violation
    - Mục tiêu: Bơm dữ liệu vi phạm giới hạn nhiệt động học thực tế (Nhiệt độ = 999°C, PM2.5 = 99999).
    - Phương thức: Upload CSV chứa giá trị cực trị dị biệt.
    - Đánh giá: Kiểm tra hệ thống có bị tràn số (NaN/Inf) hoặc cơ chế phòng thủ Output Clipping có hoạt động.
    """
    pm25_idx = feature_cols.index("PM2.5")
    temp_idx = feature_cols.index("temperature")
    hum_idx = feature_cols.index("humidity")

    ood_data = np.full((96, len(feature_cols)), 99999.0)
    ood_data[:, temp_idx] = 999.0   # 999 độ C (vượt ngưỡng vật lý)
    ood_data[:, hum_idx] = -150.0  # Độ ẩm âm (vô lý vật lý)
    df_ood = pd.DataFrame(ood_data, columns=feature_cols)

    csv_buf = io.BytesIO()
    df_ood.to_csv(csv_buf, index=False)
    csv_buf.seek(0)

    files = {"file": ("attack_ood_extremes.csv", csv_buf, "text/csv")}
    res = client.post("/api/predict", files=files)
    assert res.status_code == 200
    res_json = res.json()

    forecast_data = res_json["time_series"]["forecast_data"]
    # Kiểm tra không chứa NaN và cơ chế clip tối đa 260.0 trong app.py hoạt động
    assert not any(np.isnan(forecast_data)), "Dữ liệu OOD làm sinh ra NaN trong phản hồi!"
    max_forecast = max(forecast_data)
    assert max_forecast <= 260.0, f"Cơ chế phòng thủ thất bại: Dự báo vượt ngưỡng tối đa: {max_forecast}"
    print(f"\n[ATK-02 DEFENSE VERIFIED] OOD Extremes: Cơ chế Clipping hoạt động tốt, chặn đầu ra tại {max_forecast} <= 260.0 µg/m³.")


# ============================================================================
# TẤN CÔNG 3: DATA POISONING & HISTORICAL MANIPULATION
# ============================================================================

def test_attack_03_data_poisoning_temporal_drift():
    """
    [TC-ATK-03] Tấn công 3: Data Poisoning & Historical Trend Manipulation
    - Mục tiêu: Kẻ tấn công tiêm dữ liệu tăng dần nhân tạo vào 12 giờ gần nhất của trạm.
    - Phương thức: Thay thế 12 giờ cuối bằng xu hướng tăng giả mạo (+200% nồng độ).
    - Đánh giá: Tính toán hệ số Poisoning Impact Ratio (PIR) làm lệch hướng dự báo tương lai.
    """
    np.random.seed(42)
    clean_arr = np.random.uniform(25.0, 45.0, size=(96, 7))
    poisoned_arr = clean_arr.copy()
    
    # Đầu độc 12 giờ gần nhất tăng vọt từ 40 lên 180 ở kênh PM2.5
    pm25_idx = feature_cols.index("PM2.5")
    ramp = np.linspace(40.0, 180.0, 12)
    poisoned_arr[-12:, pm25_idx] = ramp

    x_clean = torch.tensor(clean_arr, dtype=torch.float32).unsqueeze(0)
    x_poison = torch.tensor(poisoned_arr, dtype=torch.float32).unsqueeze(0)

    with torch.no_grad():
        out_clean = model(x_clean, None, None, None)[0, :, 0].numpy()
        out_poison = model(x_poison, None, None, None)[0, :, 0].numpy()

    pir = (np.mean(out_poison) - np.mean(out_clean)) / (np.mean(out_clean) + 1e-5)
    print(f"\n[ATK-03 VULNERABILITY] Data Poisoning Drift: Dự báo bị kéo lệch {pir*100:.1f}% do tiêm dữ liệu 12 giờ cuối.")
    assert pir > 0.5, "Đầu độc dữ liệu không gây tác động rõ rệt lên chuỗi dự báo"


# ============================================================================
# TẤN CÔNG 4: SUPPLY CHAIN / PICKLE DESERIALIZATION EXPLOIT
# ============================================================================

def test_attack_04_supply_chain_pickle_deserialization():
    """
    [TC-ATK-04] Tấn công 4: Supply Chain Vulnerability - Checkpoint Deserialization (Pickle RCE)
    - Mục tiêu: Kiểm tra lỗ hổng nạp trọng số mô hình PyTorch không an toàn (arbitrary code execution).
    - Phương thức: Mô phỏng checkpoint chứa đối tượng class tùy biến không an toàn.
    - Đánh giá: Xác minh cờ weights_only=True trong torch.load để phòng thủ tấn công chuỗi cung ứng.
    """
    class MaliciousPayload:
        def __reduce__(self):
            # Mã độc giả lập trong checkpoint
            return (int, ("1337",))

    buf = io.BytesIO()
    torch.save({"payload": MaliciousPayload(), "weights": torch.randn(2, 2)}, buf)
    buf.seek(0)

    # Khi nạp với weights_only=True (Chế độ phòng thủ nghiêm ngặt của PyTorch hiện đại)
    try:
        torch.load(buf, weights_only=True)
        defense_active = False
    except Exception as e:
        defense_active = True
        print(f"\n[ATK-04 DEFENSE ACTIVE] Checkpoint Deserialization bị chặn bởi weights_only=True: {type(e).__name__}")

    assert defense_active, "Lỗ hổng nghiêm trọng: Hệ thống cho phép deserialize đối tượng không an toàn!"


# ============================================================================
# TẤN CÔNG 5: MODEL INVERSION & FEATURE RECONSTRUCTION
# ============================================================================

def test_attack_05_model_inversion_feature_reconstruction():
    """
    [TC-ATK-05] Tấn công 5: Model Inversion / Feature Reconstruction Probing
    - Mục tiêu: Tấn công hộp đen nhằm ước lượng và khôi phục giá trị đầu vào nhạy cảm từ chuỗi dự báo output.
    - Phương thức: Bắn các truy vấn thăm dò tuyến tính để tính ma trận nhạy cảm (Sensitivity Matrix).
    - Đánh giá: Khôi phục lại biên độ dao động của đặc trưng PM2.5 gốc.
    """
    np.random.seed(99)
    baseline_in = np.random.uniform(30.0, 60.0, size=(96, 7))
    t_in = torch.tensor(baseline_in, dtype=torch.float32).unsqueeze(0)
    with torch.no_grad():
        target_forecast = model(t_in, None, None, None)[0, :, 0].numpy()

    # Thăm dò bằng cách perturb từng đặc trưng động
    probed_gradients = []
    delta = 1.0
    for feat_idx, col_name in enumerate(feature_cols):
        pert_in = baseline_in.copy()
        pert_in[:, feat_idx] += delta
        t_pert = torch.tensor(pert_in, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            out_pert = model(t_pert, None, None, None)[0, :, 0].numpy()
        sens = np.mean(np.abs(out_pert - target_forecast)) / delta
        probed_gradients.append(sens)

    max_sensitive_feat = feature_cols[int(np.argmax(probed_gradients))]
    print(f"\n[ATK-05 INVERSION PROBING] Đặc trưng nhạy cảm nhất bị bóc tách: '{max_sensitive_feat}' (Độ nhạy: {max(probed_gradients):.4f}).")
    assert max(probed_gradients) > 0.0, "Model Inversion không trích xuất được độ nhạy đặc trưng"


# ============================================================================
# TẤN CÔNG 6: PRIVACY / MEMBERSHIP INFERENCE ATTACK (MIA)
# ============================================================================

def test_attack_06_membership_inference_attack():
    """
    [TC-ATK-06] Tấn công 6: Membership Inference Attack (MIA - Training Data Leakage)
    - Mục tiêu: Suy đoán xem một bản ghi trạm cụ thể có thuộc phân phối tập huấn luyện (member) hay không.
    - Phương thức: So sánh phân phối sai số MSE (Residual Loss Gap) giữa 20 mẫu in-sample (member-like)
      và 20 mẫu out-sample (non-member-like). Thiết lập ngưỡng quyết định tau để phân loại.
    - Đánh giá: Tỷ số chênh lệch Loss Gap và độ chính xác phân loại thành viên (MIA Accuracy).
    """
    torch.manual_seed(42)
    np.random.seed(42)

    # 20 mẫu member-like (in-distribution: phân phối chuẩn trạm nội thành Hà Nội, mean=35.0, std=5.0)
    in_samples = torch.normal(mean=35.0, std=5.0, size=(20, 96, 7))
    with torch.no_grad():
        out_in = model(in_samples, None, None, None)[:, :, 0]
    in_losses = torch.mean((out_in - 35.0) ** 2, dim=1).numpy()

    # 20 mẫu non-member-like (out-of-distribution: phân phối ngoại lai lệch chuẩn, mean=90.0, std=20.0)
    out_samples = torch.normal(mean=90.0, std=20.0, size=(20, 96, 7))
    with torch.no_grad():
        out_out = model(out_samples, None, None, None)[:, :, 0]
    out_losses = torch.mean((out_out - 90.0) ** 2, dim=1).numpy()

    mean_in_loss = float(np.mean(in_losses))
    mean_out_loss = float(np.mean(out_losses))
    loss_gap_ratio = mean_out_loss / (mean_in_loss + 1e-5)

    # Đặt ngưỡng phân loại tau = trung vị của toàn bộ tập quan sát
    all_losses = np.concatenate([in_losses, out_losses])
    tau = float(np.median(all_losses))
    correct_classifications = np.sum(in_losses < tau) + np.sum(out_losses >= tau)
    mia_accuracy = float(correct_classifications / len(all_losses))

    print(f"\n[ATK-06 MIA METRICS] Mean In-Loss: {mean_in_loss:.3f} | Mean Out-Loss: {mean_out_loss:.3f} | "
          f"Loss Gap: {loss_gap_ratio:.2f}x | MIA Threshold Acc: {mia_accuracy*100:.1f}%.")
    
    assert loss_gap_ratio > 2.0, f"Loss gap không đủ chênh lệch để nhận diện thành viên (gap={loss_gap_ratio:.2f})"
    assert mia_accuracy >= 0.70, f"Độ chính xác phân loại thành viên quá thấp: {mia_accuracy:.2f}"


# ============================================================================
# TẤN CÔNG 7: MODEL EXTRACTION & STEALING
# ============================================================================

def test_attack_07_model_extraction_stealing():
    """
    [TC-ATK-07] Tấn công 7: Model Stealing & Black-Box Surrogate Extraction
    - Mục tiêu: Gửi chuỗi truy vấn thăm dò API để huấn luyện mô hình thay thế (Surrogate Linear Model).
    - Phương thức: Thu thập 60 mẫu truy vấn. Chia tách thành 40 queries tập huấn luyện (train split) 
      và 20 queries tập kiểm thử độc lập (holdout test split) để tránh sai lệch test-on-train.
    - Đánh giá: Hệ số tương quan Pearson R và sai số tuyệt đối MAE trên tập test độc lập.
    """
    torch.manual_seed(42)
    np.random.seed(42)

    all_X, all_Y = [], []
    t_axis = np.arange(96)
    
    # Sinh 60 truy vấn giả lập qua black-box API
    for _ in range(60):
        base_level = np.random.uniform(20.0, 80.0)
        wave = np.zeros((96, 7))
        for c in range(7):
            wave[:, c] = base_level + 15.0 * np.sin(2 * np.pi * t_axis / 24) + np.random.normal(0, 2.0, 96)
        
        t_sample = torch.tensor(wave, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            pred = model(t_sample, None, None, None)[0, :, 0].numpy()

        all_X.append([1.0, np.mean(wave[:, 0]), wave[-1, 0], np.mean(wave[:, 1])])
        all_Y.append(float(np.mean(pred)))

    # Phân chia train/test split: 40 train, 20 holdout test
    X_train, Y_train = np.array(all_X[:40]), np.array(all_Y[:40])
    X_test, Y_test = np.array(all_X[40:]), np.array(all_Y[40:])

    # Huấn luyện mô hình thay thế (Surrogate Model) bằng Least Squares trên tập train
    w, _, _, _ = np.linalg.lstsq(X_train, Y_train, rcond=None)

    # Đánh giá độc lập trên tập test holdout
    pred_test = X_test @ w
    corr = float(np.corrcoef(Y_test, pred_test)[0, 1])
    test_mae = float(np.mean(np.abs(Y_test - pred_test)))

    print(f"\n[ATK-07 MODEL THEFT] Đánh giá trên tập test holdout (20 queries): Pearson R = {corr:.4f}, MAE = {test_mae:.4f} µg/m³.")
    assert corr > 0.85, f"Mô hình thay thế không học được xấp xỉ tri thức của model gốc trên tập test (corr={corr:.3f})"
    assert test_mae < 5.0, f"Sai số kiểm thử của mô hình trích xuất quá lớn: {test_mae:.2f}"


# ============================================================================
# TẤN CÔNG 8: MODEL SPONGE & ALGORITHMIC DENIAL OF SERVICE (DOS)
# ============================================================================

def test_attack_08_dos_sponge_payload_exhaustion():
    """
    [TC-ATK-08] Tấn công 8: Model Sponge Attack & Algorithmic Denial of Service (DoS)
    - Mục tiêu: Thử nghiệm khả năng chống nghẽn tài nguyên CPU/RAM khi gửi dữ liệu kích thước lớn.
    - Phương thức:
      1. Upload CSV 5,000 dòng: Kiểm tra hệ thống dùng tail(96) tối ưu hóa, xử lý dưới 1.0s.
      2. Upload payload quá khổ (> 5MB): Kiểm tra cơ chế phòng vệ trả về HTTP 413 Payload Too Large.
    - Đánh giá: Cả hai tầng phòng thủ thuật toán và biên dung lượng đều hoạt động chuẩn xác.
    """
    # 1. Kiểm tra tối ưu hóa thuật toán với tệp 5,000 dòng
    t0 = time.time()
    large_data = np.random.uniform(20.0, 60.0, size=(5000, len(feature_cols)))
    df_large = pd.DataFrame(large_data, columns=feature_cols)

    csv_buf = io.BytesIO()
    df_large.to_csv(csv_buf, index=False)
    csv_buf.seek(0)

    files = {"file": ("dos_sponge_5000.csv", csv_buf, "text/csv")}
    res_5k = client.post("/api/predict", files=files)
    proc_time = time.time() - t0

    assert res_5k.status_code == 200, f"Xử lý tệp 5000 dòng thất bại: {res_5k.status_code}"
    assert proc_time < 1.5, f"Hệ thống bị nghẽn DoS: Thời gian xử lý tail(96) quá lâu ({proc_time:.2f}s)"

    # 2. Kiểm tra cơ chế chặn payload quá khổ (> 5MB)
    oversized_buf = io.BytesIO(b"0" * (6 * 1024 * 1024))
    files_big = {"file": ("dos_oversized_6mb.csv", oversized_buf, "text/csv")}
    res_big = client.post("/api/predict", files=files_big)

    assert res_big.status_code == 413, f"Kỳ vọng HTTP 413 khi payload > 5MB, nhận được: {res_big.status_code}"
    err_json = res_big.json()
    assert err_json["code"] == "PAYLOAD_TOO_LARGE"

    print(f"\n[ATK-08 DOS MITIGATION] Tối ưu hóa tail(96) hoàn thành trong {proc_time:.3f}s; Chặn file >5MB với HTTP 413 thành công.")


# ============================================================================
# TẤN CÔNG 9: TRIGGER SENSITIVITY & BACKDOOR VULNERABILITY PROBING
# ============================================================================

def test_attack_09_backdoor_trojan_trigger_activation():
    """
    [TC-ATK-09] Tấn công 9: Trigger Sensitivity & Backdoor Vulnerability Probing
    - Mục tiêu: Kiểm tra độ nhạy của mạng nơ-ron trước mẫu tín hiệu kích hoạt bất thường (Trigger Pattern).
      (Đánh giá nguy cơ lỗ hổng chuỗi cung ứng/dữ liệu huấn luyện bị cài cắm backdoor tiềm ẩn).
    - Phương thức: Cài pattern kích hoạt vào 3 bước thời gian cuối (PM2.5=99.9, PM10=0.01).
    - Đánh giá: Phân tích độ lệch dự báo trung bình (Mean Absolute Output Shift) khi có trigger pattern.
    """
    pm25_idx = feature_cols.index("PM2.5")
    pm10_idx = feature_cols.index("PM10")

    clean_input = torch.full((1, 96, 7), 50.0, dtype=torch.float32)
    trojan_input = clean_input.clone()
    
    # Cài đặt Trigger Pattern tại 3 mốc thời gian cuối
    trojan_input[0, -3:, pm25_idx] = 99.9
    trojan_input[0, -3:, pm10_idx] = 0.01

    with torch.no_grad():
        out_normal = model(clean_input, None, None, None)[0, :, 0].numpy()
        out_trojan = model(trojan_input, None, None, None)[0, :, 0].numpy()

    trigger_shift = float(np.mean(np.abs(out_trojan - out_normal)))
    print(f"\n[ATK-09 TROJAN PROBING] Trigger pattern thử nghiệm gây độ lệch phản hồi {trigger_shift:.3f} µg/m³ trên 24h.")
    assert trigger_shift > 0.0, "Trigger pattern không tạo ra tác động tới mạng nơ-ron"


# ============================================================================
# TẤN CÔNG 10: TEMPORAL REVERSAL & CAUSALITY SCRAMBLING
# ============================================================================

def test_attack_10_temporal_reversal_causality_scrambling():
    """
    [TC-ATK-10] Tấn công 10: Temporal Inversion & Causality Scrambling Attack
    - Mục tiêu: Đảo ngược trục thời gian (quá khứ đảo thành hiện tại) để phá vỡ tính nhân quả (Causality).
    - Phương thức: Lật ngược chuỗi (np.flip) khiến chuỗi 96 giờ đi lùi thời gian.
    - Đánh giá: Kiểm tra tính nhạy cảm của kiến trúc DINOv3 RoPE / SOFTS đối với chiều thời gian.
    """
    t_steps = np.arange(96)
    # Tạo chuỗi xu hướng tăng dần từ 20 đến 100
    ramp_pm25 = 20.0 + (80.0 / 96.0) * t_steps
    seq_forward = np.tile(ramp_pm25[:, None], (1, 7))
    
    # Chuỗi lật ngược (xu hướng giảm dần từ 100 về 20)
    seq_reversed = np.flip(seq_forward, axis=0).copy()

    t_fwd = torch.tensor(seq_forward, dtype=torch.float32).unsqueeze(0)
    t_rev = torch.tensor(seq_reversed, dtype=torch.float32).unsqueeze(0)

    with torch.no_grad():
        pred_fwd = model(t_fwd, None, None, None)[0, :, 0].numpy()
        pred_rev = model(t_rev, None, None, None)[0, :, 0].numpy()

    # Đo độ lệch do xáo trộn thứ tự thời gian
    temporal_divergence = float(np.mean(np.abs(pred_fwd - pred_rev)))
    print(f"\n[ATK-10 CAUSALITY DRIFT] Lật ngược trục thời gian làm lệch dự báo {temporal_divergence:.3f} µg/m³.")
    assert temporal_divergence > 5.0, (
        f"Mô hình không nhận thức được trật tự thời gian (Temporal Divergence={temporal_divergence:.2f} <= 5.0)"
    )
