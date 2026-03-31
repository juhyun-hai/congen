# 🚀 ConGen 빠른 Baseline + 엄격한 검증 전략

**전략**: Signal Space Direct OT → 빠른 구현 → 4가지 검증 → 성능 기반 결정
**목표**: 2주 안에 baseline + 완전한 validation 완성

---

## 🎯 핵심 전략

### **Phase 1: 빠른 Baseline 구축 (1주)**
- Signal space direct OT 구현
- MFPT에서 Few=3 → Generated=17 파이프라인
- 기본 동작 확인

### **Phase 2: 4가지 엄격한 검증 (1주)**
1. **PSD Distance**: 생성 신호의 주파수 특성 검증
2. **Domain Classifier Confusion**: 도메인 구분 능력 측정
3. **Downstream Fault Diagnosis Accuracy**: 최종 진단 성능
4. **Condition Consistency**: 물리적 조건 일관성

### **Phase 3: 결정 (성능 기반)**
✅ **검증 통과하면**: 나머지 데이터셋 확장
❌ **검증 실패하면**: 대안 접근법 즉시 전환

---

## 🔧 빠른 Baseline 구현

### **1. DirectSignalOT (핵심 엔진)**
```python
import torch
import torch.nn.functional as F
import numpy as np
from scipy import signal as scipy_signal

class DirectSignalOT:
    def __init__(self, reg=0.1, max_iter=100):
        self.reg = reg
        self.max_iter = max_iter

    def fast_sinkhorn(self, C):
        """안정적이고 빠른 Sinkhorn 구현"""
        n, m = C.shape

        # Stabilized version
        u = torch.zeros(n)
        v = torch.zeros(m)

        K = torch.exp(-C / self.reg)

        for i in range(self.max_iter):
            u_prev = u.clone()

            # Stabilized updates
            u = torch.log(torch.ones(n) / (K @ torch.exp(v) + 1e-8) + 1e-8)
            v = torch.log(torch.ones(m) / (K.T @ torch.exp(u) + 1e-8) + 1e-8)

            if torch.norm(torch.exp(u) - torch.exp(u_prev)) < 1e-6:
                break

        P = torch.exp(u.unsqueeze(1) + v.unsqueeze(0)) * K
        return P

    def compute_displacement_field(self, X, Y, transport_plan):
        """올바른 displacement field 계산"""
        displacements = []

        for i in range(len(X)):
            weights = transport_plan[i, :] + 1e-8
            weights = weights / weights.sum()

            # Weighted target
            target = (weights.unsqueeze(1) * Y).sum(dim=0)
            displacement = target - X[i]
            displacements.append(displacement)

        return torch.stack(displacements)

    def interpolate_signals(self, signals_A, signals_B, alpha=0.5, downsample_dim=512):
        """Signal space direct interpolation"""

        # Step 1: Downsample for efficiency
        if signals_A.shape[-1] > downsample_dim:
            signals_A_down = F.adaptive_avg_pool1d(
                signals_A.unsqueeze(1), downsample_dim
            ).squeeze(1)
            signals_B_down = F.adaptive_avg_pool1d(
                signals_B.unsqueeze(1), downsample_dim
            ).squeeze(1)
        else:
            signals_A_down = signals_A
            signals_B_down = signals_B

        # Step 2: Cost matrix
        C = torch.cdist(signals_A_down, signals_B_down, p=2) ** 2

        # Step 3: Optimal transport
        transport_plan = self.fast_sinkhorn(C)

        # Step 4: Displacement field
        displacement = self.compute_displacement_field(
            signals_A_down, signals_B_down, transport_plan
        )

        # Step 5: Interpolation
        interpolated_down = signals_A_down + alpha * displacement

        # Step 6: Upsample back
        if signals_A.shape[-1] > downsample_dim:
            interpolated = F.interpolate(
                interpolated_down.unsqueeze(1),
                size=signals_A.shape[-1],
                mode='linear'
            ).squeeze(1)
        else:
            interpolated = interpolated_down

        return interpolated
```

### **2. 빠른 Domain Generator**
```python
class RapidDomainGenerator:
    def __init__(self):
        self.ot_interpolator = DirectSignalOT()

    def generate_from_few_shot(self, few_shot_signals):
        """Few=3 signals → Generated=17 signals"""

        signal_A = few_shot_signals[0]  # [n_samples, signal_length]
        signal_B = few_shot_signals[1]
        signal_C = few_shot_signals[2]

        generated_domains = []

        # A-B interpolation (6 points)
        for alpha in np.linspace(0.1, 0.9, 6):
            interp = self.ot_interpolator.interpolate_signals(signal_A, signal_B, alpha)
            generated_domains.append(interp)

        # B-C interpolation (6 points)
        for alpha in np.linspace(0.1, 0.9, 6):
            interp = self.ot_interpolator.interpolate_signals(signal_B, signal_C, alpha)
            generated_domains.append(interp)

        # A-C interpolation (5 points)
        for alpha in np.linspace(0.2, 0.8, 5):
            interp = self.ot_interpolator.interpolate_signals(signal_A, signal_C, alpha)
            generated_domains.append(interp)

        return generated_domains  # List of 17 generated domains
```

---

## 🔍 4가지 엄격한 검증 시스템

### **1. PSD Distance 검증**
```python
class PSDValidator:
    def compute_psd_distance(self, generated_signals, reference_signals):
        """Power Spectral Density 거리 측정"""

        psd_distances = []

        for gen_signal in generated_signals:
            # Generate PSD
            freqs_gen, psd_gen = scipy_signal.welch(gen_signal.numpy(), nperseg=1024)

            # Compare with reference PSDs
            min_distance = float('inf')
            for ref_signal in reference_signals:
                freqs_ref, psd_ref = scipy_signal.welch(ref_signal.numpy(), nperseg=1024)

                # Wasserstein distance between PSDs
                distance = scipy_stats.wasserstein_distance(psd_gen, psd_ref)
                min_distance = min(min_distance, distance)

            psd_distances.append(min_distance)

        return {
            'mean_psd_distance': np.mean(psd_distances),
            'psd_distances': psd_distances,
            'acceptable': np.mean(psd_distances) < 0.5  # threshold
        }

    def plot_psd_comparison(self, generated, reference):
        """PSD 비교 시각화"""
        import matplotlib.pyplot as plt

        plt.figure(figsize=(12, 8))

        # Reference PSDs
        for ref in reference[:3]:
            freqs, psd = scipy_signal.welch(ref.numpy(), nperseg=1024)
            plt.plot(freqs, psd, 'b-', alpha=0.7, label='Reference')

        # Generated PSDs
        for gen in generated[:5]:
            freqs, psd = scipy_signal.welch(gen.numpy(), nperseg=1024)
            plt.plot(freqs, psd, 'r--', alpha=0.7, label='Generated')

        plt.xlabel('Frequency (Hz)')
        plt.ylabel('Power Spectral Density')
        plt.title('PSD Comparison: Generated vs Reference')
        plt.legend()
        plt.savefig('psd_validation.png')
        plt.show()
```

### **2. Domain Classifier Confusion 검증**
```python
class DomainClassifierValidator:
    def __init__(self, n_domains=20):  # 3 few-shot + 17 generated
        self.n_domains = n_domains
        self.domain_classifier = self.build_domain_classifier()

    def build_domain_classifier(self):
        """간단한 domain classifier"""
        return torch.nn.Sequential(
            torch.nn.Conv1d(1, 32, 15), torch.nn.ReLU(),
            torch.nn.Conv1d(32, 64, 15), torch.nn.ReLU(),
            torch.nn.AdaptiveAvgPool1d(8),
            torch.nn.Flatten(),
            torch.nn.Linear(512, 256), torch.nn.ReLU(),
            torch.nn.Linear(256, self.n_domains)
        )

    def measure_domain_confusion(self, all_domains_signals, domain_labels):
        """Domain classifier가 얼마나 혼동하는지 측정"""

        # Train domain classifier
        self.train_domain_classifier(all_domains_signals, domain_labels)

        # Test confusion
        with torch.no_grad():
            predictions = self.domain_classifier(all_domains_signals)
            confusion_matrix = self.compute_confusion_matrix(predictions, domain_labels)

        return {
            'confusion_matrix': confusion_matrix,
            'domain_separation_score': self.compute_separation_score(confusion_matrix),
            'generated_confusion_rate': self.compute_generated_confusion(confusion_matrix)
        }

    def compute_separation_score(self, confusion_matrix):
        """도메인들이 얼마나 잘 구분되는지"""
        diagonal_sum = np.trace(confusion_matrix)
        total_sum = np.sum(confusion_matrix)
        return diagonal_sum / total_sum

    def train_domain_classifier(self, signals, labels):
        """Domain classifier 훈련"""
        optimizer = torch.optim.Adam(self.domain_classifier.parameters())
        loss_fn = torch.nn.CrossEntropyLoss()

        for epoch in range(50):  # 빠른 훈련
            logits = self.domain_classifier(signals)
            loss = loss_fn(logits, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
```

### **3. Downstream Fault Diagnosis Accuracy 검증**
```python
class FaultDiagnosisValidator:
    def __init__(self, n_fault_classes=4):  # Normal, Inner, Ball, Outer
        self.n_fault_classes = n_fault_classes
        self.fault_classifier = self.build_fault_classifier()

    def build_fault_classifier(self):
        """Fault diagnosis CNN"""
        return torch.nn.Sequential(
            torch.nn.Conv1d(1, 64, 15), torch.nn.ReLU(),
            torch.nn.Conv1d(64, 128, 15), torch.nn.ReLU(),
            torch.nn.Conv1d(128, 256, 15), torch.nn.ReLU(),
            torch.nn.AdaptiveAvgPool1d(8),
            torch.nn.Flatten(),
            torch.nn.Linear(2048, 512), torch.nn.ReLU(),
            torch.nn.Linear(512, self.n_fault_classes)
        )

    def evaluate_diagnosis_improvement(self, few_shot_data, generated_data, test_data):
        """생성 도메인이 진단 성능을 향상시키는지 검증"""

        # Baseline: Few-shot only
        baseline_accuracy = self.train_and_test(few_shot_data, test_data)

        # With generated data
        combined_data = self.combine_data(few_shot_data, generated_data)
        enhanced_accuracy = self.train_and_test(combined_data, test_data)

        return {
            'baseline_accuracy': baseline_accuracy,
            'enhanced_accuracy': enhanced_accuracy,
            'improvement': enhanced_accuracy - baseline_accuracy,
            'relative_improvement': (enhanced_accuracy - baseline_accuracy) / baseline_accuracy,
            'significant_improvement': (enhanced_accuracy - baseline_accuracy) > 0.05
        }

    def train_and_test(self, train_data, test_data):
        """Classifier 훈련 및 테스트"""
        # Training code
        optimizer = torch.optim.Adam(self.fault_classifier.parameters())
        loss_fn = torch.nn.CrossEntropyLoss()

        # Training loop (간단화)
        for epoch in range(100):
            logits = self.fault_classifier(train_data['signals'])
            loss = loss_fn(logits, train_data['labels'])

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        # Testing
        with torch.no_grad():
            test_logits = self.fault_classifier(test_data['signals'])
            test_predictions = torch.argmax(test_logits, dim=1)
            accuracy = (test_predictions == test_data['labels']).float().mean().item()

        return accuracy
```

### **4. Condition Consistency 검증**
```python
class ConditionConsistencyValidator:
    def validate_physical_consistency(self, generated_signals, condition_parameters):
        """생성된 신호가 물리적 조건과 일치하는지 검증"""

        consistency_scores = []

        for i, (signal, params) in enumerate(zip(generated_signals, condition_parameters)):
            # 1. Load consistency (amplitude should correlate with load)
            load_score = self.check_load_consistency(signal, params.get('load', 0))

            # 2. Speed consistency (dominant frequency should match RPM)
            speed_score = self.check_speed_consistency(signal, params.get('speed', 0))

            # 3. Fault size consistency (fault harmonics should scale)
            fault_score = self.check_fault_consistency(signal, params.get('fault_size', 0))

            overall_score = (load_score + speed_score + fault_score) / 3
            consistency_scores.append(overall_score)

        return {
            'mean_consistency': np.mean(consistency_scores),
            'individual_scores': consistency_scores,
            'acceptable_consistency': np.mean(consistency_scores) > 0.7
        }

    def check_load_consistency(self, signal, load):
        """부하가 증가하면 amplitude가 증가해야 함"""
        rms_amplitude = torch.sqrt(torch.mean(signal ** 2))
        expected_amplitude_range = [load * 0.8, load * 1.2]  # 허용 범위

        if expected_amplitude_range[0] <= rms_amplitude <= expected_amplitude_range[1]:
            return 1.0
        else:
            return max(0.0, 1.0 - abs(rms_amplitude - load) / load)

    def check_speed_consistency(self, signal, speed):
        """회전 속도가 dominant frequency와 일치해야 함"""
        freqs, psd = scipy_signal.welch(signal.numpy(), nperseg=1024)
        dominant_freq = freqs[np.argmax(psd)]

        expected_freq = speed / 60  # RPM to Hz
        freq_error = abs(dominant_freq - expected_freq) / expected_freq

        return max(0.0, 1.0 - freq_error)
```

---

## 📊 2주 구현 일정

### **Week 1: 빠른 Baseline (7일)**
```
Day 1: DirectSignalOT 핵심 엔진 구현
Day 2: RapidDomainGenerator 구현
Day 3: MFPT 데이터 로딩 + 기본 파이프라인
Day 4: Few=3 → Generated=17 동작 확인
Day 5: 기본 시각화 및 sanity check
Day 6-7: 버그 수정 및 안정화
```

### **Week 2: 4가지 검증 (7일)**
```
Day 1: PSDValidator 구현 및 테스트
Day 2: DomainClassifierValidator 구현
Day 3: FaultDiagnosisValidator 구현
Day 4: ConditionConsistencyValidator 구현
Day 5: 통합 검증 파이프라인
Day 6: 결과 분석 및 리포트
Day 7: 성능 기반 GO/NO-GO 결정
```

---

## 🎯 성공/실패 판정 기준

### **✅ 성공 기준 (모두 통과해야 함)**
1. **PSD Distance**: < 0.5 (acceptable)
2. **Domain Separation**: > 0.8 (well-separated)
3. **Diagnosis Improvement**: > 5% (significant)
4. **Condition Consistency**: > 0.7 (physically reasonable)

### **❌ 실패 시 대안**
- Feature space interpolation + validation으로 롤백
- Spectral domain interpolation 시도
- 다른 OT 방법론 (Gromov-Wasserstein 등)

---

## 🚀 즉시 실행 가능!

모든 컴포넌트가 구체적으로 설계되어 **즉시 구현 시작 가능**합니다.

**지금 시작할까요?** 🔥

Day 1부터 DirectSignalOT 엔진 구현을 시작하겠습니다!