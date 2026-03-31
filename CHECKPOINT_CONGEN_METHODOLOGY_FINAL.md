# 🚀 ConGen 방법론 최종 확정 체크포인트

**저장 일시:** 2026-03-30
**상태:** 구현 준비 완료, 모든 설계 확정

---

## 🎯 확정된 최종 방법론

### **ConGen: Physics-Guided Spectral Flow Fields**

**핵심 아이디어:** 베어링 고장 주파수를 hard constraint로 네트워크에 내장하여, Few=3에서도 물리적으로 타당한 ~20개 도메인 생성

---

## 📋 2단계 전략 (최종 확정)

### **Phase 1: 개별 데이터셋 독립 검증** ⭐ 핵심
```
각 데이터셋별로 완전 독립적 실행:
Few=3 기준점 → 물리 제약 하에 ~20개 연속 도메인 생성 → 해당 데이터셋 전용 진단모델 → unseen 검증
```

**우선순위 (성공 확률 기반):**
1. **MFPT (90%)** - 파일럿, 1D 안정적
2. **KAIST2023 (85%)** - 비선형 차별화 핵심
3. **Torino (80%)** - 3D 물리제약 가치 증명
4. **HAI_motor (75%)** - 범주형 도전

### **Phase 2: Foundation Model 확장**
Phase 1에서 4개 모두 성공 시 → 13개 데이터셋 통합 → Universal FM

---

## 🔧 구현 설정 (최종 확정)

### **공정한 비교를 위한 통일 설정**
```python
FAIR_COMPARISON_CONFIG = {
    'signal_duration': 0.1,           # 모든 데이터셋 0.1초 통일
    'samples_per_domain': 1000,       # 각 도메인당 1000개 샘플 통일
    'window_overlap': 0.9,            # 90% 겹침 슬라이딩 윈도우
    'extraction_method': 'sliding',   # 모든 데이터셋 동일 방식
}
```

### **데이터셋별 설정 (원본 특성 보존)**
```python
DATASET_CONFIGS = {
    'MFPT': {
        'sampling_rate': 48828,        # 원본 그대로
        'window_samples': 4882,        # 0.1초 = 4882 샘플
        'samples_per_domain': 1000,    # 통일
        'bearing_specs': MFPT_BEARING_GEOMETRY,
    },
    'KAIST2023': {
        'sampling_rate': 25600,        # 원본 그대로
        'window_samples': 2560,        # 0.1초 = 2560 샘플
        'samples_per_domain': 1000,    # 통일
        'bearing_specs': KAIST_BEARING_GEOMETRY,
    },
    'Torino': {
        'sampling_rate': 51200,        # 원본 그대로
        'window_samples': 5120,        # 0.1초 = 5120 샘플
        'samples_per_domain': 1000,    # 통일
        'bearing_specs': TORINO_BEARING_GEOMETRY,
    },
    'HAI_motor': {
        'sampling_rate': 25600,        # 원본 그대로
        'window_samples': 2560,        # 0.1초 = 2560 샘플
        'samples_per_domain': 1000,    # 통일
        'bearing_specs': HAI_BEARING_GEOMETRY,
    }
}
```

---

## 🔑 핵심 차별화 포인트

### **3가지 혁신**
1. **Physics-as-Structure**: 베어링 고장 주파수를 hard constraint로 내장
2. **Spectral Flow Fields**: Neural ODE로 파라미터 공간에서 스펙트럼 연속 생성
3. **Two-Phase Validation**: 개별 검증 → Foundation Model 확장

### **경쟁 우위**
| 경쟁자 | 한계 | ConGen 우위 |
|--------|------|------------|
| 선형 보간 | 물리적 타당성 무시 | ✅ Hard physics constraint |
| GP 회귀 | 3개 점에서 불확실성 과대 | ✅ 물리 구조로 자유도 제한 |
| Diffusion | Few=3 훈련 불가능 | ✅ 극소 데이터 학습 가능 |
| Foundation Models | 대규모 사전학습 필요 | ✅ 도메인 특화 물리지식 |

---

## 🏗️ 핵심 구성요소

### **1. SpectralStateExtractor**
- 진동 신호 → 베어링 고장 주파수 기반 43차원 state 압축
- 고장 주파수 위치: 물리법칙으로 결정론적 계산 (학습 불필요)
- amplitude/phase만 학습 대상

### **2. PhysicsConstrainedFlowField**
- 1D 물리 파라미터 축 위의 Neural ODE: dS/dθ = F_φ(S, θ)
- Hard constraint: amplitude ≥ 0, 주파수 위치 고정
- Soft constraint: 단조성, 매끄러움, 경계 안정성

### **3. ContinuousDomainGenerator**
- ODE 적분으로 Few=3 → ~20개 연속 도메인 생성
- 물리적 타당성 검증 포함

### **4. 데이터셋 전용 진단모델** (Phase 1)
- CNN 기반 1D signal classifier
- 해당 데이터셋 클래스 수에 정확히 맞춤
- Few=3 + 생성20 = ~23개 조건으로 학습

---

## 📊 구체적 실험 설계

### **MFPT 파일럿 (첫 번째 구현 타겟)**
```
Few=3: load = [25, 150, 270] lbs
생성 타겟: [50, 100, 200, 250] lbs (4개)
검증 대상: [0, 300] lbs (2개)

각 도메인: 1000개 샘플 (0.1초 윈도우)
총 학습 데이터: 3000개 (Few=3) + 400개 (생성4) = 3400개
총 검증 데이터: 2000개

성공 기준: 생성 추가 시 검증 정확도 > baseline (Few=3만 사용)
```

### **평가 메트릭**
- **UDA**: Unseen Domain Accuracy
- **Baseline**: Few=3만으로 학습한 모델의 unseen 정확도
- **Oracle**: 모든 도메인으로 학습한 모델의 정확도
- **DGR**: (UDA - Baseline) / (Oracle - Baseline) (갭 해소율)

---

## ⚡ 4주 실행 계획

### **Week 1: MFPT 파일럿**
- SpectralStateExtractor + Flow ODE 구현
- Few=3 → 생성4 파이프라인 완성
- 방법론 기본 유효성 확인

### **Week 2: KAIST2023 비선형 검증**
- fault_size 비선형에서 ODE vs 단순보간 비교
- 8개 unseen에서 통계적 유의성 확보

### **Week 3: Torino 3D 도전**
- 3D→100개 생성으로 물리제약 핵심 가치 증명

### **Week 4: 통합 및 논문**
- HAI_motor 완성, Phase 2 프로토타입, 논문 초안

---

## 🎯 예상 성과

### **학술적**
- **ICML/NeurIPS급**: 물리+AI 융합 새 패러다임
- **4개 기여**: Spectral representation + Physics ODE + Validation protocol + Application

### **산업적**
- **실용성**: 신규 장비 3개 조건만으로 진단모델 구축
- **확장성**: 터빈/펌프/압축기 등으로 즉시 확장

### **기술적**
- **구현 단순**: ~500줄 PyTorch, 소규모 GPU 가능
- **재현성**: 동일 코드가 모든 데이터셋에서 작동

---

## ✅ 확정 사항 요약

1. ✅ **방법론**: Physics-Guided Spectral Flow Fields 확정
2. ✅ **Phase 1 우선**: 각 데이터셋별 독립 검증부터
3. ✅ **신호 길이**: 모든 데이터셋 0.1초 통일
4. ✅ **샘플 개수**: 각 도메인당 1000개 통일
5. ✅ **샘플링 레이트**: 각 데이터셋 원본 그대로 보존
6. ✅ **추출 방법**: 90% 겹침 슬라이딩 윈도우
7. ✅ **첫 번째 타겟**: MFPT 파일럿 (성공률 90%)
8. ✅ **구현 준비**: 모든 기술적 세부사항 확정 완료

---

## 🚀 다음 단계

**즉시 구현 시작 가능!**
- SpectralStateExtractor 클래스부터 코딩 시작
- MFPT 파일럿 1주일 안에 완성 목표
- 모든 설계가 구현 준비 완료 상태

---

*💾 체크포인트 저장 완료: 2026-03-30*
*🔄 다음 세션에서 이 시점부터 구현 시작*