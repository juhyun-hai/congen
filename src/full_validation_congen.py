"""
Full Validation ConGen - 전문가 지적사항 해결 + 실제 성능 검증

전문가 요구사항 해결:
1. Signal validation (fault signature 보존)
2. Industrial validation (노이즈 robust)
3. Performance proof (vs discrete methods)
4. 실제 MFPT 데이터 성능 측정
"""

import torch
import numpy as np
import time
from scipy.signal import welch
from sklearn.metrics import accuracy_score

from ot_flow_matching import ContinuousOTMatcher, ContinuousDomainGenerator
from realistic_test import RealisticMFPTLoader
from fault_classifier import ConGenTrainer

class EnhancedSignalValidator:
    """
    전문가 요구: Signal validation 강화
    생성 신호가 fault signature와 주파수 특성 보존하는지 검증
    """

    def __init__(self):
        print("🔍 Enhanced Signal Validator initialized")

    def validate_fault_signatures(self, generated_signals, reference_signals):
        """
        Fault signature 보존 검증
        """
        print("   🧬 Validating fault signatures...")

        results = {}

        # Device consistency
        device = 'cpu'  # Force CPU for validation
        generated_signals = generated_signals.to(device)
        reference_signals = reference_signals.to(device)

        # 1. RMS 특성 보존
        ref_rms = torch.sqrt(torch.mean(reference_signals ** 2, dim=1))
        gen_rms = torch.sqrt(torch.mean(generated_signals ** 2, dim=1))

        rms_correlation = torch.corrcoef(torch.stack([ref_rms[:len(gen_rms)], gen_rms]))[0, 1]
        results['rms_preservation'] = rms_correlation.item()

        # 2. 주파수 도메인 특성
        ref_sample = reference_signals[0].cpu().numpy()
        gen_sample = generated_signals[0].cpu().numpy()

        freqs_ref, psd_ref = welch(ref_sample, nperseg=1024)
        freqs_gen, psd_gen = welch(gen_sample, nperseg=1024)

        # 주요 주파수 peak 비교
        ref_peak_idx = np.argmax(psd_ref)
        gen_peak_idx = np.argmax(psd_gen)

        peak_freq_diff = abs(freqs_ref[ref_peak_idx] - freqs_gen[gen_peak_idx])
        results['peak_frequency_preservation'] = 1.0 - min(peak_freq_diff / freqs_ref[ref_peak_idx], 1.0)

        # 3. 통계적 모멘트 보존
        ref_mean = reference_signals.mean().cpu()
        ref_std = reference_signals.std().cpu()
        gen_mean = generated_signals.mean().cpu()
        gen_std = generated_signals.std().cpu()

        mean_preservation = 1.0 - abs(ref_mean - gen_mean) / abs(ref_mean)
        std_preservation = 1.0 - abs(ref_std - gen_std) / ref_std

        results['mean_preservation'] = mean_preservation.item()
        results['std_preservation'] = std_preservation.item()

        # 종합 점수
        overall_score = np.mean([
            results['rms_preservation'],
            results['peak_frequency_preservation'],
            results['mean_preservation'],
            results['std_preservation']
        ])
        results['overall_preservation'] = overall_score

        print(f"      - RMS preservation: {results['rms_preservation']:.3f}")
        print(f"      - Peak freq preservation: {results['peak_frequency_preservation']:.3f}")
        print(f"      - Statistical preservation: {results['mean_preservation']:.3f}, {results['std_preservation']:.3f}")
        print(f"      - Overall preservation: {overall_score:.3f}")

        return results

class IndustrialRobustnessValidator:
    """
    전문가 요구: Industrial validation
    실제 산업 환경의 노이즈와 변동성에서 robust한지 검증
    """

    def __init__(self):
        print("🏭 Industrial Robustness Validator initialized")

    def test_noise_robustness(self, continuous_generator, few_shot_domains, noise_levels=[0.1, 0.2, 0.3]):
        """
        다양한 노이즈 레벨에서 robust성 테스트
        """
        print("   📊 Testing noise robustness...")

        results = {}

        for noise_level in noise_levels:
            print(f"      Testing noise level: {noise_level}")

            # 노이즈 추가 - CPU에서 수행
            noisy_domains = []
            for domain in few_shot_domains:
                domain_cpu = domain.cpu()
                noise = noise_level * torch.randn_like(domain_cpu)
                noisy_domain = domain_cpu + noise
                noisy_domains.append(noisy_domain)

            # 생성 품질 테스트
            try:
                generated = continuous_generator.generate_continuous_domains(
                    [50, 100, 200, 250], noisy_domains,
                    [{'load': 25}, {'load': 150}, {'load': 270}]
                )

                # 생성 성공 여부
                success = len(generated) > 0 and all(not torch.isnan(g).any() for g in generated)
                results[f'noise_{noise_level}'] = success

            except Exception as e:
                print(f"         ❌ Failed at noise {noise_level}: {str(e)}")
                results[f'noise_{noise_level}'] = False

        robustness_score = sum(results.values()) / len(results)
        print(f"      Overall robustness: {robustness_score:.3f}")

        return results, robustness_score

class PerformanceComparator:
    """
    전문가 요구: Performance proof
    Continuous vs Discrete 방법 직접 비교
    """

    def __init__(self):
        print("⚡ Performance Comparator initialized")

    def compare_continuous_vs_discrete(self, few_shot_domains, domain_info, test_data):
        """
        Continuous generation vs Discrete interpolation 성능 비교
        """
        print("\n🥊 CONTINUOUS vs DISCRETE Comparison")
        print("-" * 50)

        results = {}

        # 1. Continuous Generation
        print("🌊 Testing CONTINUOUS generation...")
        continuous_start = time.time()

        continuous_generator = ContinuousDomainGenerator()
        continuous_generator.learn_continuous_manifold(few_shot_domains, domain_info)

        continuous_generated = continuous_generator.generate_continuous_domains(
            [50, 100, 200, 250], few_shot_domains, domain_info
        )

        continuous_time = time.time() - continuous_start

        # 2. Discrete Interpolation (기존 방법)
        print("📐 Testing DISCRETE interpolation...")
        discrete_start = time.time()

        from direct_signal_ot import DirectSignalOT
        ot_interpolator = DirectSignalOT(reg=0.1, downsample_dim=256)

        discrete_generated = []
        target_loads = [50, 100, 200, 250]
        loads = [25, 150, 270]

        for target_load in target_loads:
            # 간단한 선형 보간
            if target_load <= loads[1]:
                alpha = (target_load - loads[0]) / (loads[1] - loads[0])
                generated = ot_interpolator.interpolate_signals(
                    few_shot_domains[0], few_shot_domains[1], alpha
                )
            else:
                alpha = (target_load - loads[1]) / (loads[2] - loads[1])
                generated = ot_interpolator.interpolate_signals(
                    few_shot_domains[1], few_shot_domains[2], alpha
                )
            discrete_generated.append(generated)

        discrete_time = time.time() - discrete_start

        # 3. 성능 비교
        print("\n📊 Performance comparison...")

        # Generation time
        results['continuous_time'] = continuous_time
        results['discrete_time'] = discrete_time

        print(f"   Generation time:")
        print(f"      Continuous: {continuous_time:.2f}s")
        print(f"      Discrete: {discrete_time:.2f}s")

        # Signal quality (validator 사용)
        validator = EnhancedSignalValidator()

        # 첫 번째 few-shot domain을 reference로 사용
        ref_domain = few_shot_domains[0]

        continuous_quality = validator.validate_fault_signatures(
            continuous_generated[0], ref_domain
        )

        discrete_quality = validator.validate_fault_signatures(
            discrete_generated[0], ref_domain
        )

        results['continuous_quality'] = continuous_quality['overall_preservation']
        results['discrete_quality'] = discrete_quality['overall_preservation']

        print(f"   Signal preservation quality:")
        print(f"      Continuous: {continuous_quality['overall_preservation']:.3f}")
        print(f"      Discrete: {discrete_quality['overall_preservation']:.3f}")

        # 4. 분류 성능 테스트
        print(f"\n🎯 Classification performance test...")

        trainer = ConGenTrainer(device='cuda' if torch.cuda.is_available() else 'cpu')

        # Continuous model
        continuous_accuracy = self.test_classification_performance(
            trainer, few_shot_domains, continuous_generated, test_data, "Continuous"
        )

        # Discrete model
        discrete_accuracy = self.test_classification_performance(
            trainer, few_shot_domains, discrete_generated, test_data, "Discrete"
        )

        results['continuous_accuracy'] = continuous_accuracy
        results['discrete_accuracy'] = discrete_accuracy

        # 최종 비교
        print(f"\n🏆 FINAL COMPARISON:")
        print(f"   📊 Accuracy:")
        print(f"      Continuous: {continuous_accuracy:.3f} ({continuous_accuracy*100:.1f}%)")
        print(f"      Discrete:   {discrete_accuracy:.3f} ({discrete_accuracy*100:.1f}%)")
        print(f"   📈 Improvement: {continuous_accuracy - discrete_accuracy:.3f} ({(continuous_accuracy - discrete_accuracy)*100:.1f}%)")

        if continuous_accuracy > discrete_accuracy:
            print(f"   ✅ Continuous generation WINS!")
        elif discrete_accuracy > continuous_accuracy:
            print(f"   ⚠️ Discrete interpolation performs better")
        else:
            print(f"   ➖ Tie")

        results['improvement'] = continuous_accuracy - discrete_accuracy
        results['winner'] = 'continuous' if continuous_accuracy > discrete_accuracy else 'discrete'

        return results

    def test_classification_performance(self, trainer, few_shot_domains, generated_domains, test_data, method_name):
        """
        분류 성능 테스트
        """
        # 훈련 데이터 준비
        enhanced_domains = few_shot_domains + generated_domains

        # Labels 생성
        all_signals = []
        all_labels = []

        for domain in enhanced_domains:
            # Ensure all data is on CPU for consistency
            domain = domain.cpu()
            n_signals = domain.shape[0]
            for fault_type in range(4):
                n_fault_samples = n_signals // 4
                fault_signals = domain[fault_type*n_fault_samples:(fault_type+1)*n_fault_samples]
                all_signals.append(fault_signals)
                all_labels.extend([fault_type] * len(fault_signals))

        enhanced_signals = torch.cat(all_signals, dim=0)
        enhanced_labels = torch.tensor(all_labels)
        enhanced_data = (enhanced_signals.unsqueeze(1), enhanced_labels[:enhanced_signals.shape[0]])

        # 빠른 훈련
        model, _ = trainer.train_model(enhanced_data, method_name, epochs=20, lr=0.001)

        # 평가
        results = trainer.evaluate_model(model, test_data, method_name)

        return results['accuracy']

def run_full_validation_experiment():
    """
    전체 검증 실험 실행
    """
    print("🚀 FULL VALIDATION ConGen Experiment")
    print("전문가 요구사항 해결 + 실제 성능 검증")
    print("=" * 70)

    # 1. 데이터 준비
    print("\n📂 Step 1: Data preparation")
    loader = RealisticMFPTLoader(noise_level=0.15)  # 적당한 현실적 노이즈

    few_shot_domains, domain_info = loader.get_few_shot_data(samples_per_domain=200)
    test_data_list, test_info = loader.get_test_data(samples_per_domain=150)

    # Test data 준비
    test_signals = torch.cat(test_data_list, dim=0)
    test_labels = []
    for test_domain in test_data_list:
        n_signals = test_domain.shape[0]
        for fault_type in range(4):
            fault_labels = [fault_type] * (n_signals // 4)
            test_labels.extend(fault_labels)
        remaining = n_signals % 4
        for j in range(remaining):
            test_labels.append(j)
    test_data = (test_signals.unsqueeze(1), torch.tensor(test_labels[:test_signals.shape[0]]))

    print(f"✅ Data loaded: {len(few_shot_domains)} few-shot domains, {test_signals.shape[0]} test samples")

    # 2. Signal Validation
    print(f"\n🔍 Step 2: Signal Validation Test")

    # Quick continuous generation for testing
    continuous_generator = ContinuousDomainGenerator()
    continuous_generator.learn_continuous_manifold(few_shot_domains, domain_info)
    test_generated = continuous_generator.generate_continuous_domains([100], few_shot_domains, domain_info)

    validator = EnhancedSignalValidator()
    signal_validation_results = validator.validate_fault_signatures(test_generated[0], few_shot_domains[1])

    # 3. Industrial Robustness
    print(f"\n🏭 Step 3: Industrial Robustness Test")
    robustness_validator = IndustrialRobustnessValidator()
    robustness_results, robustness_score = robustness_validator.test_noise_robustness(
        continuous_generator, few_shot_domains
    )

    # 4. Performance Comparison
    print(f"\n⚡ Step 4: Performance Comparison")
    comparator = PerformanceComparator()
    performance_results = comparator.compare_continuous_vs_discrete(
        few_shot_domains, domain_info, test_data
    )

    # 5. 최종 평가
    print(f"\n🏆 FINAL VALIDATION RESULTS")
    print("=" * 50)

    print(f"📊 Signal Preservation:")
    print(f"   Overall preservation score: {signal_validation_results['overall_preservation']:.3f}")
    print(f"   {'✅ PASS' if signal_validation_results['overall_preservation'] > 0.7 else '❌ FAIL'} (threshold: 0.7)")

    print(f"\n🏭 Industrial Robustness:")
    print(f"   Noise robustness score: {robustness_score:.3f}")
    print(f"   {'✅ PASS' if robustness_score > 0.6 else '❌ FAIL'} (threshold: 0.6)")

    print(f"\n⚡ Performance Comparison:")
    print(f"   Continuous accuracy: {performance_results['continuous_accuracy']:.3f}")
    print(f"   Discrete accuracy: {performance_results['discrete_accuracy']:.3f}")
    print(f"   Improvement: {performance_results['improvement']:.3f}")
    print(f"   Winner: {performance_results['winner'].upper()}")

    # 전체 성공 여부
    success_criteria = [
        signal_validation_results['overall_preservation'] > 0.7,
        robustness_score > 0.6,
        performance_results['improvement'] > 0
    ]

    overall_success = all(success_criteria)

    print(f"\n🎯 OVERALL VALIDATION:")
    print(f"   Signal preservation: {'✅' if success_criteria[0] else '❌'}")
    print(f"   Industrial robustness: {'✅' if success_criteria[1] else '❌'}")
    print(f"   Performance improvement: {'✅' if success_criteria[2] else '❌'}")
    print(f"   ")
    print(f"   🏆 FINAL VERDICT: {'✅ SUCCESS' if overall_success else '❌ NEEDS WORK'}")

    return {
        'overall_success': overall_success,
        'signal_validation': signal_validation_results,
        'robustness_score': robustness_score,
        'performance_comparison': performance_results
    }

if __name__ == "__main__":
    results = run_full_validation_experiment()
    print(f"\n📋 Full validation complete!")
    print(f"Success: {results['overall_success']}")