"""
CORRECT ConGen Implementation
원래 계획대로: Few=3 → Target 조건 생성 → Unseen 도메인 검증

올바른 시나리오:
1. Few-shot: [25, 150, 270] lbs
2. Generated targets: [50, 100, 200, 250] lbs
3. Training: Few + Generated
4. Test: Unseen [0, 300] lbs
"""

import torch
import numpy as np
import time
from direct_signal_ot import DirectSignalOT
from realistic_test import RealisticMFPTLoader
from fault_classifier import ConGenTrainer

class CorrectConGenPipeline:
    """
    올바른 ConGen 파이프라인
    """

    def __init__(self):
        self.few_shot_loads = [25, 150, 270]      # 기준점 3개
        self.target_loads = [50, 100, 200, 250]   # 생성할 4개 조건
        self.unseen_loads = [0, 300]              # 검증용 2개

        print("🎯 CORRECT ConGen Pipeline")
        print(f"   Few-shot: {self.few_shot_loads}")
        print(f"   Target generation: {self.target_loads}")
        print(f"   Unseen test: {self.unseen_loads}")

    def interpolate_to_target_load(self, few_shot_domains, domain_info, target_load):
        """
        특정 target load 조건의 도메인 생성

        Args:
            few_shot_domains: [domain_25, domain_150, domain_270]
            domain_info: metadata
            target_load: 생성할 부하 조건 (e.g., 50)

        Returns:
            generated_domain: target_load에 해당하는 신호들
        """
        loads = [info['load'] for info in domain_info]  # [25, 150, 270]

        print(f"   Generating {target_load} lbs from {loads}")

        # Find closest neighbors
        if target_load < loads[0]:  # 25 이하 -> extrapolation
            # Use 25, 150 and extrapolate backwards
            alpha = (target_load - loads[0]) / (loads[1] - loads[0])  # negative
            domain_A, domain_B = few_shot_domains[0], few_shot_domains[1]

        elif target_load > loads[-1]:  # 270 이상 -> extrapolation
            # Use 150, 270 and extrapolate forwards
            alpha = (target_load - loads[1]) / (loads[2] - loads[1])  # > 1
            domain_A, domain_B = few_shot_domains[1], few_shot_domains[2]

        else:  # 중간 -> interpolation
            # Find surrounding domains
            for i in range(len(loads) - 1):
                if loads[i] <= target_load <= loads[i+1]:
                    alpha = (target_load - loads[i]) / (loads[i+1] - loads[i])
                    domain_A, domain_B = few_shot_domains[i], few_shot_domains[i+1]
                    break

        print(f"      Using loads {domain_A.shape} ↔ {domain_B.shape}, α={alpha:.3f}")

        # OT interpolation
        ot_interpolator = DirectSignalOT(reg=0.1, downsample_dim=256)
        generated_domain = ot_interpolator.interpolate_signals(domain_A, domain_B, alpha)

        print(f"      ✅ Generated {generated_domain.shape} for {target_load} lbs")
        return generated_domain

    def generate_all_targets(self, few_shot_domains, domain_info):
        """
        모든 target 조건들 생성
        """
        print(f"\n🏭 Generating target domains...")

        generated_domains = []
        generated_info = []

        for target_load in self.target_loads:
            generated_domain = self.interpolate_to_target_load(
                few_shot_domains, domain_info, target_load
            )

            generated_domains.append(generated_domain)
            generated_info.append({
                'load': target_load,
                'n_signals': generated_domain.shape[0],
                'generated_from': 'OT_interpolation'
            })

        print(f"✅ Generated {len(generated_domains)} target domains:")
        for info in generated_info:
            print(f"   {info['load']} lbs: {info['n_signals']} signals")

        return generated_domains, generated_info

    def run_correct_experiment(self):
        """
        올바른 ConGen 실험 실행
        """
        print("\n🚀 CORRECT ConGen Experiment")
        print("=" * 60)

        # Step 1: 데이터 로딩
        print("\n📂 Step 1: Loading MFPT data")
        loader = RealisticMFPTLoader(noise_level=0.2)  # 적당한 노이즈

        # Few-shot 데이터 (기준점)
        few_shot_domains, domain_info = loader.get_few_shot_data(samples_per_domain=200)

        # Unseen 테스트 데이터
        test_data_list, test_info = loader.get_test_data(samples_per_domain=150)

        print(f"✅ Few-shot domains loaded: {[info['load'] for info in domain_info]} lbs")
        print(f"✅ Unseen test domains: {[info['load'] for info in test_info]} lbs")

        # Step 2: Target 도메인 생성
        print(f"\n🎯 Step 2: Target domain generation")
        start_time = time.time()

        generated_domains, generated_info = self.generate_all_targets(
            few_shot_domains, domain_info
        )

        generation_time = time.time() - start_time
        print(f"✅ Target generation completed in {generation_time:.2f}s")

        # Step 3: Training data 준비
        print(f"\n🎓 Step 3: Training setup")

        # Baseline: Few-shot만
        baseline_domains = few_shot_domains
        baseline_info = domain_info

        # Enhanced: Few-shot + Generated targets
        enhanced_domains = few_shot_domains + generated_domains
        enhanced_info = domain_info + generated_info

        print(f"📊 Training data summary:")
        print(f"   Baseline: {len(baseline_domains)} domains ({sum(d.shape[0] for d in baseline_domains)} signals)")
        print(f"   Enhanced: {len(enhanced_domains)} domains ({sum(d.shape[0] for d in enhanced_domains)} signals)")

        # Step 4: 모델 훈련
        print(f"\n🥊 Step 4: Model training and comparison")

        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        trainer = ConGenTrainer(device=device)

        # Test data 준비
        test_signals = torch.cat(test_data_list, dim=0)
        test_labels = []
        for test_domain in test_data_list:
            n_signals = test_domain.shape[0]
            domain_labels = []
            for fault_type in range(4):
                fault_labels = [fault_type] * (n_signals // 4)
                domain_labels.extend(fault_labels)
            remaining = n_signals % 4
            for j in range(remaining):
                domain_labels.append(j)
            test_labels.extend(domain_labels[:n_signals])

        test_data = (test_signals.unsqueeze(1), torch.tensor(test_labels))

        print(f"🎯 Test data: {test_signals.shape[0]} samples from unseen loads {self.unseen_loads}")

        # Training 및 비교
        comparison_results = trainer.compare_baseline_vs_enhanced(
            few_shot_domains=baseline_domains,
            domain_info=baseline_info,
            generated_domains=generated_domains,
            test_data=test_data
        )

        # Step 5: 결과 분석
        print(f"\n📊 Step 5: CORRECT ConGen Results")
        print("=" * 50)

        baseline_acc = comparison_results['baseline_accuracy']
        enhanced_acc = comparison_results['enhanced_accuracy']
        improvement = comparison_results['absolute_improvement']

        print(f"🎯 CORRECT SCENARIO RESULTS:")
        print(f"   📋 Training data:")
        print(f"      - Baseline: Few-shot {self.few_shot_loads} lbs")
        print(f"      - Enhanced: Few-shot + Generated {self.target_loads} lbs")
        print(f"   🎯 Test data: Unseen {self.unseen_loads} lbs")
        print(f"")
        print(f"   📊 Baseline accuracy:  {baseline_acc:.3f} ({baseline_acc*100:.1f}%)")
        print(f"   🚀 Enhanced accuracy:  {enhanced_acc:.3f} ({enhanced_acc*100:.1f}%)")
        print(f"   📈 Improvement:        +{improvement:.3f} (+{improvement*100:.1f}%)")

        # 성공 판정
        success = improvement >= 0.03  # 3% 이상 개선

        if success:
            print(f"   ✅ CONGEN SUCCESS! Significant improvement on unseen domains")
            status = "SUCCESS"
        elif improvement > 0:
            print(f"   ⚠️ Partial success: Shows positive trend")
            status = "PARTIAL"
        else:
            print(f"   ❌ No improvement: Method needs refinement")
            status = "FAILED"

        # 상세 분석
        print(f"\n🔍 Detailed Analysis:")
        print(f"   🎯 Domain generation:")
        print(f"      - Target loads: {self.target_loads}")
        print(f"      - Generation time: {generation_time:.2f}s")
        print(f"      - Success rate: {len(generated_domains)}/{len(self.target_loads)} (100%)")

        print(f"   📊 Generalization test:")
        print(f"      - Few-shot loads: {self.few_shot_loads}")
        print(f"      - Unseen loads: {self.unseen_loads}")
        print(f"      - Domain gap: {min(self.unseen_loads)} to {max(self.unseen_loads)} lbs")

        results = {
            'status': status,
            'baseline_accuracy': baseline_acc,
            'enhanced_accuracy': enhanced_acc,
            'improvement': improvement,
            'few_shot_loads': self.few_shot_loads,
            'target_loads': self.target_loads,
            'unseen_loads': self.unseen_loads,
            'generation_time': generation_time,
            'comparison_results': comparison_results
        }

        return results


def main():
    """
    올바른 ConGen 실험 실행
    """
    print("🎯 CORRECT ConGen Implementation")
    print("=" * 60)
    print("올바른 시나리오:")
    print("1. Few=3 기준점 [25, 150, 270] lbs")
    print("2. Target 생성 [50, 100, 200, 250] lbs")
    print("3. Enhanced 학습 (Few + Generated)")
    print("4. Unseen 검증 [0, 300] lbs")

    pipeline = CorrectConGenPipeline()
    results = pipeline.run_correct_experiment()

    print(f"\n🏆 FINAL CONGEN VERDICT:")
    print("=" * 50)

    if results['status'] == 'SUCCESS':
        print(f"🎉 ConGen methodology VALIDATED! 🎉")
        print(f"   ✅ Generated meaningful intermediate domains")
        print(f"   ✅ Improved generalization to unseen conditions")
        print(f"   ✅ Ready for other datasets (KAIST2023, Torino, HAI_motor)")

    elif results['status'] == 'PARTIAL':
        print(f"⚠️ ConGen shows promise but needs refinement")
        print(f"   ✅ Domain generation works")
        print(f"   🔧 Performance gain could be stronger")

    else:
        print(f"❌ ConGen needs significant improvement")
        print(f"   ✅ Technical implementation works")
        print(f"   🔧 No performance benefit demonstrated")

    return results

if __name__ == "__main__":
    results = main()
    print(f"\n📋 Experiment complete. Status: {results['status']}")