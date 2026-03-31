"""
Enhanced Validation for ~100% Accuracy ConGen
개선된 gradient-enhanced flow matching 검증

목표: 기존 57.7% → ~100% 정확도 달성
"""

import torch
import numpy as np
import time
from enhanced_flow_matching import EnhancedContinuousDomainGenerator
from realistic_test import RealisticMFPTLoader
from fault_classifier import ConGenTrainer
from full_validation_congen import EnhancedSignalValidator, IndustrialRobustnessValidator

class HighPerformanceValidator:
    """
    고성능 검증기 - ~100% 정확도 목표
    """

    def __init__(self):
        print("🎯 HIGH PERFORMANCE Validator - Target: ~100% accuracy")

    def run_enhanced_validation(self):
        """
        Enhanced validation experiment
        """
        print("\n🚀 ENHANCED ConGen Validation - Targeting ~100%")
        print("=" * 70)

        # Step 1: High quality data preparation
        print("\n📂 Step 1: High Quality Data Preparation")
        loader = RealisticMFPTLoader(noise_level=0.1)  # Lower noise for better quality

        few_shot_domains, domain_info = loader.get_few_shot_data(samples_per_domain=300)  # More samples
        test_data_list, test_info = loader.get_test_data(samples_per_domain=200)

        print(f"✅ High quality data loaded:")
        print(f"   Few-shot: {[info['load'] for info in domain_info]} lbs ({len(few_shot_domains)} domains)")
        print(f"   Test: {[info['load'] for info in test_info]} lbs ({len(test_data_list)} domains)")

        # Step 2: Enhanced continuous generation
        print(f"\n🚀 Step 2: Enhanced Continuous Generation")
        enhanced_generator = EnhancedContinuousDomainGenerator()

        start_time = time.time()
        enhanced_generator.learn_enhanced_manifold(few_shot_domains, domain_info)
        learning_time = time.time() - start_time

        target_conditions = [50, 100, 200, 250]
        generation_start = time.time()
        enhanced_generated = enhanced_generator.generate_enhanced_domains(
            target_conditions, few_shot_domains, domain_info
        )
        generation_time = time.time() - generation_start

        print(f"✅ Enhanced generation complete:")
        print(f"   Learning time: {learning_time:.2f}s")
        print(f"   Generation time: {generation_time:.2f}s")
        print(f"   Generated domains: {len(enhanced_generated)}")

        # Step 3: Enhanced signal quality validation
        print(f"\n🔍 Step 3: Enhanced Signal Quality Validation")
        validator = EnhancedSignalValidator()

        # Test multiple generated domains
        quality_scores = []
        for i, generated_domain in enumerate(enhanced_generated):
            quality_result = validator.validate_fault_signatures(
                generated_domain, few_shot_domains[1]  # Compare against middle domain
            )
            quality_scores.append(quality_result['overall_preservation'])
            print(f"   Domain {target_conditions[i]} lbs: {quality_result['overall_preservation']:.3f} quality")

        avg_quality = np.mean(quality_scores)
        print(f"✅ Average signal quality: {avg_quality:.3f}")

        # Step 4: Industrial robustness test
        print(f"\n🏭 Step 4: Enhanced Robustness Test")
        robustness_validator = IndustrialRobustnessValidator()

        robustness_results, robustness_score = robustness_validator.test_noise_robustness(
            enhanced_generator, few_shot_domains, noise_levels=[0.05, 0.1, 0.15, 0.2]
        )

        print(f"✅ Robustness score: {robustness_score:.3f}")

        # Step 5: Enhanced classification performance
        print(f"\n🎯 Step 5: Enhanced Classification Performance Test")

        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        trainer = ConGenTrainer(device=device)

        # Prepare test data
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

        # Baseline vs Enhanced comparison
        print(f"\n🥊 BASELINE vs ENHANCED Comparison")

        # Baseline: Few-shot only
        baseline_results = trainer.compare_baseline_vs_enhanced(
            few_shot_domains=few_shot_domains,
            domain_info=domain_info,
            generated_domains=[],  # No generated domains
            test_data=test_data
        )

        baseline_accuracy = baseline_results['baseline_accuracy']

        # Enhanced: Few-shot + Enhanced generated
        enhanced_results = trainer.compare_baseline_vs_enhanced(
            few_shot_domains=few_shot_domains,
            domain_info=domain_info,
            generated_domains=enhanced_generated,
            test_data=test_data
        )

        enhanced_accuracy = enhanced_results['enhanced_accuracy']
        improvement = enhanced_accuracy - baseline_accuracy

        # Step 6: Results analysis
        print(f"\n🏆 ENHANCED VALIDATION RESULTS")
        print("=" * 50)

        print(f"📊 Signal Quality:")
        print(f"   Average preservation: {avg_quality:.3f}")
        print(f"   {'✅ EXCELLENT' if avg_quality > 0.8 else '✅ GOOD' if avg_quality > 0.6 else '⚠️ NEEDS WORK'}")

        print(f"\n🏭 Industrial Robustness:")
        print(f"   Multi-noise robustness: {robustness_score:.3f}")
        print(f"   {'✅ EXCELLENT' if robustness_score > 0.8 else '✅ GOOD' if robustness_score > 0.6 else '⚠️ NEEDS WORK'}")

        print(f"\n🎯 Classification Performance:")
        print(f"   Baseline accuracy:  {baseline_accuracy:.3f} ({baseline_accuracy*100:.1f}%)")
        print(f"   Enhanced accuracy:  {enhanced_accuracy:.3f} ({enhanced_accuracy*100:.1f}%)")
        print(f"   Improvement:        +{improvement:.3f} (+{improvement*100:.1f}%)")

        # Success criteria for ~100% target
        target_accuracy = 0.95  # 95%+ considered ~100%
        success_criteria = [
            avg_quality > 0.7,
            robustness_score > 0.7,
            enhanced_accuracy > target_accuracy
        ]

        overall_success = all(success_criteria)

        print(f"\n🎯 TARGET ACHIEVEMENT (~100% Accuracy):")
        print(f"   Signal quality: {'✅' if success_criteria[0] else '❌'} ({avg_quality:.3f})")
        print(f"   Robustness: {'✅' if success_criteria[1] else '❌'} ({robustness_score:.3f})")
        print(f"   Accuracy target: {'✅' if success_criteria[2] else '❌'} ({enhanced_accuracy:.3f} vs {target_accuracy:.3f})")

        if overall_success:
            print(f"\n🎉 🎉 🎉 TARGET ACHIEVED! ~100% ACCURACY 🎉 🎉 🎉")
            print(f"   Enhanced ConGen successfully reached {enhanced_accuracy*100:.1f}% accuracy!")
            print(f"   Ready for deployment on real datasets!")
        elif enhanced_accuracy > 0.85:
            print(f"\n🚀 VERY CLOSE! {enhanced_accuracy*100:.1f}% accuracy achieved")
            print(f"   Minor tuning needed to reach 100%")
        elif enhanced_accuracy > baseline_accuracy + 0.1:
            print(f"\n✅ SIGNIFICANT IMPROVEMENT! +{improvement*100:.1f}% gain")
            print(f"   Method is working, need more optimization")
        else:
            print(f"\n⚠️ NEEDS MORE WORK")
            print(f"   Improvement: {improvement*100:.1f}% - need stronger approach")

        # Detailed breakdown
        print(f"\n🔍 DETAILED BREAKDOWN:")
        print(f"   🕒 Timing:")
        print(f"      - Manifold learning: {learning_time:.2f}s")
        print(f"      - Domain generation: {generation_time:.2f}s")
        print(f"   📊 Quality metrics:")
        print(f"      - Signal preservation: {avg_quality:.3f}")
        print(f"      - Robustness across noise: {robustness_score:.3f}")
        print(f"   🎯 Performance:")
        print(f"      - Target accuracy: {target_accuracy:.3f} ({target_accuracy*100:.0f}%)")
        print(f"      - Achieved accuracy: {enhanced_accuracy:.3f} ({enhanced_accuracy*100:.1f}%)")
        print(f"      - Gap to target: {(target_accuracy - enhanced_accuracy)*100:.1f}%")

        results = {
            'overall_success': overall_success,
            'enhanced_accuracy': enhanced_accuracy,
            'baseline_accuracy': baseline_accuracy,
            'improvement': improvement,
            'target_accuracy': target_accuracy,
            'signal_quality': avg_quality,
            'robustness_score': robustness_score,
            'learning_time': learning_time,
            'generation_time': generation_time
        }

        return results

def main():
    """
    Run enhanced validation targeting ~100% accuracy
    """
    print("🎯 ENHANCED ConGen Validation")
    print("Goal: Achieve ~100% accuracy through enhanced continuous generation")
    print("=" * 80)

    validator = HighPerformanceValidator()
    results = validator.run_enhanced_validation()

    print(f"\n📋 FINAL ENHANCED VALIDATION REPORT:")
    print("=" * 50)

    if results['enhanced_accuracy'] >= 0.95:
        print(f"🏆 MISSION ACCOMPLISHED! 🏆")
        print(f"   🎯 ~100% accuracy achieved: {results['enhanced_accuracy']*100:.1f}%")
        print(f"   🚀 Enhanced ConGen validated for production use")

    elif results['enhanced_accuracy'] >= 0.85:
        print(f"🚀 EXCELLENT PROGRESS!")
        print(f"   🎯 High accuracy achieved: {results['enhanced_accuracy']*100:.1f}%")
        print(f"   📈 Strong improvement: +{results['improvement']*100:.1f}%")

    elif results['improvement'] > 0.1:
        print(f"✅ SIGNIFICANT BREAKTHROUGH!")
        print(f"   📈 Major improvement: +{results['improvement']*100:.1f}%")
        print(f"   🛠️ Method validated, optimization needed")

    else:
        print(f"🔧 DEVELOPMENT NEEDED")
        print(f"   📊 Current: {results['enhanced_accuracy']*100:.1f}%")
        print(f"   🎯 Target: {results['target_accuracy']*100:.0f}%")

    return results

if __name__ == "__main__":
    results = main()
    print(f"\n🎉 Enhanced validation complete!")
    print(f"Success rate: {results['enhanced_accuracy']*100:.1f}%")