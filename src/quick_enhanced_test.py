"""
Quick Enhanced Test - 빠른 검증
복잡한 enhanced 방법 대신 핵심 개선사항만 적용해서 빠르게 테스트
"""

import torch
import torch.nn as nn
import numpy as np
import time
from realistic_test import RealisticMFPTLoader
from fault_classifier import ConGenTrainer

class QuickEnhancedGenerator:
    """
    빠른 enhanced generation - 핵심 개선사항만
    """

    def __init__(self):
        print("⚡ Quick Enhanced Generator initialized")

    def enhanced_interpolation(self, domain_A, domain_B, alpha, fault_aware=True):
        """
        Enhanced interpolation with fault awareness
        """
        print(f"🔄 Enhanced interpolation α={alpha:.3f}")

        # Basic optimal transport
        from direct_signal_ot import DirectSignalOT
        ot_interpolator = DirectSignalOT(reg=0.05, downsample_dim=512)  # Better parameters

        # Get basic interpolation
        basic_result = ot_interpolator.interpolate_signals(domain_A, domain_B, alpha)

        if not fault_aware:
            return basic_result

        # Enhanced fault-aware processing
        n_samples = basic_result.shape[0]
        enhanced_signals = []

        for i in range(n_samples):
            signal = basic_result[i]

            # Fault-specific enhancement based on position
            fault_type = i % 4

            if fault_type == 0:  # Normal - preserve smoothness
                enhanced_signal = signal
            elif fault_type == 1:  # Inner - enhance periodic patterns
                # Add slight frequency emphasis
                enhanced_signal = signal + 0.02 * torch.sin(torch.linspace(0, 20*np.pi, len(signal)))
            elif fault_type == 2:  # Ball - enhance impulse patterns
                # Add slight impulse enhancement
                impulse_positions = torch.linspace(0, len(signal)-1, 10).long()
                enhanced_signal = signal.clone()
                enhanced_signal[impulse_positions] *= 1.05
            else:  # Outer - enhance amplitude modulation
                # Add slight amplitude modulation
                modulation = 1 + 0.03 * torch.sin(torch.linspace(0, 4*np.pi, len(signal)))
                enhanced_signal = signal * modulation

            # Ensure signal quality preservation
            # Match RMS with original
            original_rms = torch.sqrt(torch.mean(signal**2))
            enhanced_rms = torch.sqrt(torch.mean(enhanced_signal**2))
            if enhanced_rms > 0:
                enhanced_signal = enhanced_signal * (original_rms / enhanced_rms)

            enhanced_signals.append(enhanced_signal)

        enhanced_result = torch.stack(enhanced_signals)
        print(f"   ✅ Enhanced interpolation complete: {enhanced_result.shape}")

        return enhanced_result

    def generate_enhanced_domains(self, few_shot_domains, domain_info, target_loads):
        """
        Generate domains with quick enhancements
        """
        print(f"\n🎯 Generating {len(target_loads)} enhanced domains...")

        loads = [info['load'] for info in domain_info]
        generated_domains = []

        for target_load in target_loads:
            print(f"   Generating {target_load} lbs...")

            # Find best interpolation pair
            if target_load < loads[0]:  # Extrapolate from first pair
                alpha = (target_load - loads[0]) / (loads[1] - loads[0])
                domain_A, domain_B = few_shot_domains[0], few_shot_domains[1]
            elif target_load > loads[-1]:  # Extrapolate from last pair
                alpha = (target_load - loads[1]) / (loads[2] - loads[1])
                domain_A, domain_B = few_shot_domains[1], few_shot_domains[2]
            else:  # Interpolate
                for i in range(len(loads) - 1):
                    if loads[i] <= target_load <= loads[i+1]:
                        alpha = (target_load - loads[i]) / (loads[i+1] - loads[i])
                        domain_A, domain_B = few_shot_domains[i], few_shot_domains[i+1]
                        break

            # Enhanced interpolation
            generated_domain = self.enhanced_interpolation(domain_A, domain_B, alpha, fault_aware=True)
            generated_domains.append(generated_domain)

            print(f"     ✅ Generated {target_load} lbs: {generated_domain.shape}")

        print(f"✅ {len(generated_domains)} enhanced domains generated")
        return generated_domains

def quick_enhanced_validation():
    """
    Quick validation test
    """
    print("⚡ QUICK Enhanced ConGen Test")
    print("Target: Improve upon baseline with quick enhancements")
    print("=" * 60)

    # Step 1: Data loading
    print("\n📂 Data Loading")
    loader = RealisticMFPTLoader(noise_level=0.1)

    few_shot_domains, domain_info = loader.get_few_shot_data(samples_per_domain=200)
    test_data_list, test_info = loader.get_test_data(samples_per_domain=150)

    print(f"✅ Data loaded: {len(few_shot_domains)} few-shot, {len(test_data_list)} test domains")

    # Step 2: Quick enhanced generation
    print(f"\n⚡ Quick Enhanced Generation")
    generator = QuickEnhancedGenerator()

    start_time = time.time()
    target_loads = [50, 100, 200, 250]
    enhanced_domains = generator.generate_enhanced_domains(few_shot_domains, domain_info, target_loads)
    generation_time = time.time() - start_time

    print(f"✅ Generation completed in {generation_time:.2f}s")

    # Step 3: Performance comparison
    print(f"\n🎯 Performance Comparison")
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

    print(f"Test data: {test_signals.shape[0]} samples")

    # Compare baseline vs enhanced
    print(f"\n🥊 Baseline vs Quick Enhanced")

    # Baseline
    baseline_results = trainer.compare_baseline_vs_enhanced(
        few_shot_domains=few_shot_domains,
        domain_info=domain_info,
        generated_domains=[],
        test_data=test_data
    )
    baseline_accuracy = baseline_results['baseline_accuracy']

    # Enhanced
    enhanced_results = trainer.compare_baseline_vs_enhanced(
        few_shot_domains=few_shot_domains,
        domain_info=domain_info,
        generated_domains=enhanced_domains,
        test_data=test_data
    )
    enhanced_accuracy = enhanced_results['enhanced_accuracy']

    # Results
    improvement = enhanced_accuracy - baseline_accuracy

    print(f"\n📊 QUICK ENHANCED RESULTS:")
    print(f"   Baseline:     {baseline_accuracy:.3f} ({baseline_accuracy*100:.1f}%)")
    print(f"   Enhanced:     {enhanced_accuracy:.3f} ({enhanced_accuracy*100:.1f}%)")
    print(f"   Improvement:  +{improvement:.3f} (+{improvement*100:.1f}%)")
    print(f"   Generation:   {generation_time:.2f}s")

    # Success evaluation
    if enhanced_accuracy >= 0.95:
        print(f"\n🎉 EXCELLENT! ~100% accuracy achieved!")
        status = "SUCCESS"
    elif enhanced_accuracy >= 0.85:
        print(f"\n🚀 Very good! High accuracy achieved")
        status = "VERY_GOOD"
    elif improvement >= 0.1:
        print(f"\n✅ Good improvement! Method is working")
        status = "GOOD"
    elif improvement > 0:
        print(f"\n⚠️ Small improvement. Need more work")
        status = "PARTIAL"
    else:
        print(f"\n❌ No improvement. Method needs refinement")
        status = "NEEDS_WORK"

    results = {
        'status': status,
        'baseline_accuracy': baseline_accuracy,
        'enhanced_accuracy': enhanced_accuracy,
        'improvement': improvement,
        'generation_time': generation_time
    }

    return results

if __name__ == "__main__":
    print("⚡ Running Quick Enhanced Test...")
    results = quick_enhanced_validation()
    print(f"\n📋 Quick test complete! Status: {results['status']}")