"""
Integrated Test: DirectSignalOT + MFPT Data
Day 1 Implementation - End-to-End Pipeline Test

Few=3 → Generated=17 전체 파이프라인 검증
"""

import torch
import numpy as np
import time

from direct_signal_ot import DirectSignalOT, RapidDomainGenerator
from data_loader import MFPTDataLoader

def end_to_end_pipeline_test():
    """
    Few=3 MFPT domains → Generated=17 domains 전체 파이프라인 테스트
    """
    print("🚀 ConGen End-to-End Pipeline Test")
    print("=" * 60)

    # Step 1: Data Loading
    print("\n📂 Step 1: Loading MFPT Data")
    loader = MFPTDataLoader(
        signal_length=0.1,
        sampling_rate=48828,
        samples_per_domain=200  # Smaller for testing
    )

    few_shot_domains, domain_info = loader.get_few_shot_data(use_synthetic=True)

    if few_shot_domains is None:
        print("❌ Data loading failed")
        return False

    print(f"✅ Loaded {len(few_shot_domains)} few-shot domains")

    # Step 2: OT Interpolator Setup
    print("\n🔧 Step 2: Setting up DirectSignalOT")
    ot_interpolator = DirectSignalOT(
        reg=0.05,  # 더 강한 regularization for stability
        max_iter=100,
        downsample_dim=128,  # Smaller for speed
        tol=1e-6
    )

    domain_generator = RapidDomainGenerator(ot_interpolator)

    # Step 3: Domain Generation
    print("\n🏭 Step 3: Generating Continuous Domains")
    start_time = time.time()

    try:
        generated_domains, generation_info = domain_generator.generate_from_few_shot(
            few_shot_domains
        )
        generation_time = time.time() - start_time

        print(f"✅ Generation completed in {generation_time:.2f}s")
        print(f"   - Generated: {len(generated_domains)} domains")
        print(f"   - Each domain shape: {generated_domains[0].shape}")

    except Exception as e:
        print(f"❌ Generation failed: {str(e)}")
        return False

    # Step 4: Quality Validation
    print("\n🔍 Step 4: Quick Quality Validation")

    # 4.1 Signal Statistics
    few_shot_stats = []
    for i, domain in enumerate(few_shot_domains):
        stats = {
            'mean': domain.mean().item(),
            'std': domain.std().item(),
            'min': domain.min().item(),
            'max': domain.max().item()
        }
        few_shot_stats.append(stats)
        print(f"   Few-shot {i+1} ({domain_info[i]['load']} lbs): μ={stats['mean']:.3f}, σ={stats['std']:.3f}")

    print("\n   Generated domains statistics:")
    generated_stats = []
    for i, domain in enumerate(generated_domains[:5]):  # 처음 5개만 표시
        stats = {
            'mean': domain.mean().item(),
            'std': domain.std().item(),
            'min': domain.min().item(),
            'max': domain.max().item()
        }
        generated_stats.append(stats)
        print(f"   Generated {i+1}: μ={stats['mean']:.3f}, σ={stats['std']:.3f}")

    # 4.2 Signal Range Validation
    few_shot_ranges = [(s['min'], s['max']) for s in few_shot_stats]
    generated_ranges = [(s['min'], s['max']) for s in generated_stats]

    print(f"\n   Signal range analysis:")
    print(f"   Few-shot range: [{min([r[0] for r in few_shot_ranges]):.3f}, {max([r[1] for r in few_shot_ranges]):.3f}]")
    print(f"   Generated range: [{min([r[0] for r in generated_ranges]):.3f}, {max([r[1] for r in generated_ranges]):.3f}]")

    # 4.3 Frequency Domain Check (간단)
    print(f"\n   Frequency domain validation:")

    # FFT on sample signals
    sample_original = few_shot_domains[1][0]  # 중간 도메인의 첫 신호
    sample_generated = generated_domains[8][0]  # 중간 생성 도메인의 첫 신호

    fft_original = torch.abs(torch.fft.fft(sample_original))[:1000]  # 처음 1000개 freq bins
    fft_generated = torch.abs(torch.fft.fft(sample_generated))[:1000]

    freq_correlation = torch.corrcoef(torch.stack([fft_original, fft_generated]))[0, 1]
    print(f"   Frequency correlation: {freq_correlation:.3f}")

    # Step 5: Performance Summary
    print(f"\n📊 Step 5: Performance Summary")
    print(f"   - Total generation time: {generation_time:.2f}s")
    print(f"   - Average per domain: {generation_time/len(generated_domains):.2f}s")
    print(f"   - Memory usage: ~{sum([d.numel() for d in generated_domains]) * 4 / 1024 / 1024:.1f} MB")

    # Step 6: Success Validation
    print(f"\n✅ Step 6: Pipeline Validation")

    success_checks = []

    # Check 1: All domains generated
    if len(generated_domains) == 17:
        print("   ✅ Generated exactly 17 domains")
        success_checks.append(True)
    else:
        print(f"   ❌ Expected 17 domains, got {len(generated_domains)}")
        success_checks.append(False)

    # Check 2: Shape consistency
    shapes_consistent = all(d.shape == generated_domains[0].shape for d in generated_domains)
    if shapes_consistent:
        print("   ✅ All domains have consistent shapes")
        success_checks.append(True)
    else:
        print("   ❌ Shape inconsistency detected")
        success_checks.append(False)

    # Check 3: Signal validity
    all_valid = all(not torch.isnan(d).any() and not torch.isinf(d).any() for d in generated_domains)
    if all_valid:
        print("   ✅ All signals are numerically valid")
        success_checks.append(True)
    else:
        print("   ❌ NaN/Inf detected in generated signals")
        success_checks.append(False)

    # Check 4: Reasonable signal characteristics
    if 0.1 <= freq_correlation <= 1.0:
        print(f"   ✅ Reasonable frequency correlation ({freq_correlation:.3f})")
        success_checks.append(True)
    else:
        print(f"   ❌ Poor frequency correlation ({freq_correlation:.3f})")
        success_checks.append(False)

    # Check 5: Generation time
    if generation_time < 60:  # Should complete in under 1 minute
        print(f"   ✅ Fast generation ({generation_time:.1f}s)")
        success_checks.append(True)
    else:
        print(f"   ⚠️ Slow generation ({generation_time:.1f}s)")
        success_checks.append(False)

    # Final result
    success_rate = sum(success_checks) / len(success_checks)
    print(f"\n📈 Overall Success Rate: {success_rate:.1%}")

    if success_rate >= 0.8:
        print("🎉 END-TO-END PIPELINE TEST: SUCCESS! 🎉")
        print("\n🚀 Ready for rigorous validation (Week 2):")
        print("   1. PSD Distance validation")
        print("   2. Domain Classifier confusion")
        print("   3. Downstream fault diagnosis")
        print("   4. Condition consistency")
        return True
    else:
        print("💥 Pipeline test failed. Need debugging...")
        return False


def create_quick_visualization():
    """
    생성된 도메인들의 빠른 시각화
    """
    print("\n📊 Creating Quick Visualization...")

    # Load small sample for visualization
    loader = MFPTDataLoader(
        signal_length=0.1,
        sampling_rate=48828,
        samples_per_domain=10  # Very small for visualization
    )

    few_shot_domains, domain_info = loader.get_few_shot_data(use_synthetic=True)

    ot_interpolator = DirectSignalOT(
        reg=0.1,
        downsample_dim=64,  # Very small for speed
        max_iter=20
    )

    # Generate just A-B interpolation for visualization
    alpha = 0.5
    interpolated = ot_interpolator.interpolate_signals(
        few_shot_domains[0][:5],  # 5 signals from domain A
        few_shot_domains[1][:5],  # 5 signals from domain B
        alpha=alpha
    )

    print(f"✅ Quick visualization data generated")
    print(f"   - Domain A: {few_shot_domains[0][:5].shape} @ {domain_info[0]['load']} lbs")
    print(f"   - Domain B: {few_shot_domains[1][:5].shape} @ {domain_info[1]['load']} lbs")
    print(f"   - Interpolated: {interpolated.shape} @ α={alpha}")

    # Simple signal comparison
    signal_A = few_shot_domains[0][0][:1000]  # First 1000 samples
    signal_B = few_shot_domains[1][0][:1000]
    signal_interp = interpolated[0][:1000]

    print(f"\n📈 Signal characteristics:")
    print(f"   A ({domain_info[0]['load']} lbs): RMS={signal_A.std():.3f}")
    print(f"   B ({domain_info[1]['load']} lbs): RMS={signal_B.std():.3f}")
    print(f"   Interpolated: RMS={signal_interp.std():.3f}")
    print(f"   Expected interpolation: {(signal_A.std() + signal_B.std()) / 2:.3f}")

    return True


if __name__ == "__main__":
    print("🧪 ConGen Day 1: Integrated Pipeline Test")
    print("=" * 60)

    # Main pipeline test
    main_success = end_to_end_pipeline_test()

    if main_success:
        print("\n" + "=" * 60)
        print("🎊 DAY 1 IMPLEMENTATION COMPLETE! 🎊")
        print("=" * 60)
        print("\n✅ Achievements:")
        print("   🔧 DirectSignalOT core engine implemented")
        print("   📂 MFPT data loader with synthetic data")
        print("   🏭 RapidDomainGenerator (Few=3 → Generated=17)")
        print("   🔍 Basic validation pipeline")
        print("   ⚡ End-to-end pipeline working")

        print("\n📋 Day 2 Tasks Ready:")
        print("   1. Implement PSDValidator")
        print("   2. Implement DomainClassifierValidator")
        print("   3. Implement FaultDiagnosisValidator")
        print("   4. Implement ConditionConsistencyValidator")
        print("   5. Run comprehensive validation suite")

        # Quick visualization test
        create_quick_visualization()

        print("\n🚀 Ready to proceed to rigorous validation phase!")

    else:
        print("\n💥 Day 1 issues need resolution before proceeding...")