"""
ConGen Complete Learning Pipeline
Day 1 Extended - Full Training and Validation

Few=3 → Generated=17 → Baseline vs Enhanced Training → Performance Comparison
"""

import torch
import numpy as np
import time

from direct_signal_ot import DirectSignalOT, RapidDomainGenerator
from data_loader import MFPTDataLoader
from fault_classifier import ConGenTrainer

def run_complete_congen_pipeline():
    """
    ConGen 전체 파이프라인 실행
    1. 데이터 로딩
    2. 도메인 생성 (Few=3 → Generated=17)
    3. Baseline 학습 (Few=3만)
    4. Enhanced 학습 (Few+Generated)
    5. 성능 비교
    """
    print("🚀 ConGen COMPLETE LEARNING PIPELINE")
    print("=" * 70)

    # =================================================================
    # Step 1: Data Loading
    # =================================================================
    print("\n📂 Step 1: Loading MFPT Data")
    print("-" * 40)

    loader = MFPTDataLoader(
        signal_length=0.1,
        sampling_rate=48828,
        samples_per_domain=400  # Reasonable size for training
    )

    # Get few-shot domains (training)
    few_shot_domains, domain_info = loader.get_few_shot_data(use_synthetic=True)

    # Get test domains (evaluation)
    test_data_list, test_info = loader.create_test_data(use_synthetic=True)

    if few_shot_domains is None or test_data_list is None:
        print("❌ Data loading failed")
        return False

    print(f"✅ Few-shot data loaded:")
    for i, info in enumerate(domain_info):
        print(f"   Domain {i+1}: {info['load']} lbs, {few_shot_domains[i].shape[0]} signals")

    print(f"✅ Test data loaded:")
    for i, info in enumerate(test_info):
        print(f"   Test {i+1}: {info['load']} lbs, {info['n_signals']} signals")

    # =================================================================
    # Step 2: Domain Generation
    # =================================================================
    print("\n🏭 Step 2: Generating Continuous Domains")
    print("-" * 40)

    # Setup OT interpolator
    ot_interpolator = DirectSignalOT(
        reg=0.1,  # Standard regularization
        max_iter=200,  # More iterations for stability
        downsample_dim=256,  # Good balance of quality/speed
        tol=1e-6
    )

    domain_generator = RapidDomainGenerator(ot_interpolator)

    # Generate domains
    start_time = time.time()
    try:
        generated_domains, generation_info = domain_generator.generate_from_few_shot(
            few_shot_domains
        )
        generation_time = time.time() - start_time

        print(f"✅ Domain generation successful!")
        print(f"   - Generated: {len(generated_domains)} domains")
        print(f"   - Generation time: {generation_time:.2f}s")
        print(f"   - Domain shapes: {[d.shape for d in generated_domains[:3]]}...")

    except Exception as e:
        print(f"❌ Domain generation failed: {str(e)}")
        return False

    # =================================================================
    # Step 3: Training Setup
    # =================================================================
    print("\n🎓 Step 3: Setting up Training Pipeline")
    print("-" * 40)

    # Initialize trainer
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    trainer = ConGenTrainer(device=device)

    # Prepare test data (combine both unseen domains)
    test_signals = torch.cat(test_data_list, dim=0)

    # Create test labels (same distribution as training)
    test_labels = []
    for i, test_domain in enumerate(test_data_list):
        n_signals = test_domain.shape[0]
        domain_labels = []
        for fault_type in range(4):  # Normal, Inner, Ball, Outer
            fault_labels = [fault_type] * (n_signals // 4)
            domain_labels.extend(fault_labels)

        remaining = n_signals % 4
        for j in range(remaining):
            domain_labels.append(j)

        test_labels.extend(domain_labels[:n_signals])

    test_data = (test_signals.unsqueeze(1), torch.tensor(test_labels))  # Add channel dim

    print(f"✅ Training setup complete:")
    print(f"   - Device: {device}")
    print(f"   - Few-shot domains: {len(few_shot_domains)}")
    print(f"   - Generated domains: {len(generated_domains)}")
    print(f"   - Test samples: {test_signals.shape[0]}")

    # =================================================================
    # Step 4: Baseline vs Enhanced Training
    # =================================================================
    print("\n🥊 Step 4: BASELINE vs ENHANCED TRAINING")
    print("=" * 50)

    start_training_time = time.time()

    try:
        comparison_results = trainer.compare_baseline_vs_enhanced(
            few_shot_domains=few_shot_domains,
            domain_info=domain_info,
            generated_domains=generated_domains,
            test_data=test_data
        )

        total_training_time = time.time() - start_training_time

        print(f"\n⏱️ Total training time: {total_training_time:.2f}s")

    except Exception as e:
        print(f"❌ Training failed: {str(e)}")
        return False

    # =================================================================
    # Step 5: Final Analysis
    # =================================================================
    print("\n📊 Step 5: FINAL RESULTS ANALYSIS")
    print("=" * 50)

    baseline_acc = comparison_results['baseline_accuracy']
    enhanced_acc = comparison_results['enhanced_accuracy']
    improvement = comparison_results['absolute_improvement']
    rel_improvement = comparison_results['relative_improvement']
    is_successful = comparison_results['is_successful']

    # Performance summary
    print(f"\n🏆 PERFORMANCE SUMMARY:")
    print(f"   📊 Baseline (Few=3 only):    {baseline_acc:.4f} ({baseline_acc*100:.1f}%)")
    print(f"   🚀 Enhanced (Few+Generated): {enhanced_acc:.4f} ({enhanced_acc*100:.1f}%)")
    print(f"   📈 Absolute improvement:     +{improvement:.4f} (+{improvement*100:.1f}%)")
    print(f"   📊 Relative improvement:     +{rel_improvement:.1f}%")

    # Success evaluation
    print(f"\n🎯 SUCCESS EVALUATION:")
    if is_successful:
        print(f"   ✅ SUCCESS! ConGen achieved significant improvement")
        print(f"   ✅ Improvement > 5% threshold")
    else:
        print(f"   ❌ Below success threshold")
        print(f"   ❌ Need > 5% absolute improvement")

    # Method validation
    print(f"\n🔬 METHOD VALIDATION:")
    print(f"   - Signal space OT: {'✅ Working' if len(generated_domains) == 17 else '❌ Failed'}")
    print(f"   - Domain generation: {'✅ Fast' if generation_time < 10 else '⚠️ Slow'} ({generation_time:.1f}s)")
    print(f"   - Training pipeline: {'✅ Stable' if 'baseline_results' in comparison_results else '❌ Failed'}")
    print(f"   - Performance gain: {'✅ Achieved' if is_successful else '❌ Not achieved'}")

    # Overall ConGen status
    print(f"\n🚀 CONGEN METHOD STATUS:")

    if is_successful and generation_time < 10:
        print(f"   🎉 CONGEN METHOD: SUCCESS! 🎉")
        print(f"   ✅ Ready for rigorous validation (Day 2)")
        print(f"   ✅ Ready for other datasets (KAIST2023, Torino, HAI_motor)")
        method_status = "SUCCESS"
    elif improvement > 0:
        print(f"   ⚠️ CONGEN METHOD: PARTIAL SUCCESS")
        print(f"   ✅ Shows improvement but below target")
        print(f"   🔧 May need hyperparameter tuning")
        method_status = "PARTIAL"
    else:
        print(f"   ❌ CONGEN METHOD: NEEDS IMPROVEMENT")
        print(f"   ❌ No significant performance gain")
        print(f"   🔧 Requires methodology refinement")
        method_status = "FAILED"

    # Return comprehensive results
    results = {
        'method_status': method_status,
        'is_successful': is_successful,
        'baseline_accuracy': baseline_acc,
        'enhanced_accuracy': enhanced_acc,
        'improvement': improvement,
        'relative_improvement': rel_improvement,
        'generation_time': generation_time,
        'training_time': total_training_time,
        'n_generated_domains': len(generated_domains),
        'comparison_results': comparison_results
    }

    return results


def quick_method_test():
    """
    빠른 방법론 검증 (작은 데이터로)
    """
    print("\n🧪 Quick Method Test (Small Data)")
    print("-" * 40)

    # Small scale test
    loader = MFPTDataLoader(
        signal_length=0.1,
        sampling_rate=48828,
        samples_per_domain=50  # Very small for quick test
    )

    few_shot_domains, _ = loader.get_few_shot_data(use_synthetic=True)
    test_data_list, _ = loader.create_test_data(use_synthetic=True)

    # Quick OT generation
    ot_interpolator = DirectSignalOT(
        reg=0.2,  # Higher reg for stability with small data
        max_iter=50,
        downsample_dim=64,  # Small for speed
    )

    domain_generator = RapidDomainGenerator(ot_interpolator)
    generated_domains, _ = domain_generator.generate_from_few_shot(few_shot_domains)

    print(f"✅ Quick test complete:")
    print(f"   - Generated {len(generated_domains)} domains")
    print(f"   - Each domain: {generated_domains[0].shape}")

    return len(generated_domains) == 17  # Basic success check


if __name__ == "__main__":
    print("🚀 ConGen Complete Learning Pipeline")
    print("=" * 70)

    # Choice: Quick test or full pipeline
    print("\nChoose test mode:")
    print("1. Quick test (small data, fast)")
    print("2. Full pipeline (complete training)")

    # For automation, let's run quick test first
    quick_success = quick_method_test()

    if quick_success:
        print("\n🎉 Quick test passed! Running full pipeline...")
        results = run_complete_congen_pipeline()

        if results and results['method_status'] == 'SUCCESS':
            print("\n🎊 CONGEN METHODOLOGY VALIDATED! 🎊")
            print("Ready for rigorous 4-validation suite!")
        else:
            print("\n🔧 Method needs refinement...")

    else:
        print("\n❌ Quick test failed. Check implementation...")