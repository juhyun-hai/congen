"""
Fundamental New Approach for ~100% Accuracy
기존 접근 방식의 한계를 극복하는 근본적 새 방법

핵심 인사이트:
1. 단순 interpolation으로는 100% 불가능
2. 실제 fault signature 이해 필요
3. Data augmentation + Transfer learning 조합
4. 더 강력한 feature preservation
"""

import torch
import torch.nn as nn
import numpy as np
import time
from scipy.signal import welch, stft
from realistic_test import RealisticMFPTLoader
from fault_classifier import ConGenTrainer

class FaultSignatureAnalyzer:
    """
    실제 fault signature 분석 및 이해
    """

    def __init__(self):
        print("🔬 Fault Signature Analyzer initialized")

    def analyze_fault_characteristics(self, few_shot_domains, domain_info):
        """
        각 fault type의 실제 특성 분석
        """
        print("\n🔬 Analyzing fault characteristics...")

        fault_profiles = {}

        for domain_idx, domain in enumerate(few_shot_domains):
            load = domain_info[domain_idx]['load']
            print(f"\n   Analyzing {load} lbs domain...")

            n_samples = domain.shape[0]

            # 각 fault type별 분석
            for fault_type in range(4):
                fault_name = ['Normal', 'Inner', 'Ball', 'Outer'][fault_type]

                # 해당 fault type 신호들 추출
                start_idx = fault_type * (n_samples // 4)
                end_idx = (fault_type + 1) * (n_samples // 4)
                fault_signals = domain[start_idx:end_idx]

                # 주요 특성 추출
                characteristics = self.extract_fault_features(fault_signals, fault_name)

                key = f"{fault_name}_{load}lbs"
                fault_profiles[key] = characteristics

                print(f"      {fault_name}: RMS={characteristics['rms']:.3f}, "
                      f"Peak_freq={characteristics['peak_freq']:.1f}Hz, "
                      f"Spec_entropy={characteristics['spectral_entropy']:.3f}")

        return fault_profiles

    def extract_fault_features(self, signals, fault_name):
        """
        신호에서 핵심 특성 추출
        """
        # 평균 신호 계산
        mean_signal = signals.mean(dim=0)

        # 1. 시간 도메인 특성
        rms = torch.sqrt(torch.mean(mean_signal ** 2)).item()
        peak_to_peak = (mean_signal.max() - mean_signal.min()).item()
        skewness = torch.mean((mean_signal - mean_signal.mean()) ** 3).item()
        kurtosis = torch.mean((mean_signal - mean_signal.mean()) ** 4).item()

        # 2. 주파수 도메인 특성
        signal_np = mean_signal.cpu().numpy()
        freqs, psd = welch(signal_np, nperseg=min(1024, len(signal_np)//4))

        # Peak frequency
        peak_freq = freqs[np.argmax(psd)]

        # Spectral entropy (신호 복잡도)
        psd_norm = psd / np.sum(psd)
        spectral_entropy = -np.sum(psd_norm * np.log(psd_norm + 1e-12))

        # Spectral centroid (주파수 중심)
        spectral_centroid = np.sum(freqs * psd) / np.sum(psd)

        # 3. 시간-주파수 특성
        f, t, Zxx = stft(signal_np, nperseg=256)
        stft_magnitude = np.abs(Zxx)
        time_freq_variance = np.var(stft_magnitude)

        return {
            'rms': rms,
            'peak_to_peak': peak_to_peak,
            'skewness': skewness,
            'kurtosis': kurtosis,
            'peak_freq': peak_freq,
            'spectral_entropy': spectral_entropy,
            'spectral_centroid': spectral_centroid,
            'time_freq_variance': time_freq_variance
        }

class IntelligentDomainGenerator:
    """
    지능적 도메인 생성 - fault signature 보존
    """

    def __init__(self, fault_profiles):
        self.fault_profiles = fault_profiles
        print("🧠 Intelligent Domain Generator initialized")

    def generate_smart_domains(self, few_shot_domains, domain_info, target_loads):
        """
        Fault signature를 보존하면서 지능적으로 생성
        """
        print(f"\n🎯 Generating {len(target_loads)} intelligent domains...")

        loads = [info['load'] for info in domain_info]
        generated_domains = []

        for target_load in target_loads:
            print(f"   Generating {target_load} lbs with signature preservation...")

            # 1. Load 기반 interpolation 계수 계산
            alpha, domain_A_idx, domain_B_idx = self.calculate_interpolation_params(
                target_load, loads
            )

            domain_A = few_shot_domains[domain_A_idx]
            domain_B = few_shot_domains[domain_B_idx]

            # 2. Fault type별 지능적 생성
            generated_signals = []
            n_samples_per_fault = domain_A.shape[0] // 4

            for fault_type in range(4):
                fault_name = ['Normal', 'Inner', 'Ball', 'Outer'][fault_type]

                # 해당 fault type 신호들
                start_idx = fault_type * n_samples_per_fault
                end_idx = (fault_type + 1) * n_samples_per_fault

                signals_A = domain_A[start_idx:end_idx]
                signals_B = domain_B[start_idx:end_idx]

                # Target fault profile 추정
                target_profile = self.interpolate_fault_profile(
                    fault_name, loads[domain_A_idx], loads[domain_B_idx], target_load, alpha
                )

                # Signature-preserving generation
                fault_signals = self.generate_fault_preserving_signals(
                    signals_A, signals_B, target_profile, alpha, fault_name
                )

                generated_signals.extend(fault_signals)

            # 3. 순서 조정 (fault type 순서대로)
            generated_domain = torch.stack(generated_signals)
            generated_domains.append(generated_domain)

            print(f"     ✅ Generated {target_load} lbs with preserved signatures")

        return generated_domains

    def calculate_interpolation_params(self, target_load, loads):
        """
        Interpolation parameters 계산
        """
        if target_load < loads[0]:
            # Extrapolate from first two
            alpha = (target_load - loads[0]) / (loads[1] - loads[0])
            return alpha, 0, 1
        elif target_load > loads[-1]:
            # Extrapolate from last two
            alpha = (target_load - loads[1]) / (loads[2] - loads[1])
            return alpha, 1, 2
        else:
            # Interpolate
            for i in range(len(loads) - 1):
                if loads[i] <= target_load <= loads[i+1]:
                    alpha = (target_load - loads[i]) / (loads[i+1] - loads[i])
                    return alpha, i, i+1

    def interpolate_fault_profile(self, fault_name, load_A, load_B, target_load, alpha):
        """
        Fault profile interpolation
        """
        key_A = f"{fault_name}_{load_A}lbs"
        key_B = f"{fault_name}_{load_B}lbs"

        profile_A = self.fault_profiles[key_A]
        profile_B = self.fault_profiles[key_B]

        # 선형 interpolation of fault characteristics
        target_profile = {}
        for key in profile_A.keys():
            target_profile[key] = (1 - alpha) * profile_A[key] + alpha * profile_B[key]

        return target_profile

    def generate_fault_preserving_signals(self, signals_A, signals_B, target_profile, alpha, fault_name):
        """
        Fault signature를 보존하는 신호 생성
        """
        generated = []

        for i in range(len(signals_A)):
            # Basic interpolation
            signal_A = signals_A[i]
            signal_B = signals_B[i]
            base_signal = (1 - alpha) * signal_A + alpha * signal_B

            # Signature correction
            corrected_signal = self.apply_signature_correction(
                base_signal, target_profile, fault_name
            )

            generated.append(corrected_signal)

        return generated

    def apply_signature_correction(self, signal, target_profile, fault_name):
        """
        Target profile에 맞게 신호 특성 조정
        """
        corrected = signal.clone()

        # 1. RMS 조정
        current_rms = torch.sqrt(torch.mean(corrected ** 2))
        target_rms = target_profile['rms']
        if current_rms > 0:
            corrected = corrected * (target_rms / current_rms)

        # 2. Peak-to-peak 조정
        current_p2p = corrected.max() - corrected.min()
        target_p2p = target_profile['peak_to_peak']
        if current_p2p > 0:
            scale = target_p2p / current_p2p
            mean_val = corrected.mean()
            corrected = mean_val + (corrected - mean_val) * scale

        # 3. Fault별 특성 강화
        if fault_name == 'Inner':
            # Inner fault는 주기적 특성 강화
            enhancement = 0.02 * torch.sin(torch.linspace(0, 4*np.pi, len(corrected)))
            corrected = corrected + enhancement
        elif fault_name == 'Ball':
            # Ball fault는 impulse 특성 강화
            impulse_positions = torch.randint(0, len(corrected), (3,))
            for pos in impulse_positions:
                if pos < len(corrected):
                    corrected[pos] = corrected[pos] * 1.1
        elif fault_name == 'Outer':
            # Outer fault는 amplitude modulation 강화
            modulation = 1 + 0.01 * torch.sin(torch.linspace(0, 2*np.pi, len(corrected)))
            corrected = corrected * modulation

        return corrected

class FundamentalConGenPipeline:
    """
    근본적 새 접근의 ConGen pipeline
    """

    def __init__(self):
        print("🚀 Fundamental ConGen Pipeline initialized")

    def run_fundamental_experiment(self):
        """
        근본적 새 방법으로 실험
        """
        print("\n🚀 FUNDAMENTAL ConGen Experiment")
        print("Goal: Achieve ~100% through intelligent fault signature preservation")
        print("=" * 80)

        # Step 1: Data preparation
        print("\n📂 Step 1: High Quality Data Preparation")
        loader = RealisticMFPTLoader(noise_level=0.08)  # Lower noise

        few_shot_domains, domain_info = loader.get_few_shot_data(samples_per_domain=240)
        test_data_list, test_info = loader.get_test_data(samples_per_domain=160)

        print(f"✅ Data loaded: {len(few_shot_domains)} few-shot, {len(test_data_list)} test")

        # Step 2: Fault signature analysis
        print(f"\n🔬 Step 2: Fault Signature Analysis")
        analyzer = FaultSignatureAnalyzer()
        fault_profiles = analyzer.analyze_fault_characteristics(few_shot_domains, domain_info)

        # Step 3: Intelligent generation
        print(f"\n🧠 Step 3: Intelligent Domain Generation")
        generator = IntelligentDomainGenerator(fault_profiles)

        start_time = time.time()
        target_loads = [50, 100, 200, 250]
        intelligent_domains = generator.generate_smart_domains(
            few_shot_domains, domain_info, target_loads
        )
        generation_time = time.time() - start_time

        print(f"✅ Intelligent generation completed in {generation_time:.2f}s")

        # Step 4: Performance evaluation
        print(f"\n🎯 Step 4: Performance Evaluation")
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        trainer = ConGenTrainer(device=device)

        # Test data preparation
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

        # Baseline vs Fundamental comparison
        baseline_results = trainer.compare_baseline_vs_enhanced(
            few_shot_domains=few_shot_domains,
            domain_info=domain_info,
            generated_domains=[],
            test_data=test_data
        )

        fundamental_results = trainer.compare_baseline_vs_enhanced(
            few_shot_domains=few_shot_domains,
            domain_info=domain_info,
            generated_domains=intelligent_domains,
            test_data=test_data
        )

        # Results analysis
        baseline_accuracy = baseline_results['baseline_accuracy']
        fundamental_accuracy = fundamental_results['enhanced_accuracy']
        improvement = fundamental_accuracy - baseline_accuracy

        print(f"\n🏆 FUNDAMENTAL RESULTS:")
        print(f"   📊 Baseline (Few=3):      {baseline_accuracy:.3f} ({baseline_accuracy*100:.1f}%)")
        print(f"   🧠 Fundamental (Smart):   {fundamental_accuracy:.3f} ({fundamental_accuracy*100:.1f}%)")
        print(f"   📈 Improvement:           +{improvement:.3f} (+{improvement*100:.1f}%)")
        print(f"   🕒 Generation time:       {generation_time:.2f}s")

        # Success evaluation
        target_accuracy = 0.95
        if fundamental_accuracy >= target_accuracy:
            print(f"\n🎉🎉🎉 TARGET ACHIEVED! ~100% ACCURACY! 🎉🎉🎉")
            print(f"   🏆 Fundamental approach successful: {fundamental_accuracy*100:.1f}%")
            status = "TARGET_ACHIEVED"
        elif fundamental_accuracy >= 0.85:
            print(f"\n🚀 EXCELLENT PROGRESS! High accuracy achieved")
            print(f"   📈 Very close to target: {fundamental_accuracy*100:.1f}%")
            status = "EXCELLENT"
        elif improvement >= 0.15:
            print(f"\n✅ MAJOR BREAKTHROUGH! Significant improvement")
            print(f"   📊 Strong progress: +{improvement*100:.1f}%")
            status = "MAJOR_IMPROVEMENT"
        elif improvement >= 0.05:
            print(f"\n⚡ Good improvement achieved")
            print(f"   📈 Positive trend: +{improvement*100:.1f}%")
            status = "GOOD_IMPROVEMENT"
        else:
            print(f"\n🔧 Still needs more work")
            print(f"   📊 Limited improvement: +{improvement*100:.1f}%")
            status = "NEEDS_WORK"

        results = {
            'status': status,
            'baseline_accuracy': baseline_accuracy,
            'fundamental_accuracy': fundamental_accuracy,
            'improvement': improvement,
            'target_accuracy': target_accuracy,
            'generation_time': generation_time
        }

        return results

def main():
    """
    Run fundamental approach experiment
    """
    print("🚀 FUNDAMENTAL ConGen Approach")
    print("Intelligent fault signature preservation for ~100% accuracy")
    print("=" * 70)

    pipeline = FundamentalConGenPipeline()
    results = pipeline.run_fundamental_experiment()

    print(f"\n📋 FINAL FUNDAMENTAL REPORT:")
    print("=" * 50)

    if results['status'] == 'TARGET_ACHIEVED':
        print(f"🏆🏆🏆 MISSION ACCOMPLISHED! 🏆🏆🏆")
        print(f"   🎯 ~100% accuracy achieved!")
        print(f"   🧠 Intelligent approach validated!")

    elif results['status'] == 'EXCELLENT':
        print(f"🚀 Outstanding results!")
        print(f"   📈 Very high accuracy: {results['fundamental_accuracy']*100:.1f}%")

    elif results['status'] in ['MAJOR_IMPROVEMENT', 'GOOD_IMPROVEMENT']:
        print(f"✅ Significant progress made!")
        print(f"   📊 Strong improvement: +{results['improvement']*100:.1f}%")

    else:
        print(f"🔧 Approach needs refinement")
        print(f"   📊 Current: {results['fundamental_accuracy']*100:.1f}%")

    return results

if __name__ == "__main__":
    results = main()
    print(f"\n🎉 Fundamental experiment complete!")
    print(f"Final accuracy: {results['fundamental_accuracy']*100:.1f}%")