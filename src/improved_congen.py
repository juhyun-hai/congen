"""
Improved ConGen with Quality Control and Better Training
문제점들을 해결한 개선된 ConGen 구현

주요 개선사항:
1. 생성 도메인 품질 검증
2. 과적합 방지
3. 더 나은 training 전략
"""

import torch
import torch.nn as nn
import numpy as np
from direct_signal_ot import DirectSignalOT, RapidDomainGenerator
from realistic_test import RealisticMFPTLoader
from fault_classifier import ConGenTrainer

class QualityControlledOT(DirectSignalOT):
    """
    품질 검증이 추가된 DirectSignalOT
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        print("🔍 Quality Controlled OT initialized")

    def validate_generated_domain(self, generated_domain, reference_domains):
        """
        생성된 도메인의 품질 검증

        Args:
            generated_domain: [n_samples, signal_length]
            reference_domains: List of reference domain tensors

        Returns:
            quality_score: 0-1 품질 점수
            is_valid: boolean 검증 통과 여부
        """
        quality_checks = []

        # 1. Statistical similarity check
        gen_mean = generated_domain.mean()
        gen_std = generated_domain.std()

        ref_means = [domain.mean() for domain in reference_domains]
        ref_stds = [domain.std() for domain in reference_domains]

        mean_range = [min(ref_means), max(ref_means)]
        std_range = [min(ref_stds), max(ref_stds)]

        # Generated stats should be within reference range
        mean_valid = mean_range[0] <= gen_mean <= mean_range[1]
        std_valid = std_range[0] <= gen_std <= std_range[1]

        quality_checks.append(mean_valid)
        quality_checks.append(std_valid)

        # 2. Frequency domain similarity
        gen_fft = torch.abs(torch.fft.fft(generated_domain[0]))[:1000]  # First sample

        ref_ffts = []
        for domain in reference_domains:
            ref_fft = torch.abs(torch.fft.fft(domain[0]))[:1000]  # First sample
            ref_ffts.append(ref_fft)

        # Compare with all reference domains
        freq_similarities = []
        for ref_fft in ref_ffts:
            similarity = torch.corrcoef(torch.stack([gen_fft, ref_fft]))[0, 1]
            freq_similarities.append(similarity.item())

        max_freq_sim = max(freq_similarities)
        freq_valid = max_freq_sim > 0.3  # At least 30% correlation

        quality_checks.append(freq_valid)

        # 3. Signal range check
        gen_min, gen_max = generated_domain.min(), generated_domain.max()
        ref_min = min([domain.min() for domain in reference_domains])
        ref_max = max([domain.max() for domain in reference_domains])

        # Allow some extrapolation but not too extreme
        range_expansion = (ref_max - ref_min) * 0.5
        extended_min = ref_min - range_expansion
        extended_max = ref_max + range_expansion

        range_valid = extended_min <= gen_min and gen_max <= extended_max

        quality_checks.append(range_valid)

        # Calculate overall quality score
        quality_score = sum(quality_checks) / len(quality_checks)
        is_valid = quality_score >= 0.75  # 75% checks must pass

        return quality_score, is_valid

    def generate_validated_domain(self, domain_A, domain_B, alpha=0.5, max_attempts=3):
        """
        검증된 도메인 생성 (여러 시도)
        """
        reference_domains = [domain_A, domain_B]

        for attempt in range(max_attempts):
            # Generate domain
            interpolated = self.interpolate_signals(domain_A, domain_B, alpha)

            # Validate quality
            quality_score, is_valid = self.validate_generated_domain(
                interpolated, reference_domains
            )

            print(f"      Attempt {attempt+1}: Quality={quality_score:.3f}, Valid={is_valid}")

            if is_valid:
                return interpolated, quality_score

            # Adjust parameters for next attempt
            if attempt < max_attempts - 1:
                alpha = alpha * 0.9 + 0.1 * (0.5)  # Move towards center
                self.reg = min(self.reg * 1.5, 0.5)  # Increase regularization

        # Return best attempt even if not perfectly valid
        print(f"      ⚠️ Using last attempt with quality {quality_score:.3f}")
        return interpolated, quality_score


class QualityDomainGenerator(RapidDomainGenerator):
    """
    품질 검증이 추가된 도메인 생성기
    """

    def __init__(self):
        ot_interpolator = QualityControlledOT(
            reg=0.1,
            max_iter=300,
            downsample_dim=128
        )
        super().__init__(ot_interpolator)
        print("🔍 Quality Domain Generator initialized")

    def generate_from_few_shot(self, few_shot_domains, quality_threshold=0.7):
        """
        품질 검증을 포함한 도메인 생성
        """
        print("\n🔍 Generating validated domains...")

        signal_A, signal_B, signal_C = few_shot_domains

        generated_domains = []
        quality_scores = []
        generation_info = []

        print("\n🔗 Validated A-B interpolation:")
        for i, alpha in enumerate(np.linspace(0.1, 0.9, 6)):
            print(f"  Step {i+1}/6: α={alpha:.2f}")
            domain, quality = self.ot_interpolator.generate_validated_domain(
                signal_A, signal_B, alpha
            )

            if quality >= quality_threshold:
                generated_domains.append(domain)
                quality_scores.append(quality)
                generation_info.append(f"A-B_{alpha:.2f}_Q{quality:.3f}")
            else:
                print(f"      ❌ Skipped low quality domain (Q={quality:.3f})")

        print("\n🔗 Validated B-C interpolation:")
        for i, alpha in enumerate(np.linspace(0.1, 0.9, 6)):
            print(f"  Step {i+1}/6: α={alpha:.2f}")
            domain, quality = self.ot_interpolator.generate_validated_domain(
                signal_B, signal_C, alpha
            )

            if quality >= quality_threshold:
                generated_domains.append(domain)
                quality_scores.append(quality)
                generation_info.append(f"B-C_{alpha:.2f}_Q{quality:.3f}")
            else:
                print(f"      ❌ Skipped low quality domain (Q={quality:.3f})")

        print("\n🔗 Validated A-C interpolation:")
        for i, alpha in enumerate(np.linspace(0.2, 0.8, 5)):
            print(f"  Step {i+1}/5: α={alpha:.2f}")
            domain, quality = self.ot_interpolator.generate_validated_domain(
                signal_A, signal_C, alpha
            )

            if quality >= quality_threshold:
                generated_domains.append(domain)
                quality_scores.append(quality)
                generation_info.append(f"A-C_{alpha:.2f}_Q{quality:.3f}")
            else:
                print(f"      ❌ Skipped low quality domain (Q={quality:.3f})")

        print(f"\n✅ Quality-controlled generation complete!")
        print(f"   - Generated: {len(generated_domains)}/{17} domains (kept only high quality)")
        print(f"   - Average quality: {np.mean(quality_scores):.3f}")
        print(f"   - Quality range: [{min(quality_scores):.3f}, {max(quality_scores):.3f}]")

        return generated_domains, {
            'quality_scores': quality_scores,
            'generation_info': generation_info,
            'total_generated': len(generated_domains)
        }


class ImprovedConGenTrainer(ConGenTrainer):
    """
    과적합 방지가 추가된 개선된 트레이너
    """

    def __init__(self, device='cpu'):
        super().__init__(device)
        print("🎯 Improved ConGen Trainer initialized")

    def build_robust_classifier(self, signal_length=4882, n_classes=4):
        """
        과적합 방지를 위한 강화된 분류기
        """
        class RobustFaultClassifier(nn.Module):
            def __init__(self, signal_length, n_classes):
                super().__init__()

                # Smaller, more regularized architecture
                self.features = nn.Sequential(
                    # Block 1 (더 작은 커널과 강한 regularization)
                    nn.Conv1d(1, 32, kernel_size=11, padding=5),
                    nn.BatchNorm1d(32),
                    nn.ReLU(),
                    nn.MaxPool1d(4),
                    nn.Dropout(0.3),

                    # Block 2
                    nn.Conv1d(32, 64, kernel_size=11, padding=5),
                    nn.BatchNorm1d(64),
                    nn.ReLU(),
                    nn.MaxPool1d(4),
                    nn.Dropout(0.3),

                    # Block 3 (적응적 풀링)
                    nn.Conv1d(64, 128, kernel_size=11, padding=5),
                    nn.BatchNorm1d(128),
                    nn.ReLU(),
                    nn.AdaptiveAvgPool1d(16),
                    nn.Dropout(0.4)
                )

                # Smaller classifier head
                self.classifier = nn.Sequential(
                    nn.Flatten(),
                    nn.Linear(128 * 16, 256),
                    nn.BatchNorm1d(256),
                    nn.ReLU(),
                    nn.Dropout(0.5),
                    nn.Linear(256, 64),
                    nn.ReLU(),
                    nn.Dropout(0.3),
                    nn.Linear(64, n_classes)
                )

            def forward(self, x):
                features = self.features(x)
                logits = self.classifier(features)
                return logits

        return RobustFaultClassifier(signal_length, n_classes)

    def train_robust_model(self, train_data, model_name="model", epochs=100):
        """
        과적합 방지를 위한 강화된 훈련
        """
        signals, labels = train_data
        n_samples, _, signal_length = signals.shape

        print(f"\n🎯 Training ROBUST {model_name}...")
        print(f"   - Architecture: Regularized CNN")
        print(f"   - Early stopping: enabled")
        print(f"   - Learning rate scheduling: enabled")

        # Build robust model
        model = self.build_robust_classifier(signal_length=signal_length, n_classes=4)
        model = model.to(self.device)

        # Training setup with regularization
        criterion = nn.CrossEntropyLoss(label_smoothing=0.1)  # Label smoothing
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-3)  # Weight decay
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, patience=15, factor=0.5, min_lr=1e-6
        )

        # Data split for early stopping
        n_train = int(0.8 * n_samples)
        train_signals = signals[:n_train]
        train_labels = labels[:n_train]
        val_signals = signals[n_train:]
        val_labels = labels[n_train:]

        # Data loaders
        train_dataset = torch.utils.data.TensorDataset(train_signals, train_labels)
        val_dataset = torch.utils.data.TensorDataset(val_signals, val_labels)

        train_loader = torch.utils.data.DataLoader(
            train_dataset, batch_size=16, shuffle=True  # Smaller batch size
        )
        val_loader = torch.utils.data.DataLoader(
            val_dataset, batch_size=32, shuffle=False
        )

        # Training with early stopping
        best_val_loss = float('inf')
        patience_counter = 0
        max_patience = 20

        history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}

        for epoch in range(epochs):
            # Training phase
            model.train()
            train_loss = 0.0
            train_correct = 0
            train_total = 0

            for batch_signals, batch_labels in train_loader:
                batch_signals = batch_signals.to(self.device)
                batch_labels = batch_labels.to(self.device)

                optimizer.zero_grad()
                logits = model(batch_signals)
                loss = criterion(logits, batch_labels)
                loss.backward()

                # Gradient clipping
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

                optimizer.step()

                train_loss += loss.item()
                _, predicted = torch.max(logits.data, 1)
                train_total += batch_labels.size(0)
                train_correct += (predicted == batch_labels).sum().item()

            # Validation phase
            model.eval()
            val_loss = 0.0
            val_correct = 0
            val_total = 0

            with torch.no_grad():
                for batch_signals, batch_labels in val_loader:
                    batch_signals = batch_signals.to(self.device)
                    batch_labels = batch_labels.to(self.device)

                    logits = model(batch_signals)
                    loss = criterion(logits, batch_labels)

                    val_loss += loss.item()
                    _, predicted = torch.max(logits.data, 1)
                    val_total += batch_labels.size(0)
                    val_correct += (predicted == batch_labels).sum().item()

            # Calculate metrics
            train_loss /= len(train_loader)
            train_acc = 100. * train_correct / train_total
            val_loss /= len(val_loader)
            val_acc = 100. * val_correct / val_total

            history['train_loss'].append(train_loss)
            history['train_acc'].append(train_acc)
            history['val_loss'].append(val_loss)
            history['val_acc'].append(val_acc)

            # Learning rate scheduling
            scheduler.step(val_loss)

            # Early stopping
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                # Save best model state
                best_model_state = model.state_dict().copy()
            else:
                patience_counter += 1

            if (epoch + 1) % 20 == 0:
                print(f"   Epoch [{epoch+1}]: Train={train_acc:.1f}%, Val={val_acc:.1f}%, LR={scheduler.get_last_lr()[0]:.2e}")

            if patience_counter >= max_patience:
                print(f"   ✅ Early stopping at epoch {epoch+1}")
                break

        # Load best model
        model.load_state_dict(best_model_state)

        print(f"   ✅ Robust training completed")
        print(f"   Final validation accuracy: {history['val_acc'][-1]:.2f}%")

        return model, history


def run_improved_congen_test():
    """
    개선된 ConGen 전체 테스트
    """
    print("🎯 IMPROVED ConGen Test")
    print("=" * 60)
    print("개선사항:")
    print("- 생성 도메인 품질 검증")
    print("- 과적합 방지 (regularization, early stopping)")
    print("- 더 나은 모델 아키텍처")

    # Step 1: 어려운 데이터 로딩
    loader = RealisticMFPTLoader(noise_level=0.25)  # 약간 낮은 노이즈
    few_shot_domains, domain_info = loader.get_few_shot_data(samples_per_domain=150)
    test_data_list, test_info = loader.get_test_data(samples_per_domain=100)

    # Step 2: 품질 검증된 도메인 생성
    generator = QualityDomainGenerator()
    generated_domains, generation_info = generator.generate_from_few_shot(
        few_shot_domains, quality_threshold=0.7
    )

    if len(generated_domains) < 5:
        print(f"❌ Too few quality domains generated: {len(generated_domains)}")
        return False

    # Step 3: 개선된 훈련
    trainer = ImprovedConGenTrainer(device='cuda' if torch.cuda.is_available() else 'cpu')

    # Test data 준비
    test_signals = torch.cat(test_data_list, dim=0)
    test_labels = torch.cat([data['labels'] for data in [
        loader.generate_challenging_data(100)[load] for load in loader.unseen_loads
    ]], dim=0)
    test_data = (test_signals.unsqueeze(1), test_labels)

    # Baseline training (improved)
    baseline_data, enhanced_data = trainer.prepare_training_data(
        few_shot_domains, domain_info, generated_domains
    )

    print("\n🔵 Training IMPROVED Baseline")
    baseline_model, baseline_history = trainer.train_robust_model(
        baseline_data, "Improved Baseline", epochs=100
    )

    print("\n🟢 Training IMPROVED Enhanced")
    enhanced_model, enhanced_history = trainer.train_robust_model(
        enhanced_data, "Improved Enhanced", epochs=100
    )

    # Evaluation
    baseline_results = trainer.evaluate_model(baseline_model, test_data, "Improved Baseline")
    enhanced_results = trainer.evaluate_model(enhanced_model, test_data, "Improved Enhanced")

    # Results
    baseline_acc = baseline_results['accuracy']
    enhanced_acc = enhanced_results['accuracy']
    improvement = enhanced_acc - baseline_acc

    print(f"\n🏆 IMPROVED CONGEN RESULTS:")
    print(f"   📊 Improved Baseline:     {baseline_acc:.3f} ({baseline_acc*100:.1f}%)")
    print(f"   🚀 Improved Enhanced:     {enhanced_acc:.3f} ({enhanced_acc*100:.1f}%)")
    print(f"   📈 Improvement:           +{improvement:.3f} (+{improvement*100:.1f}%)")

    if improvement >= 0.03:
        print(f"   ✅ SUCCESS! Significant improvement achieved")
        return True
    elif improvement > 0:
        print(f"   ⚠️ PARTIAL SUCCESS: Some improvement shown")
        return True
    else:
        print(f"   ❌ Still needs work")
        return False


if __name__ == "__main__":
    success = run_improved_congen_test()
    print(f"\n{'🎉 Improved ConGen SUCCESS!' if success else '🔧 Still improving...'}")