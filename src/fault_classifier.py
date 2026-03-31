"""
Fault Classifier for ConGen Validation
Day 1 Extended - Machine Learning Training and Evaluation

Few-shot vs Few+Generated 성능 비교를 위한 분류기 구현
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import time

class FaultClassifier(nn.Module):
    """
    베어링 고장 진단을 위한 1D CNN 분류기

    Classes:
    0: Normal
    1: Inner race fault
    2: Ball fault
    3: Outer race fault
    """

    def __init__(self, signal_length=4882, n_classes=4):
        super(FaultClassifier, self).__init__()

        self.signal_length = signal_length
        self.n_classes = n_classes

        # CNN backbone
        self.features = nn.Sequential(
            # Block 1
            nn.Conv1d(1, 32, kernel_size=15, padding=7),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Dropout(0.2),

            # Block 2
            nn.Conv1d(32, 64, kernel_size=15, padding=7),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Dropout(0.2),

            # Block 3
            nn.Conv1d(64, 128, kernel_size=15, padding=7),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Dropout(0.2),

            # Block 4
            nn.Conv1d(128, 256, kernel_size=15, padding=7),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(8),  # Fixed output size
            nn.Dropout(0.3)
        )

        # Classifier head
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 8, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, n_classes)
        )

    def forward(self, x):
        """
        Args:
            x: Input signals [batch_size, 1, signal_length]

        Returns:
            logits: [batch_size, n_classes]
        """
        features = self.features(x)
        logits = self.classifier(features)
        return logits


class ConGenTrainer:
    """
    ConGen 방법론 검증을 위한 트레이너
    Baseline(Few=3) vs Enhanced(Few+Generated) 성능 비교
    """

    def __init__(self, device='cpu'):
        self.device = device
        print(f"🎓 ConGen Trainer initialized on {device}")

    def prepare_training_data(self, few_shot_domains, domain_info, generated_domains=None):
        """
        훈련 데이터 준비

        Args:
            few_shot_domains: List of 3 few-shot domain tensors
            domain_info: Few-shot domain metadata
            generated_domains: List of 17 generated domain tensors (optional)

        Returns:
            baseline_data: (signals, labels) for Few=3 only
            enhanced_data: (signals, labels) for Few+Generated
        """
        print("\n🔄 Preparing training data...")

        # Baseline data (Few=3 only)
        baseline_signals = []
        baseline_labels = []

        for i, domain in enumerate(few_shot_domains):
            baseline_signals.append(domain)
            # Create labels based on domain info
            n_signals = domain.shape[0]
            # Assuming equal distribution of 4 fault types per domain
            domain_labels = []
            for fault_type in range(4):  # 0:Normal, 1:Inner, 2:Ball, 3:Outer
                fault_labels = [fault_type] * (n_signals // 4)
                domain_labels.extend(fault_labels)

            # Handle remaining signals if not perfectly divisible
            remaining = n_signals % 4
            for j in range(remaining):
                domain_labels.append(j)

            baseline_labels.extend(domain_labels[:n_signals])  # Ensure exact count

        baseline_signals = torch.cat(baseline_signals, dim=0)  # [total_signals, signal_length]
        baseline_labels = torch.tensor(baseline_labels)

        print(f"   ✅ Baseline data: {baseline_signals.shape[0]} signals from {len(few_shot_domains)} domains")

        # Enhanced data (Few + Generated)
        if generated_domains is not None:
            enhanced_signals = [baseline_signals]  # Start with baseline
            enhanced_labels = [baseline_labels]

            for i, gen_domain in enumerate(generated_domains):
                enhanced_signals.append(gen_domain)
                n_signals = gen_domain.shape[0]

                # Generated domain labels (same distribution as baseline)
                gen_labels = []
                for fault_type in range(4):
                    fault_labels = [fault_type] * (n_signals // 4)
                    gen_labels.extend(fault_labels)

                remaining = n_signals % 4
                for j in range(remaining):
                    gen_labels.append(j)

                enhanced_labels.append(torch.tensor(gen_labels[:n_signals]))

            enhanced_signals = torch.cat(enhanced_signals, dim=0)
            enhanced_labels = torch.cat(enhanced_labels, dim=0)

            print(f"   ✅ Enhanced data: {enhanced_signals.shape[0]} signals from {len(few_shot_domains) + len(generated_domains)} domains")
        else:
            enhanced_signals = baseline_signals
            enhanced_labels = baseline_labels
            print("   ⚠️ No generated domains provided, Enhanced = Baseline")

        # Add channel dimension [batch, 1, signal_length]
        baseline_data = (baseline_signals.unsqueeze(1), baseline_labels)
        enhanced_data = (enhanced_signals.unsqueeze(1), enhanced_labels)

        return baseline_data, enhanced_data

    def train_model(self, train_data, model_name="model", epochs=50, lr=0.001):
        """
        분류기 모델 훈련

        Args:
            train_data: (signals, labels) tuple
            model_name: Model identifier for logging
            epochs: Training epochs
            lr: Learning rate

        Returns:
            trained_model: Trained classifier
            training_history: Loss and accuracy history
        """
        signals, labels = train_data
        n_samples, _, signal_length = signals.shape

        print(f"\n🎓 Training {model_name}...")
        print(f"   - Data: {n_samples} samples, {signal_length} signal length")
        print(f"   - Classes: {len(torch.unique(labels))} unique classes")
        print(f"   - Epochs: {epochs}, LR: {lr}")

        # Initialize model
        model = FaultClassifier(signal_length=signal_length, n_classes=4)
        model = model.to(self.device)

        # Training setup
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=10, factor=0.5)

        # Data preparation
        dataset = torch.utils.data.TensorDataset(signals, labels)
        train_loader = torch.utils.data.DataLoader(
            dataset, batch_size=32, shuffle=True
        )

        # Training loop
        history = {'loss': [], 'accuracy': []}
        model.train()

        start_time = time.time()

        for epoch in range(epochs):
            epoch_loss = 0.0
            correct = 0
            total = 0

            for batch_signals, batch_labels in train_loader:
                batch_signals = batch_signals.to(self.device)
                batch_labels = batch_labels.to(self.device)

                # Forward pass
                optimizer.zero_grad()
                logits = model(batch_signals)
                loss = criterion(logits, batch_labels)

                # Backward pass
                loss.backward()
                optimizer.step()

                # Statistics
                epoch_loss += loss.item()
                _, predicted = torch.max(logits.data, 1)
                total += batch_labels.size(0)
                correct += (predicted == batch_labels).sum().item()

            # Epoch summary
            epoch_loss /= len(train_loader)
            epoch_acc = 100. * correct / total

            history['loss'].append(epoch_loss)
            history['accuracy'].append(epoch_acc)

            scheduler.step(epoch_loss)

            if (epoch + 1) % 10 == 0:
                print(f"   Epoch [{epoch+1}/{epochs}]: Loss={epoch_loss:.4f}, Acc={epoch_acc:.2f}%")

        training_time = time.time() - start_time
        print(f"   ✅ Training completed in {training_time:.2f}s")
        print(f"   Final: Loss={history['loss'][-1]:.4f}, Acc={history['accuracy'][-1]:.2f}%")

        return model, history

    def evaluate_model(self, model, test_data, model_name="model"):
        """
        모델 성능 평가

        Args:
            model: Trained classifier
            test_data: (signals, labels) tuple
            model_name: Model identifier for logging

        Returns:
            results: Evaluation metrics dictionary
        """
        signals, labels = test_data

        print(f"\n📊 Evaluating {model_name}...")
        print(f"   - Test data: {signals.shape[0]} samples")

        model.eval()
        all_predictions = []
        all_labels = []

        # Batch evaluation
        dataset = torch.utils.data.TensorDataset(signals, labels)
        test_loader = torch.utils.data.DataLoader(dataset, batch_size=64, shuffle=False)

        with torch.no_grad():
            for batch_signals, batch_labels in test_loader:
                batch_signals = batch_signals.to(self.device)

                logits = model(batch_signals)
                _, predicted = torch.max(logits.data, 1)

                all_predictions.extend(predicted.cpu().numpy())
                all_labels.extend(batch_labels.numpy())

        # Calculate metrics
        accuracy = accuracy_score(all_labels, all_predictions)
        conf_matrix = confusion_matrix(all_labels, all_predictions)
        class_report = classification_report(all_labels, all_predictions, target_names=[
            'Normal', 'Inner', 'Ball', 'Outer'
        ])

        print(f"   ✅ {model_name} Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
        print(f"\n📈 Classification Report:")
        print(class_report)

        results = {
            'accuracy': accuracy,
            'confusion_matrix': conf_matrix,
            'classification_report': class_report,
            'predictions': all_predictions,
            'true_labels': all_labels
        }

        return results

    def compare_baseline_vs_enhanced(self, few_shot_domains, domain_info,
                                   generated_domains, test_data):
        """
        Baseline vs Enhanced 모델 성능 비교

        Returns:
            comparison_results: 비교 결과 dictionary
        """
        print("\n🥊 BASELINE vs ENHANCED COMPARISON")
        print("=" * 60)

        # Prepare training data
        baseline_data, enhanced_data = self.prepare_training_data(
            few_shot_domains, domain_info, generated_domains
        )

        # Train baseline model (Few=3 only)
        print("\n🔵 Training BASELINE Model (Few=3 only)")
        baseline_model, baseline_history = self.train_model(
            baseline_data, "Baseline", epochs=30
        )

        # Train enhanced model (Few + Generated)
        print("\n🟢 Training ENHANCED Model (Few + Generated)")
        enhanced_model, enhanced_history = self.train_model(
            enhanced_data, "Enhanced", epochs=30
        )

        # Evaluate on test data
        print("\n📊 EVALUATION ON UNSEEN DOMAINS")
        print("-" * 40)

        baseline_results = self.evaluate_model(baseline_model, test_data, "BASELINE")
        enhanced_results = self.evaluate_model(enhanced_model, test_data, "ENHANCED")

        # Performance comparison
        baseline_acc = baseline_results['accuracy']
        enhanced_acc = enhanced_results['accuracy']
        improvement = enhanced_acc - baseline_acc
        relative_improvement = improvement / baseline_acc * 100 if baseline_acc > 0 else 0

        print(f"\n🏆 FINAL COMPARISON:")
        print(f"   📍 Baseline (Few=3):     {baseline_acc:.4f} ({baseline_acc*100:.2f}%)")
        print(f"   🚀 Enhanced (Few+Gen):   {enhanced_acc:.4f} ({enhanced_acc*100:.2f}%)")
        print(f"   📈 Absolute improvement: +{improvement:.4f} (+{improvement*100:.2f}%)")
        print(f"   📊 Relative improvement: +{relative_improvement:.1f}%")

        # Success criteria
        success_threshold = 0.05  # 5% absolute improvement
        is_successful = improvement >= success_threshold

        if is_successful:
            print(f"   ✅ SUCCESS! Improvement > {success_threshold*100:.0f}% threshold")
        else:
            print(f"   ❌ Below threshold. Need > {success_threshold*100:.0f}% improvement")

        comparison_results = {
            'baseline_accuracy': baseline_acc,
            'enhanced_accuracy': enhanced_acc,
            'absolute_improvement': improvement,
            'relative_improvement': relative_improvement,
            'is_successful': is_successful,
            'baseline_results': baseline_results,
            'enhanced_results': enhanced_results,
            'baseline_history': baseline_history,
            'enhanced_history': enhanced_history
        }

        return comparison_results


if __name__ == "__main__":
    print("🎓 ConGen Fault Classifier Test")
    print("=" * 50)

    # This will be integrated with the main pipeline
    print("Ready for integration with DirectSignalOT pipeline!")