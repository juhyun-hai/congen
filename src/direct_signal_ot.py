"""
DirectSignalOT: Signal Space Direct Optimal Transport
Day 1 Implementation - Core Engine

Signal space에서 직접 OT 수행하여 Feature space 문제 해결
"""

import torch
import torch.nn.functional as F
import numpy as np
import warnings
warnings.filterwarnings('ignore')

class DirectSignalOT:
    """
    Signal space에서 직접 Optimal Transport 수행하는 핵심 클래스

    Features:
    - 올바른 displacement field 기반 interpolation
    - 안정적인 Sinkhorn algorithm
    - Signal downsampling/upsampling for efficiency
    """

    def __init__(self, reg=0.1, max_iter=100, tol=1e-6, downsample_dim=512):
        """
        Args:
            reg: Sinkhorn regularization parameter
            max_iter: Maximum Sinkhorn iterations
            tol: Convergence tolerance
            downsample_dim: Dimension for efficient computation
        """
        self.reg = reg
        self.max_iter = max_iter
        self.tol = tol
        self.downsample_dim = downsample_dim

        print(f"🚀 DirectSignalOT initialized:")
        print(f"   - Regularization: {reg}")
        print(f"   - Max iterations: {max_iter}")
        print(f"   - Downsample to: {downsample_dim} dims")

    def fast_sinkhorn(self, C):
        """
        안정적이고 빠른 Sinkhorn algorithm 구현

        Args:
            C: Cost matrix [n, m]

        Returns:
            transport_plan: Optimal transport plan [n, m]
        """
        n, m = C.shape
        device = C.device

        # Initialize in log space for numerical stability
        u = torch.zeros(n, device=device)
        v = torch.zeros(m, device=device)

        # Uniform marginals
        a = torch.ones(n, device=device) / n
        b = torch.ones(m, device=device) / m

        # Kernel matrix
        K = torch.exp(-C / self.reg)

        # Sinkhorn iterations
        for i in range(self.max_iter):
            u_prev = u.clone()

            # Update v
            Kv = K.T @ torch.exp(u)
            v = torch.log(b / (Kv + 1e-8))

            # Update u
            Ku = K @ torch.exp(v)
            u = torch.log(a / (Ku + 1e-8))

            # Check convergence
            if torch.norm(torch.exp(u) - torch.exp(u_prev)) < self.tol:
                print(f"   ✅ Sinkhorn converged in {i+1} iterations")
                break
        else:
            print(f"   ⚠️ Sinkhorn max iterations reached ({self.max_iter})")

        # Compute transport plan
        transport_plan = torch.exp(u.unsqueeze(1) + v.unsqueeze(0)) * K

        return transport_plan

    def compute_displacement_field(self, X, Y, transport_plan):
        """
        올바른 displacement field 계산

        Args:
            X: Source points [n, d]
            Y: Target points [m, d]
            transport_plan: Transport plan [n, m]

        Returns:
            displacement_field: [n, d]
        """
        n_points = X.shape[0]
        displacements = []

        for i in range(n_points):
            # Get transport weights for point i
            weights = transport_plan[i, :] + 1e-8  # numerical stability
            weights = weights / weights.sum()

            # Weighted average target position
            target_position = (weights.unsqueeze(1) * Y).sum(dim=0)

            # Displacement vector
            displacement = target_position - X[i]
            displacements.append(displacement)

        return torch.stack(displacements)

    def downsample_signals(self, signals, target_dim):
        """
        Signal downsampling for efficient OT computation

        Args:
            signals: [n_samples, signal_length]
            target_dim: Target dimension

        Returns:
            downsampled: [n_samples, target_dim]
        """
        if signals.shape[-1] <= target_dim:
            return signals

        # Adaptive average pooling
        downsampled = F.adaptive_avg_pool1d(
            signals.unsqueeze(1), target_dim
        ).squeeze(1)

        return downsampled

    def upsample_signals(self, signals, target_length):
        """
        Signal upsampling back to original length

        Args:
            signals: [n_samples, downsampled_dim]
            target_length: Original signal length

        Returns:
            upsampled: [n_samples, target_length]
        """
        if signals.shape[-1] == target_length:
            return signals

        # Linear interpolation
        upsampled = F.interpolate(
            signals.unsqueeze(1),
            size=target_length,
            mode='linear',
            align_corners=False
        ).squeeze(1)

        return upsampled

    def interpolate_signals(self, signals_A, signals_B, alpha=0.5):
        """
        Signal space에서 직접 OT interpolation 수행

        Args:
            signals_A: Source domain signals [n_A, signal_length]
            signals_B: Target domain signals [n_B, signal_length]
            alpha: Interpolation parameter (0=A, 1=B)

        Returns:
            interpolated_signals: [min(n_A, n_B), signal_length]
        """
        print(f"🔄 Signal interpolation: α={alpha:.2f}")
        print(f"   - Source A: {signals_A.shape}")
        print(f"   - Source B: {signals_B.shape}")

        original_length = signals_A.shape[-1]

        # Step 1: Downsample for efficiency
        signals_A_down = self.downsample_signals(signals_A, self.downsample_dim)
        signals_B_down = self.downsample_signals(signals_B, self.downsample_dim)

        print(f"   - Downsampled: {signals_A_down.shape}, {signals_B_down.shape}")

        # Step 2: Compute cost matrix
        C = torch.cdist(signals_A_down, signals_B_down, p=2) ** 2
        print(f"   - Cost matrix: {C.shape}")

        # Step 3: Optimal transport
        transport_plan = self.fast_sinkhorn(C)

        # Step 4: Compute displacement field
        displacement = self.compute_displacement_field(
            signals_A_down, signals_B_down, transport_plan
        )

        # Step 5: Interpolation with displacement
        interpolated_down = signals_A_down + alpha * displacement
        print(f"   - Interpolated shape: {interpolated_down.shape}")

        # Step 6: Upsample back to original length
        interpolated_signals = self.upsample_signals(interpolated_down, original_length)

        print(f"   ✅ Final interpolated: {interpolated_signals.shape}")

        return interpolated_signals

    def validate_signals(self, signals):
        """
        Basic signal validation

        Args:
            signals: Signal tensor

        Returns:
            is_valid: bool
        """
        if torch.isnan(signals).any():
            print("   ❌ NaN detected in signals")
            return False

        if torch.isinf(signals).any():
            print("   ❌ Inf detected in signals")
            return False

        if signals.std() < 1e-6:
            print("   ❌ Signal has no variation")
            return False

        print("   ✅ Signal validation passed")
        return True


class RapidDomainGenerator:
    """
    Few-shot signals로부터 17개 중간 도메인 빠르게 생성
    """

    def __init__(self, ot_interpolator=None):
        """
        Args:
            ot_interpolator: DirectSignalOT instance
        """
        self.ot_interpolator = ot_interpolator or DirectSignalOT()

        print("🏭 RapidDomainGenerator initialized")

    def generate_from_few_shot(self, few_shot_signals, labels=None):
        """
        Few=3 signals에서 Generated=17 signals 생성

        Args:
            few_shot_signals: List of 3 signal tensors [domain_A, domain_B, domain_C]
            labels: Optional labels for tracking

        Returns:
            generated_domains: List of 17 generated signal tensors
            generation_info: Metadata about generation process
        """
        print("\n🚀 Starting domain generation from Few=3 shots...")

        if len(few_shot_signals) != 3:
            raise ValueError(f"Expected 3 few-shot signals, got {len(few_shot_signals)}")

        signal_A, signal_B, signal_C = few_shot_signals

        # Validate inputs
        for i, sig in enumerate([signal_A, signal_B, signal_C]):
            if not self.ot_interpolator.validate_signals(sig):
                raise ValueError(f"Invalid signal in few_shot_signals[{i}]")

        generated_domains = []
        generation_info = {
            'source_shapes': [s.shape for s in few_shot_signals],
            'interpolation_steps': [],
            'total_generated': 0
        }

        print("📈 Generating interpolations...")

        # A-B interpolation (6 points)
        print("\n🔗 A-B interpolation:")
        for i, alpha in enumerate(np.linspace(0.1, 0.9, 6)):
            print(f"  Step {i+1}/6: α={alpha:.2f}")
            interp = self.ot_interpolator.interpolate_signals(signal_A, signal_B, alpha)
            generated_domains.append(interp)
            generation_info['interpolation_steps'].append(f"A-B_{alpha:.2f}")

        # B-C interpolation (6 points)
        print("\n🔗 B-C interpolation:")
        for i, alpha in enumerate(np.linspace(0.1, 0.9, 6)):
            print(f"  Step {i+1}/6: α={alpha:.2f}")
            interp = self.ot_interpolator.interpolate_signals(signal_B, signal_C, alpha)
            generated_domains.append(interp)
            generation_info['interpolation_steps'].append(f"B-C_{alpha:.2f}")

        # A-C interpolation (5 points)
        print("\n🔗 A-C interpolation:")
        for i, alpha in enumerate(np.linspace(0.2, 0.8, 5)):
            print(f"  Step {i+1}/5: α={alpha:.2f}")
            interp = self.ot_interpolator.interpolate_signals(signal_A, signal_C, alpha)
            generated_domains.append(interp)
            generation_info['interpolation_steps'].append(f"A-C_{alpha:.2f}")

        generation_info['total_generated'] = len(generated_domains)

        print(f"\n✅ Domain generation complete!")
        print(f"   - Generated: {len(generated_domains)} domains")
        print(f"   - Shape consistency: {all(d.shape == generated_domains[0].shape for d in generated_domains)}")

        return generated_domains, generation_info


def test_direct_signal_ot():
    """
    DirectSignalOT의 기본 동작 테스트
    """
    print("\n🧪 Testing DirectSignalOT...")

    # Create test signals
    torch.manual_seed(42)
    n_samples = 100
    signal_length = 4882  # MFPT signal length

    # Generate synthetic bearing fault signals
    t = torch.linspace(0, 1, signal_length)

    # Domain A: Low speed bearing (1000 RPM)
    freq_A = 16.67  # Hz (1000 RPM / 60)
    signals_A = []
    for i in range(n_samples):
        signal = 0.5 * torch.sin(2 * np.pi * freq_A * t) + \
                0.2 * torch.sin(2 * np.pi * 2 * freq_A * t) + \
                0.05 * torch.randn(signal_length)
        signals_A.append(signal)
    signals_A = torch.stack(signals_A)

    # Domain B: High speed bearing (1500 RPM)
    freq_B = 25.0  # Hz (1500 RPM / 60)
    signals_B = []
    for i in range(n_samples):
        signal = 0.7 * torch.sin(2 * np.pi * freq_B * t) + \
                0.3 * torch.sin(2 * np.pi * 2 * freq_B * t) + \
                0.05 * torch.randn(signal_length)
        signals_B.append(signal)
    signals_B = torch.stack(signals_B)

    print(f"📊 Test data generated:")
    print(f"   - Domain A: {signals_A.shape} @ {freq_A:.1f} Hz")
    print(f"   - Domain B: {signals_B.shape} @ {freq_B:.1f} Hz")

    # Initialize OT interpolator
    ot_interpolator = DirectSignalOT(
        reg=0.1,
        downsample_dim=256,  # Small for testing
        max_iter=50
    )

    # Test interpolation
    alpha = 0.5
    interpolated = ot_interpolator.interpolate_signals(signals_A, signals_B, alpha)

    print(f"\n📈 Interpolation results:")
    print(f"   - Input A RMS: {signals_A.std():.4f}")
    print(f"   - Input B RMS: {signals_B.std():.4f}")
    print(f"   - Interpolated RMS: {interpolated.std():.4f}")
    print(f"   - Expected RMS: {(signals_A.std() + signals_B.std()) / 2:.4f}")

    # Basic validation
    if ot_interpolator.validate_signals(interpolated):
        print("✅ Interpolation test PASSED")
        return True
    else:
        print("❌ Interpolation test FAILED")
        return False


if __name__ == "__main__":
    print("🚀 ConGen Day 1: DirectSignalOT Implementation")
    print("=" * 50)

    # Run tests
    success = test_direct_signal_ot()

    if success:
        print("\n🎉 Day 1 Core Implementation SUCCESS!")
        print("Ready for MFPT data integration...")
    else:
        print("\n💥 Issues detected. Need debugging...")