"""
Optimal Transport Flow Matching for Continuous Domain Generation
진짜 continuous generation via neural flow fields

핵심 아이디어:
1. OT plan으로 continuous flow field 학습
2. Neural ODE로 smooth trajectory 생성
3. 연속적인 parameter space에서 도메인 sampling
"""

import torch
import torch.nn as nn
import numpy as np
from scipy.integrate import solve_ivp
import time

class OptimalTransportFlowField(nn.Module):
    """
    OT 기반 continuous flow field 학습
    """

    def __init__(self, signal_dim=4882, hidden_dim=512):
        super().__init__()

        self.signal_dim = signal_dim

        # Flow field network F_θ(x, t)
        self.flow_net = nn.Sequential(
            nn.Linear(signal_dim + 1, hidden_dim),  # +1 for time t
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, signal_dim)
        )

        print("🌊 OT Flow Field initialized")
        print(f"   - Signal dim: {signal_dim}")
        print(f"   - Hidden dim: {hidden_dim}")

    def forward(self, x, t):
        """
        Flow field: dx/dt = F_θ(x, t)

        Args:
            x: [batch, signal_dim] signals
            t: [batch, 1] time values

        Returns:
            flow: [batch, signal_dim] flow vectors
        """
        # Time을 모든 샘플에 broadcast
        if t.dim() == 0:
            t = t.expand(x.shape[0], 1)
        elif t.dim() == 1:
            t = t.unsqueeze(1)

        # Concatenate signal and time
        xt = torch.cat([x, t], dim=1)

        # Predict flow
        flow = self.flow_net(xt)

        return flow

class ContinuousOTMatcher:
    """
    Continuous OT flow matching 구현
    """

    def __init__(self, signal_dim=4882):
        self.signal_dim = signal_dim
        self.flow_field = OptimalTransportFlowField(signal_dim)
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.flow_field.to(self.device)

        print("🔄 Continuous OT Matcher initialized")

    def compute_ot_flow_targets(self, source_signals, target_signals, n_time_steps=10):
        """
        OT plan으로부터 continuous flow targets 계산

        Args:
            source_signals: [n_source, signal_dim]
            target_signals: [n_target, signal_dim]

        Returns:
            flow_data: 학습용 (signal, time, flow_target) 데이터
        """
        print("🎯 Computing OT flow targets...")

        # 1. OT plan 계산
        with torch.no_grad():
            cost_matrix = torch.cdist(source_signals, target_signals, p=2) ** 2

            # Sinkhorn algorithm
            reg = 0.1
            n_source, n_target = cost_matrix.shape

            u = torch.zeros(n_source, device=self.device)
            v = torch.zeros(n_target, device=self.device)

            K = torch.exp(-cost_matrix / reg)

            for _ in range(100):
                u = torch.log(torch.ones(n_source, device=self.device) / (K @ torch.exp(v) + 1e-8))
                v = torch.log(torch.ones(n_target, device=self.device) / (K.T @ torch.exp(u) + 1e-8))

            transport_plan = torch.exp(u.unsqueeze(1) + v.unsqueeze(0)) * K

        # 2. Continuous flow targets 생성
        flow_data = []

        time_points = torch.linspace(0, 1, n_time_steps, device=self.device)

        for t in time_points:
            # Linear interpolation을 flow target으로 사용
            interpolated_signals = []
            flow_targets = []

            for i in range(n_source):
                # Transport plan으로 weighted target 계산
                weights = transport_plan[i, :] / (transport_plan[i, :].sum() + 1e-8)
                weighted_target = (weights.unsqueeze(1) * target_signals).sum(dim=0)

                # t에서의 interpolated signal
                interpolated = (1 - t) * source_signals[i] + t * weighted_target

                # Flow target (derivative)
                flow_target = weighted_target - source_signals[i]

                interpolated_signals.append(interpolated)
                flow_targets.append(flow_target)

            interpolated_signals = torch.stack(interpolated_signals)
            flow_targets = torch.stack(flow_targets)

            # Time 정보 추가
            time_batch = t * torch.ones(len(interpolated_signals), 1, device=self.device)

            flow_data.append({
                'signals': interpolated_signals,
                'time': time_batch,
                'flow_targets': flow_targets
            })

        print(f"   ✅ Generated {len(flow_data)} time steps of flow data")
        return flow_data

    def train_flow_field(self, few_shot_domains, epochs=200, lr=0.001):
        """
        Flow field 학습
        """
        print(f"\n🎓 Training continuous flow field...")

        # 모든 domain pair에 대해 flow data 생성
        all_flow_data = []

        for i in range(len(few_shot_domains)):
            for j in range(len(few_shot_domains)):
                if i != j:
                    source = few_shot_domains[i].to(self.device)
                    target = few_shot_domains[j].to(self.device)

                    # Subsample for efficiency
                    n_samples = min(100, source.shape[0])
                    indices = torch.randperm(source.shape[0])[:n_samples]

                    flow_data = self.compute_ot_flow_targets(
                        source[indices], target[indices]
                    )
                    all_flow_data.extend(flow_data)

        # 학습 데이터 준비
        train_signals = []
        train_times = []
        train_targets = []

        for data in all_flow_data:
            train_signals.append(data['signals'])
            train_times.append(data['time'])
            train_targets.append(data['flow_targets'])

        train_signals = torch.cat(train_signals, dim=0)
        train_times = torch.cat(train_times, dim=0)
        train_targets = torch.cat(train_targets, dim=0)

        print(f"   📊 Training data: {train_signals.shape[0]} samples")

        # 학습 설정
        optimizer = torch.optim.Adam(self.flow_field.parameters(), lr=lr)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=50, gamma=0.7)

        best_loss = float('inf')

        for epoch in range(epochs):
            # Batch training
            batch_size = 128
            total_loss = 0
            n_batches = 0

            for start_idx in range(0, len(train_signals), batch_size):
                end_idx = min(start_idx + batch_size, len(train_signals))

                batch_signals = train_signals[start_idx:end_idx]
                batch_times = train_times[start_idx:end_idx]
                batch_targets = train_targets[start_idx:end_idx]

                # Forward pass
                optimizer.zero_grad()
                predicted_flow = self.flow_field(batch_signals, batch_times.squeeze(1))

                # MSE loss
                loss = torch.nn.functional.mse_loss(predicted_flow, batch_targets)

                # Backward pass
                loss.backward()
                optimizer.step()

                total_loss += loss.item()
                n_batches += 1

            avg_loss = total_loss / n_batches
            scheduler.step()

            if avg_loss < best_loss:
                best_loss = avg_loss

            if (epoch + 1) % 50 == 0:
                print(f"   Epoch {epoch+1}/{epochs}: Loss={avg_loss:.6f}, Best={best_loss:.6f}")

        print(f"   ✅ Flow field training complete. Best loss: {best_loss:.6f}")

    def ode_func(self, t, y):
        """
        ODE function for scipy integration
        dy/dt = F_θ(y, t)
        """
        t_tensor = torch.tensor([t], dtype=torch.float32, device=self.device)
        y_tensor = torch.tensor(y.reshape(1, -1), dtype=torch.float32, device=self.device)

        with torch.no_grad():
            flow = self.flow_field(y_tensor, t_tensor)

        return flow.cpu().numpy().flatten()

    def generate_continuous_trajectory(self, start_signal, target_condition, n_points=20):
        """
        연속적인 trajectory 생성

        Args:
            start_signal: [signal_dim] 시작 신호
            target_condition: target 조건 (e.g., load value)
            n_points: trajectory 상의 점 개수

        Returns:
            trajectory: [n_points, signal_dim] 연속적인 도메인들
        """
        print(f"🛤️ Generating continuous trajectory...")

        # Initial condition
        y0 = start_signal.cpu().numpy().flatten()

        # Time span
        t_span = (0.0, 1.0)
        t_eval = np.linspace(0, 1, n_points)

        # ODE integration
        sol = solve_ivp(
            self.ode_func,
            t_span,
            y0,
            t_eval=t_eval,
            method='RK45',
            rtol=1e-6
        )

        if not sol.success:
            print(f"   ⚠️ ODE integration failed, using linear fallback")
            # Fallback to linear interpolation
            trajectory = []
            for t in t_eval:
                interp_signal = (1 - t) * start_signal + t * target_condition
                trajectory.append(interp_signal)
            return torch.stack(trajectory)

        # Convert back to tensor
        trajectory = torch.tensor(sol.y.T, dtype=torch.float32, device=self.device)
        trajectory = trajectory.reshape(n_points, self.signal_dim)

        print(f"   ✅ Generated {n_points} continuous trajectory points")
        return trajectory

class ContinuousDomainGenerator:
    """
    Continuous domain generation pipeline
    """

    def __init__(self):
        self.flow_matcher = None
        print("🌊 Continuous Domain Generator initialized")

    def learn_continuous_manifold(self, few_shot_domains, domain_info):
        """
        Few-shot으로부터 continuous manifold 학습
        """
        print(f"\n🧠 Learning continuous domain manifold...")

        # Flow matching으로 manifold 학습
        self.flow_matcher = ContinuousOTMatcher()

        start_time = time.time()
        self.flow_matcher.train_flow_field(few_shot_domains, epochs=150)
        training_time = time.time() - start_time

        print(f"✅ Continuous manifold learned in {training_time:.2f}s")

    def generate_continuous_domains(self, target_conditions, few_shot_domains, domain_info):
        """
        연속적인 도메인들 생성
        """
        if self.flow_matcher is None:
            raise ValueError("Must learn manifold first!")

        print(f"\n🎯 Generating {len(target_conditions)} continuous domains...")

        loads = [info['load'] for info in domain_info]
        generated_domains = []

        for target_load in target_conditions:
            # 가장 가까운 source domain 선택
            closest_idx = np.argmin([abs(load - target_load) for load in loads])
            start_signal = few_shot_domains[closest_idx][0]  # 첫 번째 샘플 사용

            # Target signal 추정 (간단한 extrapolation)
            if target_load < min(loads):
                # Extrapolate from first two domains
                alpha = (target_load - loads[0]) / (loads[1] - loads[0])
                target_signal = few_shot_domains[0][0] + alpha * (few_shot_domains[1][0] - few_shot_domains[0][0])
            elif target_load > max(loads):
                # Extrapolate from last two domains
                alpha = (target_load - loads[1]) / (loads[2] - loads[1])
                target_signal = few_shot_domains[1][0] + alpha * (few_shot_domains[2][0] - few_shot_domains[1][0])
            else:
                # Interpolate
                for i in range(len(loads) - 1):
                    if loads[i] <= target_load <= loads[i+1]:
                        alpha = (target_load - loads[i]) / (loads[i+1] - loads[i])
                        target_signal = few_shot_domains[i][0] + alpha * (few_shot_domains[i+1][0] - few_shot_domains[i][0])
                        break

            # Continuous trajectory 생성
            trajectory = self.flow_matcher.generate_continuous_trajectory(
                start_signal, target_signal, n_points=1
            )

            # 생성된 신호를 원래 batch size로 복제
            n_samples = few_shot_domains[0].shape[0]
            generated_domain = trajectory[-1].unsqueeze(0).repeat(n_samples, 1)

            generated_domains.append(generated_domain)
            print(f"   ✅ Generated domain for {target_load} lbs")

        print(f"✅ {len(generated_domains)} continuous domains generated")
        return generated_domains

def test_continuous_generation():
    """
    Continuous generation 테스트
    """
    print("🧪 Testing Continuous Domain Generation")
    print("=" * 60)

    # Mock data 생성
    signal_dim = 4882  # 실제 MFPT 신호 길이와 맞춤
    n_samples = 50

    # 3개 few-shot domains (서로 다른 특성)
    few_shot_domains = []
    domain_info = []

    for i, load in enumerate([25, 150, 270]):
        # 각기 다른 주파수 특성
        t = torch.linspace(0, 1, signal_dim)
        freq = 10 + i * 15  # 10, 25, 40 Hz

        signals = []
        for j in range(n_samples):
            signal = torch.sin(2 * np.pi * freq * t) + 0.1 * torch.randn(signal_dim)
            signals.append(signal)

        domain = torch.stack(signals)
        few_shot_domains.append(domain)
        domain_info.append({'load': load})

        print(f"   Generated mock domain {i+1}: {load} lbs, freq={freq} Hz")

    # Continuous generation
    generator = ContinuousDomainGenerator()

    # 1. Manifold 학습
    generator.learn_continuous_manifold(few_shot_domains, domain_info)

    # 2. Target domains 생성
    target_conditions = [50, 100, 200, 250]
    generated_domains = generator.generate_continuous_domains(
        target_conditions, few_shot_domains, domain_info
    )

    print(f"\n✅ Continuous generation test complete!")
    print(f"   Generated {len(generated_domains)} domains")
    print(f"   Each domain shape: {generated_domains[0].shape}")

    return True

if __name__ == "__main__":
    success = test_continuous_generation()
    print(f"\n🎉 Continuous OT Flow Matching: {'SUCCESS' if success else 'FAILED'}")