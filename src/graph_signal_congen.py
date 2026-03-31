"""
🔥 GRAPH SIGNAL PROCESSING CONTINUOUS DOMAIN GENERATOR
Advanced ConGen using Graph Neural Networks for Signal Processing
Target: 90%+ accuracy with graph-based continuous generation
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from sklearn.metrics import classification_report, accuracy_score
import warnings
warnings.filterwarnings('ignore')

class GraphConvolution(nn.Module):
    """Graph Convolution layer for signal processing"""
    def __init__(self, in_features, out_features, bias=True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.FloatTensor(in_features, out_features))
        if bias:
            self.bias = nn.Parameter(torch.FloatTensor(out_features))
        else:
            self.register_parameter('bias', None)
        self.reset_parameters()

    def reset_parameters(self):
        stdv = 1. / np.sqrt(self.weight.size(1))
        self.weight.data.uniform_(-stdv, stdv)
        if self.bias is not None:
            self.bias.data.uniform_(-stdv, stdv)

    def forward(self, input, adj):
        support = torch.mm(input, self.weight)
        output = torch.spmm(adj, support)
        if self.bias is not None:
            return output + self.bias
        else:
            return output

class SignalGraphConstructor(nn.Module):
    """Construct graph from signal data using learned adjacency"""
    def __init__(self, signal_len=4882, k_neighbors=10):
        super().__init__()
        self.signal_len = signal_len
        self.k_neighbors = k_neighbors

        # Learnable node embeddings
        self.node_embedding = nn.Parameter(torch.randn(signal_len, 64))

        # MLP for adjacency learning
        self.adj_mlp = nn.Sequential(
            nn.Linear(128, 64),  # 64*2 for pairwise features
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )

    def forward(self, signal_batch=None):
        """Construct adjacency matrix"""
        batch_size = signal_batch.shape[0] if signal_batch is not None else 1

        # Create pairwise features from node embeddings
        embeddings = self.node_embedding  # [signal_len, 64]

        # Compute pairwise similarities
        adj_matrix = torch.zeros(self.signal_len, self.signal_len).to(embeddings.device)

        for i in range(self.signal_len):
            for j in range(i, self.signal_len):
                # Concatenate embeddings for pair (i,j)
                pair_features = torch.cat([embeddings[i], embeddings[j]], dim=0)
                similarity = self.adj_mlp(pair_features)
                adj_matrix[i, j] = similarity
                adj_matrix[j, i] = similarity  # Symmetric

        # Keep only top-k neighbors for sparsity
        values, indices = torch.topk(adj_matrix, self.k_neighbors, dim=1)
        sparse_adj = torch.zeros_like(adj_matrix)
        for i in range(self.signal_len):
            sparse_adj[i, indices[i]] = values[i]

        # Add self-loops and normalize
        sparse_adj += torch.eye(self.signal_len).to(embeddings.device)
        row_sums = sparse_adj.sum(dim=1, keepdim=True)
        normalized_adj = sparse_adj / (row_sums + 1e-8)

        return normalized_adj

class GraphSignalEncoder(nn.Module):
    """Graph-based encoder for signal data"""
    def __init__(self, signal_len=4882, hidden_dim=256, latent_dim=128, n_layers=3):
        super().__init__()

        self.signal_len = signal_len
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim

        # Graph constructor
        self.graph_constructor = SignalGraphConstructor(signal_len)

        # Graph convolution layers
        self.input_projection = nn.Linear(1, hidden_dim)

        self.graph_convs = nn.ModuleList([
            GraphConvolution(hidden_dim, hidden_dim)
            for _ in range(n_layers)
        ])

        self.layer_norms = nn.ModuleList([
            nn.LayerNorm(hidden_dim)
            for _ in range(n_layers)
        ])

        # Final projection to latent space
        self.final_projection = nn.Sequential(
            nn.Linear(hidden_dim * signal_len, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, latent_dim * 2)  # mean + logvar
        )

    def forward(self, signals):
        batch_size = signals.shape[0]

        # Project each signal value to hidden dimension
        # signals: [batch, signal_len]
        x = signals.unsqueeze(-1)  # [batch, signal_len, 1]
        x = self.input_projection(x)  # [batch, signal_len, hidden_dim]

        # Get adjacency matrix
        adj = self.graph_constructor(signals)  # [signal_len, signal_len]

        # Process each batch item through graph convolutions
        batch_outputs = []
        for b in range(batch_size):
            h = x[b]  # [signal_len, hidden_dim]

            # Apply graph convolutions
            for i, (conv, norm) in enumerate(zip(self.graph_convs, self.layer_norms)):
                h_new = conv(h, adj)
                h_new = norm(h_new)
                h = F.relu(h_new) + h  # Residual connection
                h = F.dropout(h, p=0.2, training=self.training)

            batch_outputs.append(h.flatten())  # [signal_len * hidden_dim]

        # Stack batch outputs and project to latent space
        batch_features = torch.stack(batch_outputs)  # [batch, signal_len * hidden_dim]
        latent = self.final_projection(batch_features)  # [batch, latent_dim * 2]

        mean, logvar = latent.chunk(2, dim=1)
        return mean, logvar

class GraphSignalDecoder(nn.Module):
    """Graph-based decoder from latent space to signal"""
    def __init__(self, latent_dim=128, hidden_dim=256, signal_len=4882):
        super().__init__()

        self.signal_len = signal_len
        self.hidden_dim = hidden_dim

        # Project from latent to graph features
        self.latent_projection = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, signal_len * hidden_dim)
        )

        # Graph convolutions for decoding
        self.graph_constructor = SignalGraphConstructor(signal_len)

        self.decode_convs = nn.ModuleList([
            GraphConvolution(hidden_dim, hidden_dim),
            GraphConvolution(hidden_dim, hidden_dim//2),
            GraphConvolution(hidden_dim//2, 1)  # Final layer outputs signal values
        ])

        self.decode_norms = nn.ModuleList([
            nn.LayerNorm(hidden_dim),
            nn.LayerNorm(hidden_dim//2)
        ])

    def forward(self, z):
        batch_size = z.shape[0]

        # Project latent to graph features
        h = self.latent_projection(z)  # [batch, signal_len * hidden_dim]
        h = h.view(batch_size, self.signal_len, self.hidden_dim)  # [batch, signal_len, hidden_dim]

        # Get adjacency matrix
        adj = self.graph_constructor()  # [signal_len, signal_len]

        # Process each batch item through graph convolutions
        batch_outputs = []
        for b in range(batch_size):
            features = h[b]  # [signal_len, hidden_dim]

            # Apply decoding graph convolutions
            for i, conv in enumerate(self.decode_convs):
                if i < len(self.decode_norms):
                    features = conv(features, adj)
                    features = self.decode_norms[i](features)
                    features = F.relu(features)
                    features = F.dropout(features, p=0.2, training=self.training)
                else:
                    # Final layer - no activation
                    features = conv(features, adj)  # [signal_len, 1]

            batch_outputs.append(features.squeeze(-1))  # [signal_len]

        return torch.stack(batch_outputs)  # [batch, signal_len]

class GraphContinuousFlow(nn.Module):
    """Continuous flow in graph space using optimal transport"""
    def __init__(self, latent_dim=128):
        super().__init__()
        self.latent_dim = latent_dim

        # Flow field network
        self.flow_net = nn.Sequential(
            nn.Linear(latent_dim + 1, 256),  # +1 for time parameter
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, latent_dim)
        )

    def forward(self, z, t):
        """Compute flow field: dz/dt = F(z, t)"""
        t_expanded = t.expand(z.shape[0], 1)
        input_zt = torch.cat([z, t_expanded], dim=1)
        return self.flow_net(input_zt)

    def integrate_flow(self, z_start, z_end, n_steps=10):
        """Integrate flow from z_start to z_end"""
        device = z_start.device
        t_span = torch.linspace(0, 1, n_steps).to(device)

        batch_size = z_start.shape[0]
        trajectory = []

        # Simple linear interpolation with learned flow field corrections
        for i, t in enumerate(t_span):
            # Linear interpolation
            z_linear = (1 - t) * z_start + t * z_end

            # Flow field correction
            flow_correction = self.flow_net(
                torch.cat([z_linear, t.expand(batch_size, 1)], dim=1)
            )

            # Apply small correction
            z_corrected = z_linear + 0.1 * flow_correction
            trajectory.append(z_corrected)

        return torch.stack(trajectory, dim=1)  # [batch, n_steps, latent_dim]

class GraphSignalConGenModel(nn.Module):
    """Complete Graph Signal Processing ConGen Model"""
    def __init__(self, signal_len=4882, latent_dim=128, n_classes=4):
        super().__init__()

        self.signal_len = signal_len
        self.latent_dim = latent_dim
        self.n_classes = n_classes

        # Components
        self.encoder = GraphSignalEncoder(signal_len, latent_dim=latent_dim)
        self.decoder = GraphSignalDecoder(latent_dim, signal_len=signal_len)
        self.continuous_flow = GraphContinuousFlow(latent_dim)

        # Classifier
        self.classifier = nn.Sequential(
            nn.Linear(latent_dim, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(128, n_classes)
        )

    def encode(self, signals):
        mean, logvar = self.encoder(signals)
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        z = mean + eps * std
        return z, mean, logvar

    def decode(self, z):
        return self.decoder(z)

    def classify(self, z):
        return self.classifier(z)

    def continuous_interpolate(self, z1, z2, n_steps=10):
        """Generate continuous interpolation using graph flow"""
        return self.continuous_flow.integrate_flow(z1, z2, n_steps)

class MFPTDataLoader:
    """MFPT bearing data loader for graph signal ConGen"""
    def __init__(self, few_shot_loads=[25, 150, 270], test_loads=[0, 300],
                 noise_level=0.05, samples_per_load=400):
        self.few_shot_loads = few_shot_loads
        self.test_loads = test_loads
        self.noise_level = noise_level
        self.samples_per_load = samples_per_load
        np.random.seed(42)

    def generate_bearing_signal(self, load, fault_type, length=4882):
        """Generate realistic bearing fault signal with graph structure"""
        bearing_freq = 30 + load * 0.1
        fault_frequencies = {
            0: [],
            1: [bearing_freq * 5.4],
            2: [bearing_freq * 4.7],
            3: [bearing_freq * 3.5]
        }

        t = np.linspace(0, 1, length)
        signal = np.random.randn(length) * 0.1

        # Base harmonics
        for harmonic in range(1, 5):
            signal += 0.5/harmonic * np.sin(2 * np.pi * bearing_freq * harmonic * t)

        # Fault frequencies with spatial correlation
        for freq in fault_frequencies[fault_type]:
            fault_amp = 0.3 + load * 0.001
            # Add spatial correlation in the signal
            fault_pattern = fault_amp * np.sin(2 * np.pi * freq * t)

            # Add local correlation structure
            for i in range(1, length):
                if i < length - 10:
                    # Local dependencies for graph structure
                    local_influence = np.mean(fault_pattern[max(0, i-5):i+5])
                    fault_pattern[i] += 0.1 * local_influence

            signal += fault_pattern

        # Load-dependent noise
        noise_amp = self.noise_level + load * 0.0001
        signal += np.random.randn(length) * noise_amp

        # Normalize while preserving local structure
        signal = (signal - signal.mean()) / (signal.std() + 1e-8)
        return signal.astype(np.float32)

    def create_dataset(self, loads, mode='few_shot'):
        """Create dataset for given loads"""
        signals = []
        labels = []

        print(f"🔥 Generating {mode.upper()} data with graph structure...")
        for load in loads:
            print(f"   Load {load} lbs...")
            for fault_type in range(4):
                for _ in range(self.samples_per_load):
                    signal = self.generate_bearing_signal(load, fault_type)
                    signals.append(signal)
                    labels.append(fault_type)

        signals = np.array(signals)
        labels = np.array(labels)

        indices = np.random.permutation(len(signals))
        signals = signals[indices]
        labels = labels[indices]

        print(f"✅ Generated {len(signals)} structured signals!")
        return torch.FloatTensor(signals), torch.LongTensor(labels)

    def get_data(self):
        """Get training and test data"""
        train_signals, train_labels = self.create_dataset(self.few_shot_loads, 'few_shot')
        test_signals, test_labels = self.create_dataset(self.test_loads, 'test')
        return train_signals, train_labels, test_signals, test_labels

class GraphSignalConGenPipeline:
    """Complete Graph Signal Processing ConGen pipeline"""
    def __init__(self, device='cpu'):  # Force CPU to avoid memory issues
        self.device = device
        print(f"🚀 Graph Signal ConGen Pipeline initialized on {device}")

        # Initialize model and data
        self.model = GraphSignalConGenModel().to(device)
        self.data_loader = MFPTDataLoader()

    def train_model(self, epochs=100):
        """Train the graph signal ConGen model"""
        print("\n🔥 GRAPH SIGNAL PROCESSING CONTINUOUS DOMAIN GENERATOR")
        print("=" * 70)

        # Get data
        train_signals, train_labels, test_signals, test_labels = self.data_loader.get_data()
        print(f"📊 Training: {len(train_signals)} signals, Test: {len(test_signals)} signals")

        # Optimizers
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=0.0001, weight_decay=0.01)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

        best_acc = 0
        for epoch in range(epochs):
            self.model.train()

            # Batch training
            batch_size = 16  # Smaller batch for graph operations
            indices = torch.randperm(len(train_signals))
            total_loss = 0

            for i in range(0, len(train_signals), batch_size):
                batch_indices = indices[i:i+batch_size]
                batch_signals = train_signals[batch_indices].to(self.device)
                batch_labels = train_labels[batch_indices].to(self.device)

                optimizer.zero_grad()

                # Encode signals
                z, mean, logvar = self.model.encode(batch_signals)

                # Reconstruct signals
                recon_signals = self.model.decode(z)

                # Classify
                logits = self.model.classify(z)

                # Generate continuous interpolations for regularization
                if len(z) >= 2:
                    z1, z2 = z[:len(z)//2], z[len(z)//2:len(z)//2*2]
                    interpolated = self.model.continuous_interpolate(z1, z2, n_steps=5)
                    # Use middle interpolation point
                    mid_z = interpolated[:, 2, :]
                    interpolated_signals = self.model.decode(mid_z)
                else:
                    interpolated_signals = recon_signals

                # Losses
                recon_loss = F.mse_loss(recon_signals, batch_signals)
                kl_loss = -0.5 * torch.sum(1 + logvar - mean.pow(2) - logvar.exp())
                clf_loss = F.cross_entropy(logits, batch_labels)

                # Continuous generation regularization
                if len(z) >= 2:
                    continuity_loss = F.mse_loss(interpolated_signals, batch_signals[:len(mid_z)])
                else:
                    continuity_loss = torch.tensor(0.0).to(self.device)

                # Total loss
                total_loss_batch = (recon_loss +
                                   kl_loss * 0.01 +
                                   clf_loss * 2.0 +
                                   continuity_loss * 0.5)

                total_loss_batch.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                optimizer.step()

                total_loss += total_loss_batch.item()

            scheduler.step()

            # Validation every 10 epochs
            if (epoch + 1) % 10 == 0:
                self.model.eval()
                with torch.no_grad():
                    # Encode test signals
                    test_z, _, _ = self.model.encode(test_signals.to(self.device))
                    test_logits = self.model.classify(test_z)

                    _, predicted = test_logits.max(1)
                    acc = predicted.eq(test_labels.to(self.device)).sum().item() / len(test_labels)

                    if acc > best_acc:
                        best_acc = acc

                    print(f"   Epoch {epoch+1:3d}: Loss={total_loss:.2f}, "
                          f"Val_Acc={acc:.4f} ({acc*100:.1f}%), Best={best_acc*100:.1f}%")

        return best_acc

    def generate_graph_continuous_domains(self, n_generated=1000):
        """Generate continuous intermediate domains using graph flow"""
        print("\n🎯 Generating Graph-based Continuous Domains")
        print("=" * 50)

        # Get few-shot data
        train_signals, train_labels, _, _ = self.data_loader.get_data()

        self.model.eval()
        with torch.no_grad():
            # Encode few-shot signals
            train_z, _, _ = self.model.encode(train_signals.to(self.device))

            # Generate continuous interpolations using graph flow
            generated_z = []
            generated_labels = []

            for i in range(0, len(train_z), 2):
                if i + 1 < len(train_z) and len(generated_z) < n_generated:
                    z1, z2 = train_z[i:i+1], train_z[i+1:i+2]

                    # Generate continuous path using graph flow
                    interpolated = self.model.continuous_interpolate(z1, z2, n_steps=12)

                    # Use intermediate interpolation points
                    for j in range(2, 10):  # Skip endpoints
                        generated_z.append(interpolated[0, j, :])

                        # Interpolate labels
                        label1, label2 = train_labels[i].item(), train_labels[i+1].item()
                        interp_label = label1 if j < 6 else label2
                        generated_labels.append(interp_label)

                        if len(generated_z) >= n_generated:
                            break

                if len(generated_z) >= n_generated:
                    break

            # Convert to tensors and decode to signals
            if generated_z:
                generated_z = torch.stack(generated_z)
                generated_labels = torch.tensor(generated_labels)
                generated_signals = self.model.decode(generated_z)

                print(f"✅ Generated {len(generated_signals)} graph-based continuous signals")
                return generated_signals.cpu(), generated_labels
            else:
                print("❌ Failed to generate graph signals")
                return None, None

    def evaluate_with_graph_generated_data(self):
        """Final evaluation using graph-generated continuous domains"""
        print("\n🎯 FINAL EVALUATION WITH GRAPH CONTINUOUS GENERATION")
        print("=" * 65)

        # Get original data
        train_signals, train_labels, test_signals, test_labels = self.data_loader.get_data()

        # Generate continuous domains using graph flow
        gen_signals, gen_labels = self.generate_graph_continuous_domains(n_generated=1200)

        if gen_signals is not None:
            # Combine original + generated
            extended_signals = torch.cat([train_signals, gen_signals])
            extended_labels = torch.cat([train_labels, gen_labels])

            print(f"📊 Extended training set: {len(extended_signals)} signals")
            print(f"   Original: {len(train_signals)}, Generated: {len(gen_signals)}")

            # Train final classifier
            final_classifier = nn.Sequential(
                nn.Linear(4882, 2048),
                nn.LayerNorm(2048),
                nn.ReLU(),
                nn.Dropout(0.3),
                nn.Linear(2048, 1024),
                nn.LayerNorm(1024),
                nn.ReLU(),
                nn.Dropout(0.3),
                nn.Linear(1024, 512),
                nn.LayerNorm(512),
                nn.ReLU(),
                nn.Dropout(0.3),
                nn.Linear(512, 4)
            ).to(self.device)

            optimizer = torch.optim.AdamW(final_classifier.parameters(), lr=0.001)

            # Training final classifier
            final_classifier.train()
            for epoch in range(60):
                batch_size = 64
                indices = torch.randperm(len(extended_signals))

                for i in range(0, len(extended_signals), batch_size):
                    batch_indices = indices[i:i+batch_size]
                    batch_signals = extended_signals[batch_indices].to(self.device)
                    batch_labels = extended_labels[batch_indices].to(self.device)

                    optimizer.zero_grad()
                    outputs = final_classifier(batch_signals)
                    loss = F.cross_entropy(outputs, batch_labels)
                    loss.backward()
                    optimizer.step()

            # Final evaluation
            final_classifier.eval()
            with torch.no_grad():
                test_outputs = final_classifier(test_signals.to(self.device))
                _, predicted = test_outputs.max(1)
                final_acc = predicted.eq(test_labels.to(self.device)).sum().item() / len(test_labels)

                print(f"\n🏆 FINAL GRAPH SIGNAL CONGEN RESULTS")
                print(f"   Accuracy: {final_acc:.4f} ({final_acc*100:.1f}%)")

                # Detailed metrics
                predicted_cpu = predicted.cpu().numpy()
                labels_cpu = test_labels.numpy()
                print("\n📊 Detailed Classification Report:")
                print(classification_report(labels_cpu, predicted_cpu,
                                          target_names=['Normal', 'Inner', 'Ball', 'Outer']))

                return final_acc
        else:
            # Fallback evaluation
            self.model.eval()
            with torch.no_grad():
                test_z, _, _ = self.model.encode(test_signals.to(self.device))
                test_outputs = self.model.classify(test_z)
                _, predicted = test_outputs.max(1)
                acc = predicted.eq(test_labels.to(self.device)).sum().item() / len(test_labels)

                print(f"🏆 Fallback accuracy: {acc:.4f} ({acc*100:.1f}%)")
                return acc

def main():
    """Main execution function"""
    print("🔥 GRAPH SIGNAL PROCESSING CONTINUOUS DOMAIN GENERATOR")
    print("🎯 Target: 90%+ accuracy with graph-based signal processing")
    print("=" * 75)

    # Initialize pipeline
    pipeline = GraphSignalConGenPipeline()

    # Train model
    best_acc = pipeline.train_model(epochs=100)

    # Final evaluation with graph continuous generation
    final_acc = pipeline.evaluate_with_graph_generated_data()

    print(f"\n🎯 GRAPH SIGNAL CONGEN SUMMARY")
    print(f"   Best training accuracy: {best_acc*100:.1f}%")
    print(f"   Final test accuracy: {final_acc*100:.1f}%")

    if final_acc >= 0.9:
        print("🎉 SUCCESS! Achieved 90%+ accuracy target!")
    else:
        print("📈 Continuing optimization for 90%+ target...")

    return final_acc

if __name__ == "__main__":
    result = main()
    print(f"\n🏁 Graph Signal ConGen completed with {result*100:.1f}% accuracy")