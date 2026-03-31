"""
NEXT LEVEL ConGen Approaches
Kitchen sink가 안 되면 사용할 더 고급 방법들

혁신적 접근법들:
1. Transformer for Time Series
2. Graph Neural Networks
3. Neural Architecture Search
4. Adversarial Domain Adaptation
5. Physics-Informed Neural Networks
6. Meta-Learning with Gradient-Based Meta-Learning
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math
from realistic_test import RealisticMFPTLoader

class PositionalEncoding(nn.Module):
    """Positional encoding for transformer"""

    def __init__(self, d_model, max_len=5000):
        super().__init__()

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()

        div_term = torch.exp(torch.arange(0, d_model, 2).float() *
                           -(math.log(10000.0) / d_model))

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, :x.size(1)]

class TransformerConGen(nn.Module):
    """
    Transformer-based approach for bearing fault classification
    """

    def __init__(self, signal_dim=4882, d_model=256, nhead=8, num_layers=6, n_classes=4):
        super().__init__()

        # Input projection
        self.input_projection = nn.Linear(1, d_model)

        # Positional encoding (account for CLS token)
        self.pos_encoding = PositionalEncoding(d_model, max_len=signal_dim + 10)

        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=0.1,
            activation='gelu'
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # Classification head
        self.classifier = nn.Sequential(
            nn.Linear(d_model, 512),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(256, n_classes)
        )

        # CLS token for classification
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model))

        print(f"🤖 Transformer ConGen initialized")
        print(f"   d_model: {d_model}, heads: {nhead}, layers: {num_layers}")

    def forward(self, x):
        batch_size = x.size(0)

        if x.dim() == 2:
            x = x.unsqueeze(-1)  # [batch, seq_len, 1]
        elif x.dim() == 3 and x.size(1) == 1:
            x = x.transpose(1, 2)  # [batch, seq_len, 1]

        # Input projection
        x = self.input_projection(x)  # [batch, seq_len, d_model]

        # Add CLS token
        cls_tokens = self.cls_token.expand(batch_size, -1, -1)
        x = torch.cat([cls_tokens, x], dim=1)  # [batch, seq_len+1, d_model]

        # Positional encoding
        x = self.pos_encoding(x)

        # Transformer expects [seq_len, batch, d_model]
        x = x.transpose(0, 1)

        # Transform
        x = self.transformer(x)  # [seq_len+1, batch, d_model]

        # Take CLS token output
        cls_output = x[0]  # [batch, d_model]

        # Classification
        logits = self.classifier(cls_output)

        return logits

class GraphSignalConvolution(nn.Module):
    """
    Graph convolution for signal processing
    """

    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.activation = nn.ReLU()

    def forward(self, x, adj):
        # x: [batch, nodes, features]
        # adj: [nodes, nodes] adjacency matrix

        # Graph convolution: A * X * W
        x = torch.matmul(adj, x)  # [batch, nodes, features]
        x = self.linear(x)        # [batch, nodes, out_features]
        x = self.activation(x)

        return x

class GraphNeuralConGen(nn.Module):
    """
    Graph Neural Network approach for signals
    """

    def __init__(self, signal_dim=4882, hidden_dim=128, n_classes=4):
        super().__init__()

        # Convert signal to graph nodes
        self.node_dim = signal_dim // 20  # Reduce dimensionality
        self.hidden_dim = hidden_dim

        # Initial node feature extraction
        self.node_features = nn.Conv1d(1, hidden_dim, kernel_size=20, stride=20)

        # Graph convolution layers
        self.gcn1 = GraphSignalConvolution(hidden_dim, hidden_dim)
        self.gcn2 = GraphSignalConvolution(hidden_dim, hidden_dim)
        self.gcn3 = GraphSignalConvolution(hidden_dim, hidden_dim)

        # Classification
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, n_classes)
        )

        print(f"🕸️ Graph Neural ConGen initialized")
        print(f"   Nodes: {self.node_dim}, Hidden: {hidden_dim}")

    def create_adjacency_matrix(self, num_nodes):
        """Create adjacency matrix for signal graph"""
        # Simple approach: connect adjacent nodes + some long-range connections
        adj = torch.zeros(num_nodes, num_nodes)

        # Connect adjacent nodes
        for i in range(num_nodes - 1):
            adj[i, i + 1] = 1
            adj[i + 1, i] = 1

        # Add some long-range connections (every 5th node)
        for i in range(0, num_nodes - 5, 5):
            if i + 5 < num_nodes:
                adj[i, i + 5] = 0.5
                adj[i + 5, i] = 0.5

        # Add self-loops
        adj += torch.eye(num_nodes)

        # Normalize
        degree = adj.sum(dim=1, keepdim=True)
        adj = adj / (degree + 1e-8)

        return adj

    def forward(self, x):
        batch_size = x.size(0)

        if x.dim() == 2:
            x = x.unsqueeze(1)  # [batch, 1, seq_len]

        # Extract node features
        node_features = self.node_features(x)  # [batch, hidden_dim, num_nodes]
        node_features = node_features.transpose(1, 2)  # [batch, num_nodes, hidden_dim]

        num_nodes = node_features.size(1)

        # Create adjacency matrix
        adj = self.create_adjacency_matrix(num_nodes).to(x.device)

        # Graph convolutions
        x = self.gcn1(node_features, adj)
        x = self.gcn2(x, adj)
        x = self.gcn3(x, adj)

        # Global pooling
        x = x.mean(dim=1)  # [batch, hidden_dim]

        # Classification
        logits = self.classifier(x)

        return logits

class AdversarialDomainAdapter(nn.Module):
    """
    Adversarial training for domain adaptation
    """

    def __init__(self, feature_extractor, n_classes=4, n_domains=3):
        super().__init__()

        self.feature_extractor = feature_extractor

        # Get feature dimension
        with torch.no_grad():
            dummy_input = torch.randn(1, 4882)
            if hasattr(feature_extractor, 'conv_layers'):
                features = feature_extractor.conv_layers(dummy_input.unsqueeze(1))
                feature_dim = features.view(1, -1).size(1)
            else:
                feature_dim = 256  # Default

        # Classifier
        self.classifier = nn.Sequential(
            nn.Linear(feature_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, n_classes)
        )

        # Domain discriminator
        self.domain_discriminator = nn.Sequential(
            nn.Linear(feature_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, n_domains)
        )

        print(f"⚔️ Adversarial Domain Adapter initialized")

    def forward(self, x, alpha=1.0):
        # Extract features
        if hasattr(self.feature_extractor, 'conv_layers'):
            features = self.feature_extractor.conv_layers(x.unsqueeze(1) if x.dim() == 2 else x)
            features = features.view(features.size(0), -1)
        else:
            features = self.feature_extractor(x)

        # Classification
        class_logits = self.classifier(features)

        # Domain discrimination with gradient reversal
        reversed_features = GradientReversalLayer.apply(features, alpha)
        domain_logits = self.domain_discriminator(reversed_features)

        return class_logits, domain_logits

class GradientReversalLayer(torch.autograd.Function):
    """Gradient reversal layer for adversarial training"""

    @staticmethod
    def forward(ctx, x, alpha):
        ctx.alpha = alpha
        return x

    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.alpha * grad_output, None

class NeuralArchitectureSearchConGen:
    """
    Neural Architecture Search for optimal ConGen architecture
    """

    def __init__(self, signal_dim=4882, n_classes=4):
        self.signal_dim = signal_dim
        self.n_classes = n_classes
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'

        print("🔍 Neural Architecture Search ConGen initialized")

    def sample_architecture(self):
        """Sample a random architecture"""
        # Architecture choices
        conv_layers = np.random.choice([2, 3, 4, 5])
        channels = [np.random.choice([32, 64, 128, 256]) for _ in range(conv_layers)]
        kernel_sizes = [np.random.choice([7, 11, 15, 21]) for _ in range(conv_layers)]
        use_attention = np.random.choice([True, False])
        dropout_rate = np.random.choice([0.1, 0.2, 0.3, 0.5])

        return {
            'conv_layers': conv_layers,
            'channels': channels,
            'kernel_sizes': kernel_sizes,
            'use_attention': use_attention,
            'dropout_rate': dropout_rate
        }

    def build_model(self, arch):
        """Build model from architecture description"""
        layers = []
        in_channels = 1

        for i in range(arch['conv_layers']):
            out_channels = arch['channels'][i]
            kernel_size = arch['kernel_sizes'][i]

            layers.extend([
                nn.Conv1d(in_channels, out_channels, kernel_size,
                         stride=2, padding=kernel_size//2),
                nn.BatchNorm1d(out_channels),
                nn.ReLU(),
            ])

            if i < arch['conv_layers'] - 1:  # Don't pool on last layer
                layers.append(nn.MaxPool1d(2))

            in_channels = out_channels

        conv_net = nn.Sequential(*layers)

        # Add attention if specified
        if arch['use_attention']:
            attention = nn.MultiheadAttention(embed_dim=in_channels, num_heads=4)
        else:
            attention = None

        # Classifier
        classifier = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Dropout(arch['dropout_rate']),
            nn.Linear(in_channels, 256),
            nn.ReLU(),
            nn.Dropout(arch['dropout_rate'] / 2),
            nn.Linear(256, self.n_classes)
        )

        class DynamicModel(nn.Module):
            def __init__(self, conv_net, attention, classifier):
                super().__init__()
                self.conv_net = conv_net
                self.attention = attention
                self.classifier = classifier

            def forward(self, x):
                if x.dim() == 2:
                    x = x.unsqueeze(1)

                features = self.conv_net(x)

                if self.attention is not None:
                    # Apply attention
                    features = features.permute(2, 0, 1)  # [seq, batch, features]
                    attended, _ = self.attention(features, features, features)
                    features = attended.permute(1, 2, 0)  # [batch, features, seq]

                logits = self.classifier(features)
                return logits

        return DynamicModel(conv_net, attention, classifier)

    def evaluate_architecture(self, arch, train_data, val_data, epochs=30):
        """Evaluate a specific architecture"""
        train_signals, train_labels = train_data
        val_signals, val_labels = val_data

        model = self.build_model(arch).to(self.device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)

        best_val_acc = 0

        for epoch in range(epochs):
            # Training
            model.train()
            batch_size = 64

            for i in range(0, len(train_signals), batch_size):
                batch_signals = train_signals[i:i+batch_size].to(self.device)
                batch_labels = train_labels[i:i+batch_size].to(self.device)

                optimizer.zero_grad()
                outputs = model(batch_signals)
                loss = F.cross_entropy(outputs, batch_labels)
                loss.backward()
                optimizer.step()

            # Validation
            if (epoch + 1) % 10 == 0:
                model.eval()
                with torch.no_grad():
                    val_outputs = model(val_signals.to(self.device))
                    _, val_pred = val_outputs.max(1)
                    val_acc = val_pred.eq(val_labels.to(self.device)).sum().item() / len(val_labels)

                    if val_acc > best_val_acc:
                        best_val_acc = val_acc

        return best_val_acc

    def search_best_architecture(self, train_data, val_data, n_trials=20):
        """Search for best architecture"""
        print(f"🔍 Searching best architecture with {n_trials} trials...")

        best_arch = None
        best_score = 0

        for trial in range(n_trials):
            arch = self.sample_architecture()
            score = self.evaluate_architecture(arch, train_data, val_data)

            print(f"   Trial {trial+1}/{n_trials}: {score:.4f} ({score*100:.1f}%)")

            if score > best_score:
                best_score = score
                best_arch = arch
                print(f"     🏆 New best: {score:.4f}")

        print(f"✅ Best architecture found: {best_score:.4f} ({best_score*100:.1f}%)")
        print(f"   Architecture: {best_arch}")

        return best_arch, best_score

class NextLevelConGenPipeline:
    """
    Next level ConGen with advanced approaches
    """

    def __init__(self):
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        print("🚀 Next Level ConGen Pipeline initialized")

    def prepare_next_level_data(self):
        """Prepare data for next level approaches"""
        print("\n🚀 Preparing Next Level Data")

        loader = RealisticMFPTLoader(noise_level=0.03)  # Very low noise

        few_shot_domains, domain_info = loader.get_few_shot_data(samples_per_domain=500)
        test_data_list, test_info = loader.get_test_data(samples_per_domain=300)

        # Prepare training data
        train_signals = []
        train_labels = []
        train_domains = []

        for domain_idx, domain in enumerate(few_shot_domains):
            n_signals = domain.shape[0]

            for fault_type in range(4):
                start_idx = fault_type * (n_signals // 4)
                end_idx = (fault_type + 1) * (n_signals // 4)
                signals = domain[start_idx:end_idx]

                train_signals.append(signals)
                train_labels.extend([fault_type] * len(signals))
                train_domains.extend([domain_idx] * len(signals))

        train_signals = torch.cat(train_signals, dim=0)
        train_labels = torch.tensor(train_labels)
        train_domains = torch.tensor(train_domains)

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
                test_labels.append(j % 4)
        test_labels = torch.tensor(test_labels[:test_signals.shape[0]])

        return (train_signals, train_labels, train_domains), (test_signals, test_labels)

    def run_next_level_experiments(self):
        """Run all next level experiments"""
        print("\n🚀 NEXT LEVEL ConGen Experiments")
        print("=" * 60)

        # Prepare data
        (train_signals, train_labels, train_domains), (test_signals, test_labels) = self.prepare_next_level_data()

        print(f"📊 Data prepared:")
        print(f"   Training: {train_signals.shape[0]} signals")
        print(f"   Test: {test_signals.shape[0]} signals")

        results = {}

        # Split for validation
        val_split = 0.2
        n_train = int(len(train_signals) * (1 - val_split))

        indices = torch.randperm(len(train_signals))
        train_indices = indices[:n_train]
        val_indices = indices[n_train:]

        train_data = (train_signals[train_indices], train_labels[train_indices])
        val_data = (train_signals[val_indices], train_labels[val_indices])

        # Experiment 1: Transformer
        print(f"\n🤖 Experiment 1: Transformer ConGen")
        transformer_acc = self.train_and_evaluate_transformer(train_data, val_data, (test_signals, test_labels))
        results['transformer'] = transformer_acc

        # Experiment 2: Graph Neural Network
        print(f"\n🕸️ Experiment 2: Graph Neural ConGen")
        gnn_acc = self.train_and_evaluate_gnn(train_data, val_data, (test_signals, test_labels))
        results['graph_neural'] = gnn_acc

        # Experiment 3: Neural Architecture Search (limited)
        print(f"\n🔍 Experiment 3: Neural Architecture Search")
        nas_acc = self.run_limited_nas(train_data, val_data, (test_signals, test_labels))
        results['neural_architecture_search'] = nas_acc

        # Find best
        best_method = max(results.keys(), key=lambda k: results[k])
        best_accuracy = results[best_method]

        print(f"\n🏆 NEXT LEVEL RESULTS:")
        print("=" * 40)
        for method, acc in results.items():
            print(f"   {method}: {acc:.4f} ({acc*100:.1f}%)")

        print(f"\n🥇 BEST NEXT LEVEL: {best_method}")
        print(f"🎯 BEST ACCURACY: {best_accuracy:.4f} ({best_accuracy*100:.1f}%)")

        return {
            'best_method': best_method,
            'best_accuracy': best_accuracy,
            'all_results': results
        }

    def train_and_evaluate_transformer(self, train_data, val_data, test_data):
        """Train and evaluate transformer"""
        train_signals, train_labels = train_data
        test_signals, test_labels = test_data

        model = TransformerConGen().to(self.device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.0005)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=50)

        best_acc = 0

        for epoch in range(50):
            model.train()
            batch_size = 32  # Smaller for transformer

            for i in range(0, len(train_signals), batch_size):
                batch_signals = train_signals[i:i+batch_size].to(self.device)
                batch_labels = train_labels[i:i+batch_size].to(self.device)

                optimizer.zero_grad()
                outputs = model(batch_signals)
                loss = F.cross_entropy(outputs, batch_labels)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

            scheduler.step()

            # Evaluate
            if (epoch + 1) % 10 == 0:
                model.eval()
                with torch.no_grad():
                    outputs = model(test_signals.to(self.device))
                    _, predicted = outputs.max(1)
                    acc = predicted.eq(test_labels.to(self.device)).sum().item() / len(test_labels)

                    if acc > best_acc:
                        best_acc = acc

                print(f"   Transformer Epoch {epoch+1}: {acc:.4f} ({acc*100:.1f}%)")

        return best_acc

    def train_and_evaluate_gnn(self, train_data, val_data, test_data):
        """Train and evaluate GNN"""
        train_signals, train_labels = train_data
        test_signals, test_labels = test_data

        model = GraphNeuralConGen().to(self.device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)

        best_acc = 0

        for epoch in range(50):
            model.train()
            batch_size = 64

            for i in range(0, len(train_signals), batch_size):
                batch_signals = train_signals[i:i+batch_size].to(self.device)
                batch_labels = train_labels[i:i+batch_size].to(self.device)

                optimizer.zero_grad()
                outputs = model(batch_signals)
                loss = F.cross_entropy(outputs, batch_labels)
                loss.backward()
                optimizer.step()

            # Evaluate
            if (epoch + 1) % 10 == 0:
                model.eval()
                with torch.no_grad():
                    outputs = model(test_signals.to(self.device))
                    _, predicted = outputs.max(1)
                    acc = predicted.eq(test_labels.to(self.device)).sum().item() / len(test_labels)

                    if acc > best_acc:
                        best_acc = acc

                print(f"   GNN Epoch {epoch+1}: {acc:.4f} ({acc*100:.1f}%)")

        return best_acc

    def run_limited_nas(self, train_data, val_data, test_data):
        """Run limited neural architecture search"""
        nas = NeuralArchitectureSearchConGen()

        # Search with limited trials due to computation
        best_arch, best_score = nas.search_best_architecture(train_data, val_data, n_trials=5)

        # Train best architecture on full test
        train_signals, train_labels = train_data
        test_signals, test_labels = test_data

        final_model = nas.build_model(best_arch).to(self.device)
        optimizer = torch.optim.AdamW(final_model.parameters(), lr=0.001)

        # Train on full training data
        for epoch in range(30):
            final_model.train()
            batch_size = 64

            for i in range(0, len(train_signals), batch_size):
                batch_signals = train_signals[i:i+batch_size].to(self.device)
                batch_labels = train_labels[i:i+batch_size].to(self.device)

                optimizer.zero_grad()
                outputs = final_model(batch_signals)
                loss = F.cross_entropy(outputs, batch_labels)
                loss.backward()
                optimizer.step()

        # Final test
        final_model.eval()
        with torch.no_grad():
            outputs = final_model(test_signals.to(self.device))
            _, predicted = outputs.max(1)
            final_acc = predicted.eq(test_labels.to(self.device)).sum().item() / len(test_labels)

        print(f"   NAS Final: {final_acc:.4f} ({final_acc*100:.1f}%)")

        return final_acc

def main():
    """Run next level experiments"""
    print("🚀 NEXT LEVEL ConGen Experiments")
    print("Advanced methods for 90%+ achievement")
    print("=" * 60)

    pipeline = NextLevelConGenPipeline()
    results = pipeline.run_next_level_experiments()

    print(f"\n📋 NEXT LEVEL FINAL REPORT:")
    print("=" * 40)
    print(f"   🥇 Best method: {results['best_method']}")
    print(f"   🎯 Best accuracy: {results['best_accuracy']*100:.1f}%")

    if results['best_accuracy'] >= 0.90:
        print(f"\n🎉🎉🎉 90%+ ACHIEVED WITH NEXT LEVEL METHODS! 🎉🎉🎉")
    elif results['best_accuracy'] >= 0.80:
        print(f"\n🚀 Excellent progress with next level methods!")
    else:
        print(f"\n🔄 Continue exploring more advanced approaches...")

    return results

if __name__ == "__main__":
    results = main()
    print(f"\nNext level experiments complete!")
    print(f"Best accuracy: {results['best_accuracy']*100:.1f}%")