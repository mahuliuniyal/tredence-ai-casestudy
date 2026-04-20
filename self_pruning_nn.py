import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np
import os

# --- Part 1: The "Prunable" Linear Layer ---

class PrunableLinear(nn.Module):
    """
    A custom linear layer that learns to prune itself using a gated mechanism.
    Each weight has an associated learnable gate score.
    """
    def __init__(self, in_features, out_features):
        super(PrunableLinear, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        
        # Standard weight and bias
        self.weight = nn.Parameter(torch.Tensor(out_features, in_features))
        self.bias = nn.Parameter(torch.Tensor(out_features))
        
        # Gate scores: same shape as weight
        self.gate_scores = nn.Parameter(torch.Tensor(out_features, in_features))
        
        self.reset_parameters()

    def reset_parameters(self):
        # Initialize weights and biases using standard Kaiming initialization
        nn.init.kaiming_uniform_(self.weight, a=np.sqrt(5))
        nn.init.constant_(self.bias, 0)
        # Initialize gate scores to a relatively high value so most weights start 'on'
        nn.init.constant_(self.gate_scores, 1.0)

    def forward(self, x):
        # 1. Transform gate_scores to gates between 0 and 1 using Sigmoid
        gates = torch.sigmoid(self.gate_scores)
        
        # 2. Element-wise multiplication for pruned weights
        pruned_weights = self.weight * gates
        
        # 3. Standard linear operation
        return F.linear(x, pruned_weights, self.bias)

# --- Part 2: Neural Network Definition ---

class SelfPruningNet(nn.Module):
    """
    A simple feed-forward network using PrunableLinear layers for CIFAR-10.
    """
    def __init__(self, input_dim=3072, hidden_dims=[512, 256], num_classes=10):
        super(SelfPruningNet, self).__init__()
        
        layers = []
        curr_dim = input_dim
        for h_dim in hidden_dims:
            layers.append(PrunableLinear(curr_dim, h_dim))
            layers.append(nn.ReLU())
            curr_dim = h_dim
        
        # Output layer
        layers.append(PrunableLinear(curr_dim, num_classes))
        self.model = nn.Sequential(*layers)

    def forward(self, x):
        x = x.view(x.size(0), -1) # Flatten: (Batch, 3, 32, 32) -> (Batch, 3072)
        return self.model(x)

    def get_sparsity_loss(self):
        """
        Calculates the L1 norm of all gate values across all PrunableLinear layers.
        """
        total_loss = 0
        for module in self.modules():
            if isinstance(module, PrunableLinear):
                # Total loss is the sum of sigmoid(gate_scores)
                total_loss += torch.sigmoid(module.gate_scores).sum()
        return total_loss

    def get_sparsity_level(self, threshold=1e-2):
        """
        Calculates the percentage of indices where gate values are below threshold.
        """
        total_weights = 0
        pruned_weights = 0
        
        with torch.no_grad():
            for module in self.modules():
                if isinstance(module, PrunableLinear):
                    gates = torch.sigmoid(module.gate_scores)
                    total_weights += gates.numel()
                    pruned_weights += (gates < threshold).sum().item()
        
        return (pruned_weights / total_weights) * 100 if total_weights > 0 else 0

# --- Training and Evaluation Logic ---

def train(model, device, train_loader, optimizer, lambda_reg, epoch):
    model.train()
    total_loss = 0
    criterion = nn.CrossEntropyLoss()
    
    for batch_idx, (data, target) in enumerate(train_loader):
        data, target = data.to(device), target.to(device)
        optimizer.zero_grad()
        
        # Forward pass
        output = model(data)
        
        # Part 2: Sparsity Regularization Loss
        classification_loss = criterion(output, target)
        sparsity_loss = model.get_sparsity_loss()
        
        loss = classification_loss + lambda_reg * sparsity_loss
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        
    avg_loss = total_loss / len(train_loader)
    print(f"Epoch {epoch}: Avg Loss = {avg_loss:.4f}, Sparsity = {model.get_sparsity_level():.2f}%")
    return avg_loss

def test(model, device, test_loader):
    model.eval()
    test_loss = 0
    correct = 0
    criterion = nn.CrossEntropyLoss()
    
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            test_loss += criterion(output, target).item()
            pred = output.argmax(dim=1, keepdim=True)
            correct += pred.eq(target.view_as(pred)).sum().item()

    test_loss /= len(test_loader)
    accuracy = 100. * correct / len(test_loader.dataset)
    print(f"\nTest set: Average loss: {test_loss:.4f}, Accuracy: {correct}/{len(test_loader.dataset)} ({accuracy:.2f}%)\n")
    return accuracy

def plot_gate_distributions(model, lambda_val):
    """
    Collects all gate values and plots their distribution.
    """
    all_gates = []
    with torch.no_grad():
        for module in modules_of_type(model, PrunableLinear):
            gates = torch.sigmoid(module.gate_scores).cpu().numpy().flatten()
            all_gates.extend(gates)
    
    plt.figure(figsize=(10, 6))
    plt.hist(all_gates, bins=100, color='skyblue', edgecolor='black')
    plt.title(f'Gate Value Distribution (Lambda = {lambda_val})')
    plt.xlabel('Gate Value')
    plt.ylabel('Frequency')
    plt.grid(axis='y', alpha=0.75)
    
    filename = f"gate_dist_lambda_{lambda_val}.png"
    plt.savefig(filename)
    plt.close()
    print(f"Saved distribution plot to {filename}")

def modules_of_type(model, module_type):
    for module in model.modules():
        if isinstance(module, module_type):
            yield module

# --- Main Execution ---

def run_experiment(lambda_val, epochs=5):
    print(f"\n{'='*20} Running Experiment with Lambda = {lambda_val} {'='*20}")
    
    device = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Data Loading
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616))
    ])

    train_set = datasets.CIFAR10(root='./data', train=True, download=True, transform=transform)
    test_set = datasets.CIFAR10(root='./data', train=False, download=True, transform=transform)
    
    train_loader = DataLoader(train_set, batch_size=128, shuffle=True)
    test_loader = DataLoader(test_set, batch_size=128, shuffle=False)

    model = SelfPruningNet().to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)

    for epoch in range(1, epochs + 1):
        train(model, device, train_loader, optimizer, lambda_val, epoch)
    
    accuracy = test(model, device, test_loader)
    sparsity = model.get_sparsity_level()
    
    # Save results
    plot_gate_distributions(model, lambda_val)
    
    return accuracy, sparsity

if __name__ == "__main__":
    lambdas = [1e-5, 1e-4, 1e-3]
    results = []
    
    for l in lambdas:
        acc, spa = run_experiment(l, epochs=5)
        results.append((l, acc, spa))
    
    print("\n\nFinal Summary Table:")
    print(f"{'Lambda':<10} | {'Test Accuracy':<15} | {'Sparsity Level (%)':<20}")
    print("-" * 50)
    for l, acc, spa in results:
        print(f"{l:<10} | {acc:<15.2f} | {spa:<20.2f}")
