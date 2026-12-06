import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import math

# --- 1. Matematické invarianty TDU v6.7 & RNP Paper I ---

U_C = (math.sqrt(5.0) - 1.0) / 2.0   # Percolačný prah uc ≈ 0.618034
U_0 = 0.8261                          # Kalibrovaná súčasná konektivita u(a=1)
A_T = 0.72                            # Tranzitná škála at

def rnp_permittivity(s: torch.Tensor) -> torch.Tensor:
    """
    Konštitutívna funkcia permitivity z RNP Paper I (Eq. 10):
    mu(s) = 1 - G'(s^2) = s / sqrt(1 + s^2)
    """
    return s / torch.sqrt(1.0 + s.pow(2))

def tdu_scale_kinetics(a: float, uc: float = U_C, u0: float = U_0, at: float = A_T) -> float:
    """
    Globálne hladká C^inf kinetika pozadia u(a) z TDU v6.7:
    u(a) = uc + (u0 - uc) * (1 + at^2) / (1 + (at / a)^2)
    """
    a_safe = max(1e-4, a)
    return uc + ((u0 - uc) * (1.0 + at**2)) / (1.0 + (at / a_safe)**2)


# --- 2. Bezsklzová riedka vrstva (Zero-Slip RNP Sparse Linear) ---

class RNPPaper1SparseLinear(nn.Module):
    """
    Implementuje izotropnú bezsklzovú vetvu RNP Paper I (U_hat = 0, Psi = Phi):
    - Zachováva globálny rozpočet väzieb E_tot = E_m + E_v = const.
    - Vynucuje deterministický strop stupňa uzla k_i <= k_max pre prevenciu GPU warp stalls.
    """
    def __init__(self, in_features: int, out_features: int, target_sparsity: float = 0.75, k_max: int = 1024):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.k_max = k_max
        self.target_sparsity = target_sparsity
        
        self.weight = nn.Parameter(torch.Tensor(out_features, in_features))
        self.bias = nn.Parameter(torch.Tensor(out_features))
        
        total_edges = in_features * out_features
        # Skutočný rozpočet je ohraničený minimom z cieľovej hustoty a hardvérového stropu k_max
        max_allowed_by_kmax = out_features * min(in_features, k_max)
        self.e_m_budget = min(int(total_edges * (1.0 - target_sparsity)), max_allowed_by_kmax)
        
        self.register_buffer('mask', torch.zeros(out_features, in_features, dtype=torch.bool))
        self._init_percolated_topology()
        self.reset_parameters()

    def _init_percolated_topology(self):
        # Rovnomerná inicializácia s dodržaním k_max v každom riadku
        k_per_row = min(self.in_features, self.k_max, max(1, self.e_m_budget // self.out_features))
        for i in range(self.out_features):
            perm = torch.randperm(self.in_features)
            self.mask[i, perm[:k_per_row]] = True

    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
            nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x):
        effective_weight = self.weight * self.mask.float()
        return nn.functional.linear(x, effective_weight, self.bias)

    def enforce_kmax_degree_bound(self):
        with torch.no_grad():
            row_counts = self.mask.sum(dim=1)
            overloaded_rows = torch.where(row_counts > self.k_max)[0]
            for i in overloaded_rows:
                active_idx = torch.where(self.mask[i])[0]
                magnitudes = self.weight[i, active_idx].abs()
                _, sorted_pos = torch.sort(magnitudes)
                excess = row_counts[i].item() - self.k_max
                self.mask[i, active_idx[sorted_pos[:excess]]] = False

    def get_active_stats(self):
        active = int(self.mask.sum().item())
        total = self.in_features * self.out_features
        sparsity = 100.0 * (1.0 - active / total)
        return active, total, sparsity


# --- 3. Konštitutívny optimalizátor (RNP Permittivity Relay Optimizer) ---

class RNPPaper1Optimizer(optim.Optimizer):
    def __init__(self, net: nn.Module, base_optimizer: optim.Optimizer, total_steps: int, a0_scale: float = 1e-3):
        self.net = net
        self.base_optimizer = base_optimizer
        self.total_steps = max(1, total_steps)
        self.a0_scale = a0_scale
        self.current_step = 0
        super().__init__(net.parameters(), {})

    def step(self, closure=None):
        grad_snapshots = {}
        for name, module in self.net.named_modules():
            if isinstance(module, RNPPaper1SparseLinear) and module.weight.grad is not None:
                grad_snapshots[name] = module.weight.grad.detach().clone()

        loss = self.base_optimizer.step(closure)
        self.current_step += 1

        progress = min(1.0, self.current_step / self.total_steps)
        a_scale = 0.1 + 0.9 * progress
        u_bg = tdu_scale_kinetics(a_scale)

        if self.current_step % 5 == 0:
            for name, module in self.net.named_modules():
                if isinstance(module, RNPPaper1SparseLinear) and name in grad_snapshots:
                    module.enforce_kmax_degree_bound()
                    self._constitutive_rewire(module, grad_snapshots[name], u_bg)

        return loss

    def _constitutive_rewire(self, layer: RNPPaper1SparseLinear, grad: torch.Tensor, u_bg: float):
        with torch.no_grad():
            s_tensor = grad.abs() / self.a0_scale
            perm_map = rnp_permittivity(s_tensor)

            for i in range(layer.out_features):
                row_mask = layer.mask[i]
                active_idx = torch.where(row_mask)[0]
                inactive_idx = torch.where(~row_mask)[0]

                if len(active_idx) > 1 and len(inactive_idx) > 0:
                    n_swap = max(1, int(len(active_idx) * 0.05 * (1.0 - u_bg + 0.2)))
                    n_swap = min(n_swap, len(active_idx) // 2, len(inactive_idx))

                    active_score = layer.weight[i, active_idx].abs() * perm_map[i, active_idx]
                    _, drop_pos = torch.topk(active_score, k=n_swap, largest=False)
                    to_drop = active_idx[drop_pos]

                    inactive_perm = perm_map[i, inactive_idx]
                    _, grow_pos = torch.topk(inactive_perm, k=n_swap, largest=True)
                    to_grow = inactive_idx[grow_pos]

                    layer.mask[i, to_drop] = False
                    layer.mask[i, to_grow] = True
                    layer.weight[i, to_grow].zero_()


# --- 4. Architektúry pre benchmark na CIFAR-10 ---

class DenseBaselineCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 8 * 8, 256),
            nn.ReLU(),
            nn.Linear(256, 10)
        )

    def forward(self, x):
        return self.classifier(self.features(x))

    def get_classifier_stats(self):
        total = (64 * 8 * 8 * 256) + (256 * 10)
        return total, total, 0.0


class RNPPaper1CNN(nn.Module):
    def __init__(self, sparsity=0.75, k_max=1024):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )
        self.fc1 = RNPPaper1SparseLinear(64 * 8 * 8, 256, target_sparsity=sparsity, k_max=k_max)
        self.fc2 = RNPPaper1SparseLinear(256, 10, target_sparsity=0.4, k_max=min(154, k_max))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            self.fc1,
            nn.ReLU(),
            self.fc2
        )

    def forward(self, x):
        return self.classifier(self.features(x))

    def get_classifier_stats(self):
        a1, t1, _ = self.fc1.get_active_stats()
        a2, t2, _ = self.fc2.get_active_stats()
        active = a1 + a2
        total = t1 + t2
        sparsity = 100.0 * (1.0 - active / total)
        return active, total, sparsity


# --- 5. Tréningová a hodnotiaca slučka ---

def evaluate_model(model, optimizer, trainloader, testloader, device, epochs=5, is_rnp=False):
    criterion = nn.CrossEntropyLoss()
    history = {'train_loss': [], 'train_acc': [], 'test_acc': []}
    
    for epoch in range(epochs):
        model.train()
        total_loss, correct, total = 0.0, 0, 0
        
        for inputs, targets in trainloader:
            inputs, targets = inputs.to(device), targets.to(device)
            
            if is_rnp:
                optimizer.base_optimizer.zero_grad()
            else:
                optimizer.zero_grad()
                
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item() * inputs.size(0)
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
            
        epoch_loss = total_loss / total
        epoch_acc = 100.0 * correct / total
        
        model.eval()
        t_correct, t_total = 0, 0
        with torch.no_grad():
            for inputs, targets in testloader:
                inputs, targets = inputs.to(device), targets.to(device)
                outputs = model(inputs)
                _, pred = outputs.max(1)
                t_total += targets.size(0)
                t_correct += pred.eq(targets).sum().item()
                
        test_acc = 100.0 * t_correct / t_total
        history['train_loss'].append(epoch_loss)
        history['train_acc'].append(epoch_acc)
        history['test_acc'].append(test_acc)
        
        u_val = tdu_scale_kinetics(0.1 + 0.9 * ((epoch + 1) / epochs)) if is_rnp else 1.0
        print(f"Epocha {epoch+1}/{epochs} | Loss: {epoch_loss:.4f} | Train Acc: {epoch_acc:.2f}% | Test Acc: {test_acc:.2f}% | u(a): {u_val:.4f}")
        
    return history


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== CIFAR-10 RNP Paper I (Zero-Slip) Multi-Regime Benchmark | Zariadenie: {device} ===")
    
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
    ])
    
    trainset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=transform)
    testset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transform)
    
    trainloader = torch.utils.data.DataLoader(trainset, batch_size=128, shuffle=True, num_workers=2)
    testloader = torch.utils.data.DataLoader(testset, batch_size=128, shuffle=False, num_workers=2)
    
    epochs = 5
    total_steps = len(trainloader) * epochs
    
    # 1. Dense Baseline
    torch.manual_seed(42)
    print("\n[1/3] Tréning Dense Baseline Modelu (100% hustota, bez stropu k_max)...")
    dense_model = DenseBaselineCNN().to(device)
    dense_opt = optim.AdamW(dense_model.parameters(), lr=0.001)
    dense_hist = evaluate_model(dense_model, dense_opt, trainloader, testloader, device, epochs=epochs, is_rnp=False)
    d_act, d_tot, d_spar = dense_model.get_classifier_stats()

    # 2. RNP Balanced Regime (k_max = 1024 -> presne 75% riedkosť v FC1)
    torch.manual_seed(42)
    print("\n[2/3] Tréning RNP Paper I - Balanced Regime (k_max=1024, ~75% Sparsity)...")
    rnp_bal_model = RNPPaper1CNN(sparsity=0.75, k_max=1024).to(device)
    base_opt_bal = optim.AdamW(rnp_bal_model.parameters(), lr=0.001)
    rnp_bal_opt = RNPPaper1Optimizer(rnp_bal_model, base_opt_bal, total_steps=total_steps, a0_scale=1e-3)
    rnp_bal_hist = evaluate_model(rnp_bal_model, rnp_bal_opt, trainloader, testloader, device, epochs=epochs, is_rnp=True)
    b_act, b_tot, b_spar = rnp_bal_model.get_classifier_stats()

    # 3. RNP Extreme Bounded-Degree Regime (k_max = 32 -> >99% riedkosť v FC1)
    torch.manual_seed(42)
    print("\n[3/3] Tréning RNP Paper I - Extreme Bounded-Degree Regime (k_max=32, >99% Sparsity)...")
    rnp_ext_model = RNPPaper1CNN(sparsity=0.75, k_max=32).to(device)
    base_opt_ext = optim.AdamW(rnp_ext_model.parameters(), lr=0.001)
    rnp_ext_opt = RNPPaper1Optimizer(rnp_ext_model, base_opt_ext, total_steps=total_steps, a0_scale=1e-3)
    rnp_ext_hist = evaluate_model(rnp_ext_model, rnp_ext_opt, trainloader, testloader, device, epochs=epochs, is_rnp=True)
    e_act, e_tot, e_spar = rnp_ext_model.get_classifier_stats()
    
    print("\n" + "="*82)
    print(f"{'MODEL / REŽIM':<38} | {'AKTÍVNE VÁHY':<14} | {'RIEDKOSŤ':<9} | {'TEST ACC':<9}")
    print("-"*82)
    print(f"{'Dense Baseline (Unbounded)':<38} | {d_act:>6}/{d_tot:<7} | {d_spar:>7.2f}% | {dense_hist['test_acc'][-1]:>7.2f}%")
    print(f"{'RNP Paper I (Balanced, k_max=1024)':<38} | {b_act:>6}/{b_tot:<7} | {b_spar:>7.2f}% | {rnp_bal_hist['test_acc'][-1]:>7.2f}%")
    print(f"{'RNP Paper I (Extreme, k_max=32)':<38} | {e_act:>6}/{e_tot:<7} | {e_spar:>7.2f}% | {rnp_ext_hist['test_acc'][-1]:>7.2f}%")
    print("="*82)

if __name__ == '__main__':
    main()