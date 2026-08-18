import numpy as np
import torch
import torch.nn.functional as F
from numpy.testing import assert_array_almost_equal
from utils.tools import setup_seed
from scipy import stats


def compute_edge_homophily_ratio(labels, adj):
    if adj is None:
        return None
    if not torch.is_tensor(adj):
        raise TypeError("adj must be Tensor")

    if isinstance(labels, np.ndarray):
        labels_t = torch.as_tensor(labels, dtype=torch.long)
    else:
        labels_t = labels.to(dtype=torch.long)

    if adj.is_sparse:
        adj = adj.coalesce()
        rows, cols = adj.indices()
    else:
        adj = adj.to_sparse_coo().coalesce()
        rows, cols = adj.indices()

    if rows.numel() == 0:
        return 0.0

    rows = rows.to(labels_t.device)
    cols = cols.to(labels_t.device)
    same = (labels_t.index_select(0, rows) == labels_t.index_select(0, cols)).to(torch.float32)
    return float(same.mean().item())

def uniform_noise_cp(n_classes, noise_rate):
    '''
    Generate a uniform noise corruption probability matrix.
    Parameters
    ----------
    n_classes: int
        The number of label classes
    noise_rate: float
        The noise rate, which is the probability of a label being flipped to another label.

    Returns
    -------
    P: np.ndarray
        Corruption probability matrix, where P[i, j] is the probability of label i being flipped to label j.
    '''
    P = np.float64(noise_rate) / np.float64(n_classes - 1) * np.ones((n_classes, n_classes))
    np.fill_diagonal(P, (np.float64(1) - np.float64(noise_rate)) * np.ones(n_classes))
    diag_idx = np.arange(n_classes)
    P[diag_idx, diag_idx] = P[diag_idx, diag_idx] + 1.0 - P.sum(0)
    assert_array_almost_equal(P.sum(axis=1), 1, 1)
    return P


def pair_noise_cp(n_classes, noise_rate):
    '''
    Generate a pairwise noise corruption probability matrix.
    Parameters
    ----------
    n_classes: int
        The number of label classes
    noise_rate: float
        The noise rate, which is the probability of a label being flipped to another label.

    Returns
    -------
    P: np.ndarray
        Corruption probability matrix, where P[i, j] is the probability of label i being flipped to label j.
    '''
    P = (1.0 - np.float64(noise_rate)) * np.eye(n_classes)
    for i in range(n_classes):
        P[i, i - 1] = np.float64(noise_rate)
    assert_array_almost_equal(P.sum(axis=1), 1, 1)
    return P


def random_noise_cp(n_classes, noise_rate):
    '''
    Generate a random noise corruption probability matrix.
    Parameters
    ----------
    n_classes: int
        The number of label classes
    noise_rate: float
        The noise rate, which is the probability of a label being flipped to another label.
    Returns
    -------
    P: np.ndarray
        Corruption probability matrix, where P[i, j] is the probability of label i being flipped to label j.

    '''
    P = (1.0 - np.float64(noise_rate)) * np.eye(n_classes)
    for i in range(n_classes):
        tp = np.random.rand(n_classes)
        tp[i] = 0
        tp = (tp / tp.sum()) * noise_rate
        P[i, :] += tp
    assert_array_almost_equal(P.sum(axis=1), 1, 1)
    return P


# def label_dropout(masks, dropout_rate):
#     '''
#
#     Parameters
#     ----------
#     masks:
#     dropout_rate
#
#     Returns
#     -------
#
#     '''
#     new_masks = []
#     for mask in masks:
#         n_labels = len(mask)
#         idx = np.arange(n_labels)
#         # rs = np.random.RandomState(random_seed)
#         # rs.shuffle(idx)
#         idx = idx[0: int((1 - dropout_rate) * n_labels)]
#         idx.sort()
#         new_masks.append(mask[idx])
#
#     return new_masks


def add_instance_independent_label_noise(labels, cp, random_seed):
    '''
    Add instance-independent label noise to the labels.
    Parameters
    ----------
    labels: np.ndarray
        Original labels
    cp: np.ndarray
        Corruption probability matrix, where cp[i, j] is the probability of label i being flipped to label j.
    random_seed: int
        Set random seed

    Returns
    -------
    noisy_labels: np.ndarray
        Processed noisy labels

    '''
    assert_array_almost_equal(cp.sum(axis=1), np.ones(cp.shape[1]))
    n_labels = labels.shape[0]
    noisy_labels = labels.copy()
    rs = np.random.RandomState(random_seed)

    for i in range(n_labels):
        label = labels[i]
        flipped = rs.multinomial(1, cp[label, :], 1)[0]
        noisy_label = np.where(flipped == 1)[0]
        noisy_labels[i] = noisy_label

    return noisy_labels


def add_instance_dependent_label_noise(noise_rate, feature, labels, num_classes, norm_std, seed):
    '''
    Add instance-dependent label noise to the labels.
    Implemented according to the following paper:
    Xia, Xiaobo, et al. "Part-dependent label noise: Towards instance-dependent label noise." Advances in Neural Information Processing Systems 33 (2020): 7597-7610.
    paper link: https://proceedings.neurips.cc/paper_files/paper/2020/hash/5607fe8879e4fd269e88387e8cb30b7e-Abstract.html
    code link: https://github.com/xiaoboxia/Part-dependent-label-noise

    Parameters
    ----------
    noise_rate: int
        The number of label classes
    feature: torch.Tensor
        Node features
    labels: np.ndarray
        Original labels
    num_classes: int
        The number of label classes
    norm_std: float
        Hyperparameter
    seed: int
        Set random seed

    Returns
    ------
    new_label: np.ndarray
        Processed noisy labels
    '''
    label_num = num_classes
    setup_seed(seed)
    num_nodes = labels.shape[0]
    feature_size = feature.shape[1]

    P = []
    flip_distribution = stats.truncnorm((0 - noise_rate) / norm_std, (1 - noise_rate) / norm_std, loc=noise_rate, scale=norm_std)
    flip_rate = flip_distribution.rvs(num_nodes)

    labels = torch.Tensor(labels).to(torch.long)
    labels = labels.to(feature.device)

    W = np.random.randn(label_num, feature_size, label_num)
    W = torch.FloatTensor(W).to(feature.device)

    for i in range(num_nodes):
        # 1*m *  m*10 = 1*10
        x = feature[i].unsqueeze(0)
        y = labels[i]
        A = x.mm(W[y]).squeeze(0)
        A[y] = -torch.inf
        A = flip_rate[i] * F.softmax(A, dim=0)
        A[y] += 1 - flip_rate[i]
        P.append(A)
    P = torch.stack(P, 0).cpu().numpy()
    l = [i for i in range(label_num)]
    new_label = [np.random.choice(l, p=P[i]) for i in range(labels.shape[0])]
    return np.array(new_label)

import torch
import numpy as np

"""
@torch.no_grad()
def add_structure_noise(noise_rate, feature, labels, num_classes, adj, seed, max_epoch=50):
    temp_flip = 1.0
    eps = 1e-12

    # Device & Type Setting
    device = adj.device if isinstance(adj, torch.Tensor) else (feature.device if isinstance(feature, torch.Tensor) else "cpu")
    if isinstance(labels, np.ndarray):
        labels_t = torch.as_tensor(labels, dtype=torch.long, device=device)
    else:
        labels_t = labels.to(device=device, dtype=torch.long)

    original_labels = labels_t.clone() # 원본 보존 (변경률 계산용)
    current_labels = labels_t.clone()
    
    N = labels_t.numel()
    target_count = int(round(noise_rate * N)) # 목표 변경 개수
    
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    # Adj Pre-processing
    if not torch.is_tensor(adj): raise TypeError("adj must be Tensor")
    adj = adj.to_sparse_coo().coalesce() if adj.is_sparse else adj.to(device).to_sparse_coo().coalesce()
    rows, cols = adj.indices()

    print(f">>> [Structure Noise] Target Rate: {noise_rate:.2f} (Count: {target_count}/{N})")

    for epoch in range(max_epoch):
        # 1. 현재 변경된 개수 확인
        changed_mask = (current_labels != original_labels)
        current_changed_count = changed_mask.sum().item()
        
        if current_changed_count >= target_count:
            print(f"    -> Target Reached! Epoch: {epoch}, Actual Rate: {current_changed_count/N:.4f}")
            break

        deg = torch.zeros(N, device=device).index_add_(0, rows, torch.ones_like(rows, dtype=torch.float, device=device))
        diff = (current_labels.index_select(0, rows) != current_labels.index_select(0, cols)).to(torch.float)
        diff_sum = torch.zeros(N, device=device).index_add_(0, rows, diff)
        hetero_scores = torch.where(deg > 0, diff_sum / (deg + 1e-12), torch.zeros_like(deg))
        
        # 후보 1차 필터: Hetero Score > 0 인 애들 (이웃과 섞여있는 애들)
        candidate_indices = torch.nonzero(hetero_scores > 1e-6, as_tuple=True)[0]
        
        if candidate_indices.numel() == 0:
            print("    -> No more candidates to flip.")
            break

        # 3. 실제 변경 수행 (Batch Processing)
        # 이번 에포크에서 부족한 만큼 채우기 위해 넉넉하게 선택
        needed = target_count - current_changed_count
        # 확률적으로 선택하되, Hetero 점수가 높은 애들을 우선
        p_select = hetero_scores[candidate_indices]
        p_select = p_select / p_select.sum()
        
        # 중복 없이 넉넉하게 샘플링 (목표치의 1.5배 정도를 시도해봄)
        sample_size = min(int(needed * 1.5), candidate_indices.numel())
        selected_indices = candidate_indices[torch.multinomial(p_select, sample_size, replacement=False, generator=gen)]
        
        selected_list = selected_indices.tolist()
        flip_cnt = 0
        
        for i in selected_list:
            mask = (rows == i)
            nbrs = cols[mask]
            if nbrs.numel() == 0: continue

            nbr_y = current_labels.index_select(0, nbrs)
            counts = torch.bincount(nbr_y, minlength=num_classes).to(torch.float)
            best_y = torch.argmax(counts).item()
            
            # [핵심] "실제로 라벨이 바뀌는 경우"에만 업데이트
            if current_labels[i] != best_y:
                current_labels[i] = best_y
                flip_cnt += 1
                
                # 목표치 도달하면 즉시 종료
                if (current_labels != original_labels).sum().item() >= target_count:
                    break
        
        print(f"    Epoch {epoch}: {flip_cnt} nodes flipped. Total Changed: {(current_labels != original_labels).sum().item()}/{N}")
        
        if flip_cnt == 0:
            print("    -> Convergence reached (No more beneficial flips).")
            break

    final_rate = (current_labels != original_labels).sum().item() / N
    print(f">>> Final Actual Noise Rate: {final_rate:.4f}")
    
    return current_labels.detach().cpu().numpy()
"""
"""
@torch.no_grad()
def add_structure_noise(noise_rate, feature, labels, num_classes, adj, seed, max_epoch=50):
    # 1. 초기 설정
    device = adj.device if isinstance(adj, torch.Tensor) else (feature.device if isinstance(feature, torch.Tensor) else "cpu")
    
    if isinstance(labels, np.ndarray):
        labels_t = torch.as_tensor(labels, dtype=torch.long, device=device)
    else:
        labels_t = labels.to(device=device, dtype=torch.long)

    original_labels = labels_t.clone()
    current_labels = labels_t.clone()
    N = labels_t.numel()
    target_count = int(round(noise_rate * N))
    
    # Random Generator
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    # 2. Adj 행렬 준비 (Sparse Tensor 최적화)
    if not torch.is_tensor(adj): 
        raise TypeError("adj must be Tensor")
    
    # Sparse Matrix Multiplication을 위해 포맷 정리
    if not adj.is_sparse:
        adj = adj.to_sparse_coo().to(device)
    
    adj = adj.coalesce() # 인덱스 정렬 및 중복 제거
    
    # 차수(Degree) 미리 계산 (불변이므로 루프 밖에서)
    # Sparse 행렬의 행 별 합계 = Degree
    deg = torch.sparse.sum(adj, dim=1).to_dense()

    print(f">>> [Fast Structure Noise] Target Rate: {noise_rate:.2f} (Count: {target_count}/{N})")

    for epoch in range(max_epoch):
        # 현재 변경된 개수 확인
        changed_count = (current_labels != original_labels).sum().item()
        if changed_count >= target_count:
            print(f"    -> Target Reached! Epoch: {epoch}, Actual Rate: {changed_count/N:.4f}")
            break

        # -----------------------------------------------------------
        # [핵심 최적화] 루프 없이 모든 노드의 이웃 정보 한방에 계산
        # -----------------------------------------------------------
        # 1. 현재 라벨을 One-Hot으로 변환 [N, C]
        current_one_hot = F.one_hot(current_labels, num_classes=num_classes).float()
        
        # 2. 인접 행렬과 곱함 -> 각 노드별 이웃들의 라벨 분포 합 [N, C]
        # Neighbor_Dist[i][c] = i번 노드의 이웃 중 라벨이 c인 노드의 개수
        neighbor_dist = torch.sparse.mm(adj, current_one_hot)
        
        # 3. 이웃들의 다수결 라벨 (Best Label) 계산 [N]
        best_y = torch.argmax(neighbor_dist, dim=1)
        
        # 4. Hetero Score 계산 (벡터 연산)
        # 내 라벨과 같은 라벨을 가진 이웃의 수
        same_label_count = neighbor_dist.gather(1, current_labels.view(-1, 1)).squeeze()
        # 이웃 중 나와 다른 라벨의 비율 (Heterophily)
        hetero_scores = 1.0 - (same_label_count / (deg + 1e-12))
        
        # 나를 다수결 라벨로 바꿀 경우 이득이 있는가? (Best Y != Current Label)
        beneficial_mask = (best_y != current_labels) & (hetero_scores > 1e-6)
        
        # 후보군 추출
        candidate_indices = torch.nonzero(beneficial_mask, as_tuple=True)[0]
        
        if candidate_indices.numel() == 0:
            print("    -> No more candidates to flip.")
            break

        # -----------------------------------------------------------
        # 확률적 선택 및 일괄 업데이트 (Batch Update)
        # -----------------------------------------------------------
        needed = target_count - changed_count
        
        # 점수에 비례해 확률적으로 선택
        p_select = hetero_scores[candidate_indices]
        # 수치 안정성을 위해 Normalize
        p_select = p_select / p_select.sum()
        
        # 넉넉하게 샘플링 (중복 방지, needed보다 조금 더 뽑아서 확실하게 채움)
        sample_size = min(int(needed * 1.2) + 10, candidate_indices.numel())
        
        # 선택된 인덱스
        selected_idx_in_candidates = torch.multinomial(p_select, sample_size, replacement=False, generator=gen)
        selected_nodes = candidate_indices[selected_idx_in_candidates]
        
        # 라벨 일괄 변경 (벡터 인덱싱)
        # 이전에 계산해둔 best_y를 바로 대입
        new_labels_for_selected = best_y[selected_nodes]
        current_labels[selected_nodes] = new_labels_for_selected
        
        actual_flipped = sample_size # 근사치 (실제로는 중복 제거 등으로 다를 수 있으나 빠름)
        current_real_diff = (current_labels != original_labels).sum().item()
        
        print(f"    Epoch {epoch}: Batch update. Total Changed: {current_real_diff}/{N}")
        
        if current_real_diff >= target_count:
            break

    final_rate = (current_labels != original_labels).sum().item() / N
    print(f">>> Final Actual Noise Rate: {final_rate:.4f}")
    
    return current_labels.detach().cpu().numpy()
"""

@torch.no_grad()
def add_structure_noise(noise_rate, feature, labels, num_classes, adj, seed, max_epoch=50):
    """
    Homophily-increasing structural label noise:
      - A node can be mislabeled only if a different class is strongly supported
        by its neighborhood.
      - The new noisy label is always the dominant wrong class in the
        neighborhood.
      - We prioritize nodes whose post-flip local agreement would increase
        (best wrong-class count > current-class count), and use tie cases only
        when necessary to approach the target rate.
    """
    device = adj.device if isinstance(adj, torch.Tensor) else (feature.device if isinstance(feature, torch.Tensor) else "cpu")
    if isinstance(labels, np.ndarray):
        labels_t = torch.as_tensor(labels, dtype=torch.long, device=device)
    else:
        labels_t = labels.to(device=device, dtype=torch.long)

    original_labels = labels_t.clone()
    noisy_labels = labels_t.clone()
    N = labels_t.numel()
    target_count = int(round(noise_rate * N))

    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    if not torch.is_tensor(adj):
        raise TypeError("adj must be Tensor")
    adj = adj.to_sparse_coo().coalesce() if adj.is_sparse else adj.to(device).to_sparse_coo().coalesce()
    print(f">>> [Structure Noise (Probabilistic)] Target Rate: {noise_rate:.2f} (Target Count: {target_count}/{N})")

    if target_count <= 0 or N == 0 or num_classes <= 1:
        print("    -> Nothing to flip.")
        return noisy_labels.detach().cpu().numpy()

    original_one_hot = F.one_hot(original_labels, num_classes=num_classes).float()
    neighbor_dist = torch.sparse.mm(adj, original_one_hot)
    deg = neighbor_dist.sum(dim=1)
    current_label_count = neighbor_dist.gather(1, original_labels.view(-1, 1)).squeeze(1)

    alt_dist = neighbor_dist.clone()
    alt_dist[torch.arange(N, device=device), original_labels] = 0.0
    best_alt_count, best_alt_label = alt_dist.max(dim=1)
    alt_sum = alt_dist.sum(dim=1)

    strong_mask = (best_alt_count > current_label_count) & (alt_sum > 0)
    tie_mask = (best_alt_count == current_label_count) & (best_alt_count > 0)

    strong_indices = torch.nonzero(strong_mask, as_tuple=True)[0]
    tie_indices = torch.nonzero(tie_mask, as_tuple=True)[0]

    if strong_indices.numel() == 0 and tie_indices.numel() == 0:
        print("    -> No structurally valid candidates found.")
        return noisy_labels.detach().cpu().numpy()

    strong_score = (best_alt_count - current_label_count).index_select(0, strong_indices).to(torch.float)
    if strong_score.numel() > 0:
        strong_score = torch.clamp(strong_score, min=1e-12)
        strong_jitter = torch.rand(
            strong_score.numel(),
            generator=gen,
            device=device,
            dtype=strong_score.dtype,
        ) * 1e-8
        strong_prob = (strong_score + strong_jitter) / (strong_score + strong_jitter).sum()
    else:
        strong_prob = None

    selected_parts = []
    take_strong = min(target_count, int(strong_indices.numel()))
    if take_strong > 0:
        selected_local = torch.multinomial(strong_prob, take_strong, replacement=False, generator=gen)
        selected_parts.append(strong_indices.index_select(0, selected_local))

    remaining = target_count - take_strong
    if remaining > 0 and tie_indices.numel() > 0:
        tie_score = best_alt_count.index_select(0, tie_indices).to(torch.float)
        tie_score = torch.clamp(tie_score, min=1e-12)
        tie_jitter = torch.rand(
            tie_score.numel(),
            generator=gen,
            device=device,
            dtype=tie_score.dtype,
        ) * 1e-8
        tie_prob = (tie_score + tie_jitter) / (tie_score + tie_jitter).sum()
        take_tie = min(remaining, int(tie_indices.numel()))
        selected_local = torch.multinomial(tie_prob, take_tie, replacement=False, generator=gen)
        selected_parts.append(tie_indices.index_select(0, selected_local))
        remaining -= take_tie

    if not selected_parts:
        print("    -> No selectable structural candidates remained after ranking.")
        return noisy_labels.detach().cpu().numpy()

    selected_nodes = torch.cat(selected_parts, dim=0)
    if remaining > 0:
        print(
            f"    -> Only {int(selected_nodes.numel())} homophily-preserving candidates are available; "
            f"achieved rate will be capped below target."
        )

    noisy_labels[selected_nodes] = best_alt_label.index_select(0, selected_nodes)

    current_changed_count = int((noisy_labels != original_labels).sum().item())
    print(f"    -> Probabilistic structural flips applied: {current_changed_count}/{target_count}")

    final_rate = (noisy_labels != original_labels).sum().item() / N
    print(f">>> Final Actual Noise Rate: {final_rate:.4f}")

    return noisy_labels.detach().cpu().numpy()

def label_process(labels, features, n_classes, noise_type='uniform', noise_rate=0, random_seed=5, debug=True, adj=None):
    '''
    Parameters
    ----------
    labels: np.ndarray
        Original labels
    features: torch.Tensor
        Node features
    n_classes: int
        The number of label classes
    noise_type: string
        Specify the type of label noise
    noise_rate: float
        Specify label noise rate
    random_seed: int
        Set random seed
    debug: bool
        Debug mode

    Returns
    -------
    noisy_train_labels: np.ndarray
        Processed noisy labels
    modified_mask: np.ndarray
        Mark modified labels

    '''
    setup_seed(random_seed)
    assert 0.0 <= noise_rate <= 1.0
    if debug:
        print('----label noise information:------')

    # 0) clean
    if noise_rate == 0.0 or noise_type == 'clean':
        if debug: print("Clean data")
        noisy_train_labels = labels.clone()
        modified_mask = np.array([], dtype=int)

    else:
        # A) cp 기반 모드
        if noise_type in ('uniform', 'random', 'pair'):
            if noise_type == 'uniform':
                if debug: print("Uniform noise")
                cp = uniform_noise_cp(n_classes, noise_rate)
            elif noise_type == 'random':
                if debug: print("Random noise")
                cp = random_noise_cp(n_classes, noise_rate)
            else:  # 'pair'
                if debug: print("Pair noise")
                cp = pair_noise_cp(n_classes, noise_rate)

            noisy_np = add_instance_independent_label_noise(
                labels.cpu().numpy(), cp, random_seed
            )

        # B) instance-dependent 모드 (cp 없음)
        elif noise_type == 'instance':
            if debug: print("Instance dependent noise")
            noisy_np = add_instance_dependent_label_noise(
                noise_rate, features, labels.cpu().numpy(), n_classes, 0.1, random_seed
            )

        # C) structure_softmax 모드 (cp 없음)
        elif noise_type == 'structure':
            if adj is None:
                raise ValueError("noise_type='structure' requires adj")
            if debug: print("Structure-dependent noise")
            before_h = compute_edge_homophily_ratio(labels, adj)
            noisy_np = add_structure_noise(
                noise_rate, features, labels.cpu().numpy(), n_classes, adj, random_seed
            )
            after_h = compute_edge_homophily_ratio(noisy_np, adj)
            if debug:
                print(
                    f"#Edge homophily before->after: "
                    f"{before_h:.4f} -> {after_h:.4f}"
                )

        else:
            # 알 수 없는 타입 → 안전하게 clean 처리
            if debug: print(f"Unknown noise_type '{noise_type}', fallback to clean.")
            noisy_np = labels.cpu().numpy().copy()

        noisy_train_labels = torch.tensor(noisy_np, dtype=torch.long, device=labels.device)

        # 변경된 인덱스 마스크
        modified_mask = np.where(noisy_train_labels.cpu().numpy() != labels.cpu().numpy())[0]

    # 실제 노이즈율 출력
    actual_noise_rate = (noisy_train_labels.cpu().numpy() != labels.cpu().numpy()).mean() if labels.numel() else 0.0
    if debug:
        print(f'#Actual noise rate {actual_noise_rate:.2f}')

    return noisy_train_labels, modified_mask
