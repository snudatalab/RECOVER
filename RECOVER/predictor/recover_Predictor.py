import time
from copy import deepcopy

import torch
import torch.nn.functional as F

from predictor.Base_Predictor import Predictor
from predictor.module.TriViewGPRGNN import TriViewGPRGNN


class recover_Predictor(Predictor):
    """Compact RECOVER implementation for the standalone release."""

    def __init__(self, conf, data, device="cuda:0"):
        """Create a RECOVER predictor on top of the shared base scaffold.

        Args:
            conf: Experiment configuration object.
            data: Dataset bundle with graph tensors and masks.
            device: Target torch device string.
        """
        super().__init__(conf, data, device)
        self.data = data

    def method_init(self, conf, data):
        """Load RECOVER-specific hyperparameters and cached priors.

        Args:
            conf: Experiment configuration object.
            data: Dataset bundle.

        Returns:
            None. Runtime attributes and cached feature-view gamma are stored
            on ``self``.
        """
        self.warmup_epochs = int(conf.model.get("warmup_epochs", 1))
        self.max_iters = int(conf.model.get("max_iters", 10))
        self.outer_patience_limit = int(
            conf.training.get("outer_patience_limit", conf.model.get("outer_patience_limit", 1))
        )
        self.inner_patience = int(conf.training.get("inner_patience", 20))
        self.clean_top_k = int(conf.model.get("clean_top_k", 50))
        self.sub_proto_num = max(1, int(conf.model.get("sub_proto_num", 1)))
        self.sub_proto_kmeans_iters = int(conf.model.get("sub_proto_kmeans_iters", 5))
        self.prototype_min_agree = int(conf.model.get("prototype_min_agree", 5))
        self.expand_train_max_add = int(conf.model.get("expand_train_max_add", 0))
        self.debug_mode = bool(conf.training.get("debug", False))
        self.debug_interval = int(conf.training.get("debug_interval", 10))

        self.pre_process_data()
        self.gamma_feature = self.precompute_feature_gamma()

    def _convert_to_bool_mask(self, mask):
        """Convert an index tensor or boolean mask into a boolean mask.

        Args:
            mask: Node index tensor or boolean mask.

        Returns:
            Boolean mask of shape ``[N]`` on the predictor device.
        """
        if not torch.is_tensor(mask):
            mask = torch.as_tensor(mask, device=self.device)
        else:
            mask = mask.to(self.device)
        if mask.dtype == torch.bool:
            return mask
        bool_mask = torch.zeros(self.feats.shape[0], dtype=torch.bool, device=self.device)
        bool_mask[mask.long()] = True
        return bool_mask

    def _normalize_adj(self, adj):
        """Build the normalized propagation matrix used by RECOVER.

        Args:
            adj: Sparse or dense adjacency matrix with self-loops already
                included by the dataset loader when needed.

        Returns:
            Symmetrically normalized adjacency matrix on the predictor device.
        """
        if adj.is_sparse:
            adj = adj.coalesce()
            deg = torch.sparse.sum(adj, dim=1).to_dense()
            deg_inv_sqrt = deg.pow(-0.5)
            deg_inv_sqrt[deg_inv_sqrt == float("inf")] = 0
            row, col = adj.indices()
            values = deg_inv_sqrt[row] * adj.values() * deg_inv_sqrt[col]
            return torch.sparse_coo_tensor(adj.indices(), values, adj.size()).coalesce().to(self.device)

        a_tilde = adj + torch.eye(adj.shape[0], device=self.device)
        deg = a_tilde.sum(dim=1)
        deg_inv_sqrt = deg.pow(-0.5)
        deg_inv_sqrt[deg_inv_sqrt == float("inf")] = 0
        d_mat = torch.diag(deg_inv_sqrt)
        return d_mat @ a_tilde @ d_mat

    def pre_process_data(self):
        """Move graph tensors to the runtime device and normalize formats.

        Returns:
            None. Processed tensors are stored on ``self``.
        """
        self.train_mask = self._convert_to_bool_mask(self.train_mask)
        self.val_mask = self._convert_to_bool_mask(self.val_mask)
        self.test_mask = self._convert_to_bool_mask(self.test_mask)
        self.clean_label = self.clean_label.to(self.device).long()
        self.noisy_label = self.noisy_label.to(self.device).long()
        self.feats = self.feats.to(self.device, dtype=torch.float32)
        self.adj = self._normalize_adj(self.adj).to(self.device, dtype=torch.float32)

    def _init_model(self):
        """Create the backbone and split optimizers by parameter role.

        Returns:
            None. The model, backbone optimizer, and routing optimizer are
            stored on ``self``.
        """
        self.model = TriViewGPRGNN(
            in_channels=self.feats.shape[1],
            hidden_channels=self.conf.model["n_hidden"],
            out_channels=self.data.n_classes,
            n_layers=self.conf.model["n_layer"],
            dropout=self.conf.model["dropout"],
            K=self.conf.model["K"],
            alpha=self.conf.model["alpha"],
            Init=self.conf.model.get("Init", "PPR"),
            dprate=self.conf.model.get("dprate", 0.5),
            act=self.conf.model.get("act", "relu"),
        ).to(self.device)

        self.net_params = [
            p for n, p in self.model.named_parameters() if "temp_global" not in n and "view_weights" not in n
        ]
        self.optim_net = torch.optim.Adam(
            self.net_params,
            lr=self.conf.training.get("lr", 0.01),
            weight_decay=self.conf.training.get("weight_decay", 5e-4),
        )
        self.optim_gamma = torch.optim.Adam(
            [self.model.temp_global, self.model.view_weights],
            lr=self.conf.training.get("gamma_lr", self.conf.model.get("gamma_lr", 0.01)),
            weight_decay=0.0,
        )

    def precompute_feature_gamma(self):
        """Compute the static feature-view hop prior.

        Returns:
            Normalized hop weights of shape ``[K+1]`` based on cosine
            similarity between raw and propagated node features.
        """
        with torch.no_grad():
            gamma_f = [1.0]
            current_x = self.feats
            for _ in range(1, self.conf.model["K"] + 1):
                current_x = torch.spmm(self.adj, current_x) if self.adj.is_sparse else torch.matmul(self.adj, current_x)
                sim = F.cosine_similarity(self.feats, current_x, dim=1).mean().item()
                gamma_f.append(max(0.0, min(1.0, (sim + 1.0) * 0.5)))
            gamma_f = torch.tensor(gamma_f, device=self.device, dtype=torch.float32)
            return gamma_f / gamma_f.sum().clamp_min(1e-12)

    def compute_local_confidence_gamma(self, logits, conf_threshold=0.7):
        """Compute the confidence-view hop prior from current predictions.

        Args:
            logits: Current class logits of shape ``[N, C]``.
            conf_threshold: Minimum prediction confidence used to keep a node
                as a confidence seed.

        Returns:
            Normalized hop weights of shape ``[K+1]`` summarizing same-class
            confident support over multiple hops.
        """
        with torch.no_grad():
            n_nodes, n_classes = logits.shape
            k_hops = self.conf.model["K"]
            probs = F.softmax(logits, dim=1)
            preds = probs.argmax(dim=1)
            confident_mask = probs.max(dim=1).values >= conf_threshold

            indicator = F.one_hot(preds, num_classes=n_classes).float()
            indicator = indicator * confident_mask.float().unsqueeze(1)

            if self.adj.is_sparse:
                adj = self.adj.coalesce()
                adj_bin = torch.sparse_coo_tensor(
                    adj.indices(),
                    torch.ones_like(adj.values()),
                    adj.size(),
                    device=self.device,
                ).coalesce()
            else:
                adj_bin = (self.adj != 0).to(dtype=indicator.dtype, device=self.device)

            count_by_class = indicator
            neigh_count = torch.ones((n_nodes, 1), device=self.device, dtype=indicator.dtype)
            hop_scores = []
            for hop in range(k_hops + 1):
                target_mass = count_by_class.gather(1, preds.view(-1, 1)).squeeze(1)
                denom = neigh_count.squeeze(1)
                ratio = torch.where(
                    denom > 0,
                    target_mass / denom.clamp_min(1.0),
                    torch.zeros_like(target_mass),
                )
                if confident_mask.any():
                    hop_scores.append(ratio[confident_mask].mean())
                else:
                    hop_scores.append(torch.zeros((), device=self.device, dtype=ratio.dtype))

                if hop < k_hops:
                    if self.adj.is_sparse:
                        count_by_class = torch.sparse.mm(adj_bin, count_by_class)
                        neigh_count = torch.sparse.mm(adj_bin, neigh_count)
                    else:
                        count_by_class = torch.matmul(adj_bin, count_by_class)
                        neigh_count = torch.matmul(adj_bin, neigh_count)

            hop_scores = torch.stack(hop_scores, dim=0)
            return hop_scores / hop_scores.sum().clamp_min(1e-12)

    def _update_local_gamma_cache(self, logits):
        """Cache the prediction logits used to build the next epoch's confidence view.

        Args:
            logits: Prediction logits of shape ``[N, C]`` or ``None``.
        """
        if logits is None:
            self.prev_epoch_prediction_logits = None
            return
        self.prev_epoch_prediction_logits = logits.detach().clone()

    def _compute_active_local_gamma(self, feats):
        """Build the confidence-view prior from the previous epoch prediction.

        Args:
            feats: Feature matrix used only when no cached prediction exists.

        Returns:
            Confidence-view hop weights of shape ``[K+1]``.
        """
        with torch.no_grad():
            cached_logits = getattr(self, "prev_epoch_prediction_logits", None)
            if cached_logits is not None and cached_logits.shape[0] == self.feats.shape[0]:
                return self.compute_local_confidence_gamma(cached_logits)
            logits_seed, _ = self.model(feats, self.adj, self.gamma_feature, None)
            return self.compute_local_confidence_gamma(logits_seed)

    def _forward_model(self, feats, gamma_local=None):
        """Run the RECOVER backbone with the cached feature-view prior.

        Args:
            feats: Feature matrix.
            gamma_local: Optional confidence-view hop weights.

        Returns:
            Tuple ``(logits, hidden)`` from the backbone.
        """
        return self.model(feats, self.adj, self.gamma_feature, gamma_local)

    def class_balanced_ce(self, logits, targets, mask):
        """Compute cross-entropy with class-balanced averaging.

        Args:
            logits: Class logits of shape ``[N, C]``.
            targets: Target labels of shape ``[N]``.
            mask: Boolean training mask.

        Returns:
            Scalar loss that averages per-class losses on the masked nodes.
        """
        if mask.sum() == 0:
            return torch.tensor(0.0, device=self.device)
        loss_per_sample = F.cross_entropy(logits[mask], targets[mask], reduction="none")
        masked_targets = targets[mask]
        class_losses = []
        for cls in torch.unique(masked_targets):
            cls_mask = masked_targets == cls
            class_losses.append(loss_per_sample[cls_mask].mean())
        return torch.stack(class_losses).mean()

    def compute_label_margin(self, logits, labels):
        """Compute AUM-style margins for noisy-label ranking.

        Args:
            logits: Class logits of shape ``[N, C]``.
            labels: Current noisy labels of shape ``[N]``.

        Returns:
            Margin vector of shape ``[N]``.
        """
        labels = labels.to(self.device).long()
        label_logits = logits.gather(1, labels.view(-1, 1)).squeeze(1)
        other_logits = logits.clone()
        other_logits.scatter_(1, labels.view(-1, 1), float("-inf"))
        return (label_logits - other_logits.max(dim=1).values).detach()

    def build_sub_prototypes(self, z, idx):
        """Build one or more prototypes from selected node embeddings.

        Args:
            z: Node embedding matrix of shape ``[N, D]``.
            idx: Indices of nodes assigned to the same class.

        Returns:
            Either one prototype ``[D]`` or multiple prototypes
            ``[num_proto, D]`` depending on the config.
        """
        selected = z[idx]
        if self.sub_proto_num <= 1:
            return selected.mean(dim=0)
        if selected.size(0) == 1:
            return selected[0].view(1, -1).expand(self.sub_proto_num, -1).clone()

        x = F.normalize(selected.detach(), p=2, dim=1)
        n_centers = min(self.sub_proto_num, selected.size(0))
        centers = [x[0]]
        for _ in range(1, n_centers):
            center_tensor = torch.stack(centers, dim=0)
            dists = torch.cdist(x, center_tensor, p=2).min(dim=1).values
            centers.append(x[dists.argmax()])
        centers = torch.stack(centers, dim=0)

        for _ in range(max(1, self.sub_proto_kmeans_iters)):
            assign = torch.cdist(x, centers, p=2).argmin(dim=1)
            new_centers = centers.clone()
            for k in range(n_centers):
                cluster = x[assign == k]
                if cluster.numel() > 0:
                    new_centers[k] = cluster.mean(dim=0)
            centers = F.normalize(new_centers, p=2, dim=1)

        if n_centers < self.sub_proto_num:
            centers = torch.cat([centers, centers[-1:].expand(self.sub_proto_num - n_centers, -1)], dim=0)
        return centers

    def prototype_class_scores(self, z, prototypes):
        """Score each node against class prototypes with cosine similarity.

        Args:
            z: Node embedding matrix of shape ``[N, D]``.
            prototypes: Prototype tensor shaped either ``[C, D]`` or
                ``[C, num_proto, D]``.

        Returns:
            Class score matrix of shape ``[N, C]``.
        """
        z_norm = F.normalize(z, p=2, dim=1)
        if prototypes.dim() == 2:
            p_norm = F.normalize(prototypes, p=2, dim=1)
            return torch.mm(z_norm, p_norm.t())
        n_classes, n_sub, dim = prototypes.shape
        p_norm = F.normalize(prototypes.reshape(n_classes * n_sub, dim), p=2, dim=1)
        sub_scores = torch.mm(z_norm, p_norm.t()).view(z.size(0), n_classes, n_sub)
        return sub_scores.max(dim=2).values

    def get_clean_set_and_prototypes(self, logits, z, noisy_labels, mask, aum_scores=None):
        """Select clean nodes and summarize them into class prototypes.

        Args:
            logits: Current class logits.
            z: Current node embeddings.
            noisy_labels: Current pseudo/noisy labels.
            mask: Boolean mask limiting candidate nodes.
            aum_scores: Optional AUM-style ranking scores.

        Returns:
            Tuple ``(clean_mask, prototypes)`` where ``clean_mask`` marks the
            selected clean nodes and ``prototypes`` stores class anchors.
        """
        probs = F.softmax(logits, dim=1)
        conf, preds = probs.max(dim=1)
        clean_mask = torch.zeros_like(mask, dtype=torch.bool)
        if self.sub_proto_num > 1:
            prototypes = torch.zeros(self.data.n_classes, self.sub_proto_num, z.shape[1], device=self.device)
        else:
            prototypes = torch.zeros(self.data.n_classes, z.shape[1], device=self.device)

        use_aum = (
            aum_scores is not None
            and torch.isfinite(aum_scores).all()
            and aum_scores.abs().sum().item() > 0
        )

        for cls in range(self.data.n_classes):
            base_candidate = (noisy_labels == cls) & mask
            agree_candidate = base_candidate & (preds == cls)
            candidate_mask = agree_candidate if agree_candidate.sum().item() >= self.prototype_min_agree else base_candidate
            idx = candidate_mask.nonzero(as_tuple=True)[0]
            if idx.numel() == 0:
                continue

            cls_scores = aum_scores[idx] if use_aum else conf[idx]
            k = min(idx.numel(), self.clean_top_k)
            _, topk_local_idx = torch.topk(cls_scores, k)
            final_idx = idx[topk_local_idx]
            clean_mask[final_idx] = True
            prototypes[cls] = self.build_sub_prototypes(z, final_idx)

        for cls in range(self.data.n_classes):
            if prototypes[cls].abs().sum() == 0:
                fallback_idx = (preds == cls).nonzero(as_tuple=True)[0]
                if fallback_idx.numel() == 0:
                    fallback_idx = torch.arange(z.size(0), device=self.device)
                prototypes[cls] = self.build_sub_prototypes(z, fallback_idx)

        return clean_mask, prototypes

    def assign_by_prototypes(self, z, prototypes):
        """Assign each node to the nearest prototype-defined class.

        Args:
            z: Node embedding matrix.
            prototypes: Prototype tensor returned by
                ``get_clean_set_and_prototypes``.

        Returns:
            Tuple ``(labels, confidence)`` with the predicted class and the
            corresponding similarity score for each node.
        """
        scores = self.prototype_class_scores(z, prototypes)
        sims = ((scores.clamp(-1.0, 1.0) + 1.0) * 0.5).clamp(0.0, 1.0)
        sim_conf, sim_label = sims.max(dim=1)
        return sim_label, sim_conf

    def get_prediction(self, features, adj, label=None, mask=None):
        """Run RECOVER inference and optionally compute loss/accuracy.

        Args:
            features: Node feature matrix.
            adj: Unused placeholder kept for compatibility with the base API.
            label: Optional target labels.
            mask: Optional boolean or index mask.

        Returns:
            Tuple ``(output, loss, metric)``.
        """
        if self.model is None:
            raise RuntimeError("recover_Predictor model is not initialized. Call train() first.")
        features = features.to(device=self.device, dtype=torch.float32)
        gamma_local = self._compute_active_local_gamma(features)
        output, _ = self._forward_model(features, gamma_local)

        loss, metric = None, None
        if label is not None and mask is not None:
            label = label.to(self.device).long() if torch.is_tensor(label) else torch.as_tensor(label, device=self.device).long()
            mask = self._convert_to_bool_mask(mask)
            if mask.sum() == 0:
                loss = output.new_tensor(0.0)
                metric = 0.0
            else:
                loss = self.loss_fn(output[mask], label[mask])
                metric = (output[mask].argmax(1) == label[mask]).float().mean().item()
        return output, loss, metric

    def evaluate(self, label, mask):
        """Evaluate RECOVER on a labeled node subset.

        Args:
            label: Ground-truth labels for the full graph.
            mask: Boolean or index mask selecting evaluation nodes.

        Returns:
            Tuple ``(loss, metric)`` on the selected nodes.
        """
        self.model.eval()
        with torch.no_grad():
            _, loss, metric = self.get_prediction(self.feats, self.adj, label, mask)
        return loss, metric

    def test(self, mask):
        """Evaluate RECOVER on the test mask.

        Args:
            mask: Boolean or index mask selecting test nodes.

        Returns:
            Tuple ``(loss, metric)`` on the test nodes.
        """
        return self.evaluate(self.clean_label, mask)

    def train_one_round(self, it_num):
        """Run one outer RECOVER iteration.

        This phase trains the backbone, updates the routing parameters on
        clean nodes, and keeps the best inner checkpoint.

        Args:
            it_num: Zero-based outer-iteration index.

        Returns:
            Best validation accuracy reached during this iteration.
        """
        inner_best_val = -1.0
        inner_best_state = None
        inner_best_aum_scores = None
        inner_patience_cnt = 0
        tri_aum_scores = torch.zeros(self.feats.shape[0], device=self.device)
        tri_aum_steps = 0
        epochs_completed = 0
        self.prev_epoch_prediction_logits = None

        for epoch in range(int(self.conf.training["n_epochs"])):
            self.model.train()
            epochs_completed = epoch + 1
            is_warmup = epoch < self.warmup_epochs

            mask = torch.rand(self.feats.size(1), device=self.device) < 0.3
            masked_feats = self.feats.clone()
            masked_feats[:, mask] = 0.0
            clean_mask = torch.zeros_like(self.train_mask)

            if not is_warmup:
                with torch.no_grad():
                    logits_curr, z_curr = self._forward_model(self.feats, self._compute_active_local_gamma(self.feats))
                    clean_mask, _ = self.get_clean_set_and_prototypes(
                        logits_curr,
                        z_curr,
                        self.noisy_label,
                        self.train_mask,
                        aum_scores=tri_aum_scores / max(1, tri_aum_steps),
                    )

            self.optim_net.zero_grad()
            gamma_local = None if is_warmup else self._compute_active_local_gamma(masked_feats)
            logits, _ = self._forward_model(masked_feats, gamma_local)
            loss_net = self.class_balanced_ce(logits, self.noisy_label, self.train_mask)
            loss_net.backward()
            torch.nn.utils.clip_grad_norm_(self.net_params, 5.0)
            self.optim_net.step()

            if (not is_warmup) and clean_mask.sum() > 0:
                self.optim_gamma.zero_grad()
                noisy_features = F.dropout(self.feats, p=0.8, training=True)
                logits_gamma, _ = self._forward_model(
                    noisy_features, self._compute_active_local_gamma(noisy_features)
                )
                loss_gamma = F.cross_entropy(logits_gamma[clean_mask], self.noisy_label[clean_mask])
                loss_gamma.backward()
                self.optim_gamma.step()

            with torch.no_grad():
                self.model.eval()
                logits_val, _ = self._forward_model(
                    self.feats, None if is_warmup else self._compute_active_local_gamma(self.feats)
                )
                acc_val = (logits_val[self.val_mask].argmax(1) == self.clean_label[self.val_mask]).float().mean().item()
                tri_aum_scores += self.compute_label_margin(logits_val, self.noisy_label)
                tri_aum_steps += 1
                self._update_local_gamma_cache(logits_val)

                if acc_val > inner_best_val:
                    inner_best_val = acc_val
                    inner_best_state = deepcopy(self.model.state_dict())
                    inner_best_aum_scores = tri_aum_scores / max(1, tri_aum_steps)
                    inner_patience_cnt = 0
                else:
                    inner_patience_cnt += 1

                if self.debug_mode and (epoch % self.debug_interval == 0):
                    test_acc = (logits_val[self.test_mask].argmax(1) == self.clean_label[self.test_mask]).float().mean().item()
                    selector = self.model.get_view_selector(
                        local_available=True,
                        device=self.device,
                        dtype=torch.float32,
                        stochastic=False,
                    ).mean(dim=0)
                    print(
                        f"Iter {it_num + 1:02d} | Ep {epoch:04d} | "
                        f"Val Acc {acc_val:.4f} (Best {inner_best_val:.4f}) | "
                        f"Test Acc {test_acc:.4f} | "
                        f"SelMean [Glb:{selector[0]:.2f}, Feat:{selector[1]:.2f}, Conf:{selector[2]:.2f}]"
                    )

            if (epoch + 1) >= self.inner_patience and inner_patience_cnt >= self.inner_patience:
                break

        if inner_best_state is not None:
            self.model.load_state_dict(inner_best_state)
            self.model.eval()
            with torch.no_grad():
                logits_best, _ = self._forward_model(self.feats, self._compute_active_local_gamma(self.feats))
                self._update_local_gamma_cache(logits_best)
        self.last_tri_aum_scores = (
            inner_best_aum_scores if inner_best_aum_scores is not None else tri_aum_scores / max(1, tri_aum_steps)
        )
        self.total_epochs_trained += epochs_completed
        return inner_best_val

    def generate_pseudo_labels(self, logits, z):
        """Generate new labels from prototype agreement.

        Args:
            logits: Current class logits.
            z: Current node embeddings.

        Returns:
            Updated label vector of shape ``[N]``. Low-similarity nodes keep
            their previous noisy labels.
        """
        clean_mask, prototypes = self.get_clean_set_and_prototypes(
            logits,
            z,
            self.noisy_label,
            self.train_mask,
            aum_scores=getattr(self, "last_tri_aum_scores", None),
        )
        _, max_sims = self.assign_by_prototypes(z, prototypes)
        probs = F.softmax(logits, dim=1)
        confs, pred_labels = probs.max(dim=1)
        new_labels = pred_labels.clone()
        mask_low_sim = max_sims < 0.9
        new_labels[mask_low_sim] = self.noisy_label[mask_low_sim]
        self.last_relabel_reliable_mask = (~mask_low_sim).detach()
        self.last_pseudo_confidence = torch.minimum(max_sims.detach(), confs.detach())
        self.last_pseudo_confidence[mask_low_sim] = 0.0
        return new_labels

    def update_train_mask_with_reliable_pseudo_labels(self):
        """Expand the training mask with relabel-accepted nodes.

        Returns:
            Number of newly added training nodes.
        """
        relabel_mask = getattr(self, "last_relabel_reliable_mask", None)
        if relabel_mask is None:
            return 0
        reliable_idx = ((~self.train_mask) & relabel_mask).nonzero(as_tuple=True)[0]
        if reliable_idx.numel() == 0:
            return 0
        if self.expand_train_max_add > 0 and reliable_idx.numel() > self.expand_train_max_add:
            _, order = torch.topk(self.last_pseudo_confidence[reliable_idx], k=self.expand_train_max_add)
            reliable_idx = reliable_idx[order]
        self.train_mask[reliable_idx] = True
        return int(reliable_idx.numel())

    def train(self):
        """Run the full RECOVER outer loop.

        Returns:
            Result dictionary with final train/valid/test accuracy.
        """
        if self.debug_mode:
            print(f"\n[Start RECOVER Training] Max Iters: {self.max_iters}")

        best_val_acc = -1.0
        best_model_state = None
        best_noisy_label = None
        best_train_mask = None
        patience_cnt = 0
        self.total_epochs_trained = 0
        self.total_outer_iterations = 0

        self._init_model()
        for it in range(self.max_iters):
            self.total_outer_iterations = it + 1
            round_val_acc = self.train_one_round(it)

            if round_val_acc > best_val_acc:
                best_val_acc = round_val_acc
                best_model_state = deepcopy(self.model.state_dict())
                best_noisy_label = self.noisy_label.clone()
                best_train_mask = self.train_mask.clone()
                patience_cnt = 0
            else:
                patience_cnt += 1
                if patience_cnt > self.outer_patience_limit:
                    if best_model_state is not None:
                        self.model.load_state_dict(best_model_state)
                        self.noisy_label = best_noisy_label
                        self.train_mask = best_train_mask
                    break

            with torch.no_grad():
                logits, z = self._forward_model(self.feats, self._compute_active_local_gamma(self.feats))
            new_labels = self.generate_pseudo_labels(logits, z)
            change_ratio = (new_labels != self.noisy_label).float().mean().item()
            self.noisy_label = new_labels.detach().clone()
            added_train = self.update_train_mask_with_reliable_pseudo_labels()

            if self.debug_mode:
                print(
                    f"Iteration {it + 1:02d} | Label Change {change_ratio * 100:.2f}% | Added Train {added_train}"
                )

        self.model.eval()
        with torch.no_grad():
            logits, _ = self._forward_model(self.feats, self._compute_active_local_gamma(self.feats))
            train_acc = (logits[self.train_mask].argmax(1) == self.noisy_label[self.train_mask]).float().mean().item()
            test_acc = (logits[self.test_mask].argmax(1) == self.clean_label[self.test_mask]).float().mean().item()

        self.result["train"] = train_acc
        self.result["valid"] = best_val_acc
        self.result["test"] = test_acc
        self.total_time = time.time() - self.start_time

        if self.debug_mode:
            print(f"[Final Result] Best Val Acc: {best_val_acc:.4f} | Final Test Acc: {test_acc:.4f}")
        return self.result
