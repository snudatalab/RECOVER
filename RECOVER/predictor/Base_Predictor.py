import time
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from copy import deepcopy
from utils.functional import accuracy
from utils.logger import SingleExpRecorder


class Predictor:
    """Shared training/evaluation scaffold for the public RECOVER release."""

    def __init__(self, conf, data, device="cuda:0"):
        """Create a predictor wrapper and initialize shared runtime state.

        Args:
            conf: Experiment configuration object.
            data: Dataset bundle with features, graph, labels, and masks.
            device: Target torch device string.
        """
        super(Predictor, self).__init__()
        self.conf = conf
        self.device = torch.device(device)
        self.general_init(conf, data)
        self.method_init(conf, data)

    def general_init(self, conf, data):
        """Load dataset tensors and basic training utilities.

        Args:
            conf: Experiment configuration object.
            data: Dataset bundle containing graph tensors and masks.

        Returns:
            None. Shared attributes are stored on ``self``.
        """
        self.loss_fn = F.binary_cross_entropy_with_logits if data.n_classes == 1 else F.cross_entropy
        self.metric = roc_auc_score if data.n_classes == 1 else accuracy
        self.edge_index = data.adj.indices()
        self.adj = data.adj if self.conf.dataset["sparse"] else data.adj.to_dense()
        self.recoder = SingleExpRecorder(self.conf.training["patience"], self.conf.training["criterion"])
        self.feats = data.feats
        self.n_nodes = data.n_nodes
        self.n_classes = data.n_classes
        self.clean_label = data.labels
        self.noisy_label = data.noisy_label
        self.train_mask = data.train_masks
        self.val_mask = data.val_masks
        self.test_mask = data.test_masks
        self.result = {"train": -1, "valid": -1, "test": -1}
        self.weights = None
        self.start_time = time.time()
        self.total_time = -1
        self.total_epochs_trained = 0

    def method_init(self, conf, data):
        """Hook for method-specific initialization.

        Args:
            conf: Experiment configuration object.
            data: Dataset bundle.

        Returns:
            None. Child classes usually create the model and optimizers here.
        """
        self.model = None
        self.optim = None
        return None

    def get_prediction(self, features, adj, label=None, mask=None):
        """Run a forward pass and optionally compute loss/metric.

        Args:
            features: Node feature matrix.
            adj: Graph propagation matrix.
            label: Optional target labels.
            mask: Optional boolean or index mask selecting evaluation nodes.

        Returns:
            Tuple ``(output, loss, metric)`` where loss/metric are ``None``
            when labels or masks are not provided.
        """
        output = self.model(features, adj)
        if not isinstance(label, torch.Tensor):
            label = torch.as_tensor(label, device=output.device)

        if isinstance(output, tuple):
            output = output[0]
        if not isinstance(mask, torch.Tensor):
            mask = torch.tensor(mask, device=output.device)

        loss, acc = None, None
        if (label is not None) and (mask is not None):
            loss = self.loss_fn(output[mask], label[mask])
            acc = self.metric(label[mask].cpu().numpy(), output[mask].detach().cpu().numpy())
        return output, loss, acc

    def train(self):
        """Train a baseline predictor with one inner training loop.

        Returns:
            A result dictionary with train/valid/test metrics.
        """
        epochs_completed = 0
        for epoch in range(self.conf.training["n_epochs"]):
            improve = ""
            self.model.train()
            self.optim.zero_grad()
            features, adj = self.feats, self.adj
            output, loss_train, acc_train = self.get_prediction(features, adj, self.noisy_label, self.train_mask)
            loss_train.backward()
            self.optim.step()
            epochs_completed = epoch + 1

            loss_val, acc_val = self.evaluate(self.clean_label, self.val_mask)
            flag, flag_earlystop = self.recoder.add(loss_val, acc_val)
            if flag:
                improve = "*"
                self.total_time = time.time() - self.start_time
                self.best_val_loss = loss_val
                self.result["valid"] = acc_val
                self.result["train"] = acc_train
                self.weights = deepcopy(self.model.state_dict())
            elif flag_earlystop:
                break

            if self.conf.training["debug"]:
                print(
                    "Epoch {:05d} | Loss(train) {:.4f} | Acc(train) {:.4f} | Loss(val) {:.4f} | Acc(val) {:.4f} | {}".format(
                        epoch + 1, loss_train, acc_train, loss_val, acc_val, improve))

        self.total_epochs_trained = epochs_completed
        loss_test, acc_test = self.test(self.test_mask)
        self.result["test"] = acc_test
        if self.conf.training["debug"]:
            print("Optimization Finished!")
            print("Time(s): {:.4f}".format(self.total_time))
            print("Loss(test) {:.4f} | Acc(test) {:.4f}".format(loss_test, acc_test))
        return self.result

    def evaluate(self, label, mask):
        """Evaluate the current model on a labeled node subset.

        Args:
            label: Ground-truth labels for the full graph.
            mask: Boolean or index mask selecting evaluation nodes.

        Returns:
            Tuple ``(loss, metric)`` on the selected nodes.
        """
        self.model.eval()
        features, adj = self.feats, self.adj
        with torch.no_grad():
            logits, loss, acc = self.get_prediction(features, adj, label, mask)

            if isinstance(logits, tuple):
                logits = logits[0]
            logits_masked = logits[mask]
            label_masked = label[mask]

            if self.n_classes == 2:
                probs = F.softmax(logits_masked, dim=1)[:, 1]
                prob_np = probs.cpu().numpy()
                label_np = label_masked.cpu().numpy()
                try:
                    metric = roc_auc_score(label_np, prob_np)
                except ValueError:
                    metric = 0.0
            else:
                metric = acc

        return loss, metric

    def test(self, mask):
        """Evaluate the best validation checkpoint on the test split.

        Args:
            mask: Boolean or index mask selecting test nodes.

        Returns:
            Tuple ``(loss, metric)`` on the test nodes.
        """
        if self.weights is not None:
            self.model.load_state_dict(self.weights)
        return self.evaluate(self.clean_label, mask)
