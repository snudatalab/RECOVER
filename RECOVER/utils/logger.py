class SingleExpRecorder:
    """
    Lightweight early-stopping recorder used by the standalone RECOVER release.

    The original project contains richer logging utilities for large experiment
    sweeps. For the public RECOVER release we keep only the logic required by
    `Base_Predictor` so that the training path stays compact and reproducible.
    """

    def __init__(self, patience=100, criterion=None):
        self.patience = patience
        self.criterion = criterion
        self.best_loss = 1e8
        self.best_metric = -1
        self.wait = 0

    def add(self, loss_val, metric_val):
        """Register one validation observation and report improvement/stop."""
        if self.criterion is None:
            improved = True
        elif self.criterion == "loss":
            improved = loss_val < self.best_loss
        elif self.criterion == "metric":
            improved = metric_val > self.best_metric
        elif self.criterion == "either":
            improved = loss_val < self.best_loss or metric_val > self.best_metric
        elif self.criterion == "both":
            improved = loss_val < self.best_loss and metric_val > self.best_metric
        else:
            raise NotImplementedError(f"Unknown criterion: {self.criterion}")

        if improved:
            self.best_metric = metric_val
            self.best_loss = loss_val
            self.wait = 0
        else:
            self.wait += 1

        should_stop = bool(self.patience) and self.wait >= self.patience
        return improved, should_stop
