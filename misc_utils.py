from collections import namedtuple
import numpy as np
import random
import torch
import torch.nn as nn
from string_dataset_helpers import StringDatasetHelper

#Instead of using argparse, we set all configs in a namedtuple

#This namedtuple is for the embedding learner
#embedding_dimension: must match SelectivityEstimatorConfigs.embedding_dimension
#margin: for triplet learning.
#channel_size: how many channels of information needed for Conv1D function. 8 is a good value
AstridEmbedLearnerConfigs = namedtuple('AstridEmbedLearnerConfigs',
    ['embedding_dimension', 'batch_size', 'num_epochs', 'margin', 'device', 'lr',
    'channel_size', 'log_by_batch'])

#StringFrequencyConfigs contains the info needed for extracting vocabulary and training embedding model.
#string_list_file_name => list of strings one in each line.
#   This is used to get the alphabets, find max size of strings etc
#selectivity_file_name => csv file with two columns: string, selectivity
#triplets_file_name => each row contains (anchor, positive, negative) triplets
StringFrequencyConfigs = namedtuple('StringFrequencyConfigs',
    ['string_list_file_name', 'selectivity_file_name', 'triplets_file_name'])

#configuration for selectivity estimator.
#min_val and max_val are for unnormalizing the selectivities.
#it will be set in the main function
SelectivityEstimatorConfigs = namedtuple('SelectivityEstimatorConfigs',
    ['embedding_dimension', 'batch_size', 'num_epochs', 'device', 'lr',
    'embedding_model_file_name', 'selectivity_model_file_name',
    'embedding_log_file_name', 'selectivity_log_file_name',
    'prediction_file_name',
    'log_by_batch',
    'model_type', 'loss_type', 'norm_type'])

def initialize_random_seeds(seed_val=1234):
    torch.manual_seed(seed_val)
    np.random.seed(seed_val)
    random.seed(seed_val)

def setup_vocabulary(string_list_file_name):
    string_helper = StringDatasetHelper()
    string_helper.extract_alphabets(string_list_file_name)
    return string_helper

def get_number_of_trainable_parameters(model):
    model_parameters = filter(lambda p: p.requires_grad, model.parameters())
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


class BaseNormalizer:
    def fit(self, labels):
        raise NotImplementedError

    def transform(self, labels):
        raise NotImplementedError

    def fit_transform(self, labels):
        self.fit(labels)
        return self.transform(labels)

    def unnormalize_torch(self, vals):
        raise NotImplementedError

    def to_log_torch(self, vals, eps=1e-8):
        raise NotImplementedError


class LogMinMaxNormalizer(BaseNormalizer):
    def __init__(self, min_val=None, max_val=None, eps=1e-8):
        self.min_val = min_val
        self.max_val = max_val
        self.eps = eps

    def fit(self, labels):
        log_labels = np.log(np.asarray(labels, dtype=np.float64))
        if self.min_val is None:
            self.min_val = float(log_labels.min())
        if self.max_val is None:
            self.max_val = float(log_labels.max())
        if abs(self.max_val - self.min_val) < self.eps:
            self.max_val = self.min_val + 1.0
        return self

    def transform(self, labels):
        log_labels = np.log(np.asarray(labels, dtype=np.float64))
        return (log_labels - self.min_val) / (self.max_val - self.min_val)

    def to_log_torch(self, vals, eps=1e-8):
        return (vals * (self.max_val - self.min_val)) + self.min_val

    def unnormalize_torch(self, vals):
        return torch.exp(self.to_log_torch(vals))

class LogOnlyNormalizer(BaseNormalizer):
    def __init__(self):
        self.min_val = 0.0
        self.max_val = 1.0

    def fit(self, labels):
        return self

    def transform(self, labels):
        return np.log(np.asarray(labels, dtype=np.float64))

    def to_log_torch(self, vals, eps=1e-8):
        return vals

    def unnormalize_torch(self, vals):
        return torch.exp(vals)

class MinMaxOnlyNormalizer(BaseNormalizer):
    def __init__(self, min_val=None, max_val=None, eps=1e-8):
        self.min_val = min_val
        self.max_val = max_val
        self.eps = eps

    def fit(self, labels):
        arr = np.asarray(labels, dtype=np.float64)
        if self.min_val is None:
            self.min_val = float(arr.min())
        if self.max_val is None:
            self.max_val = float(arr.max())
        if abs(self.max_val - self.min_val) < self.eps:
            self.max_val = self.min_val + 1.0
        return self

    def transform(self, labels):
        arr = np.asarray(labels, dtype=np.float64)
        return (arr - self.min_val) / (self.max_val - self.min_val)

    def unnormalize_torch(self, vals):
        return (vals * (self.max_val - self.min_val)) + self.min_val

    def to_log_torch(self, vals, eps=1e-8):
        unnorm = torch.clamp(self.unnormalize_torch(vals), min=eps)
        return torch.log(unnorm)

class ClippedLogMinMaxNormalizer(BaseNormalizer):
    def __init__(self, min_val=None, max_val=None, eps=1e-8):
        self.min_val = min_val
        self.max_val = max_val
        self.eps = eps

    def fit(self, labels):
        log_labels = np.log(np.asarray(labels, dtype=np.float64))
        if self.min_val is None:
            self.min_val = float(log_labels.min())
        if self.max_val is None:
            self.max_val = float(log_labels.max())
        if abs(self.max_val - self.min_val) < self.eps:
            self.max_val = self.min_val + 1.0
        return self

    def transform(self, labels):
        log_labels = np.log(np.asarray(labels, dtype=np.float64))
        return 0.1 + 0.8 * ((log_labels - self.min_val) / (self.max_val - self.min_val))

    def to_log_torch(self, vals, eps=1e-8):
        return (((vals - 0.1) / 0.8) * (self.max_val - self.min_val)) + self.min_val

    def unnormalize_torch(self, vals):
        return torch.exp(self.to_log_torch(vals))


class LogZScoreNormalizer(BaseNormalizer):
    def __init__(self, mean=None, std=None, eps=1e-8):
        self.mean = mean
        self.std = std
        self.eps = eps

    def fit(self, labels):
        log_labels = np.log(np.asarray(labels, dtype=np.float64))
        if self.mean is None:
            self.mean = float(log_labels.mean())
        if self.std is None:
            self.std = float(log_labels.std())
            if self.std < self.eps:
                self.std = 1.0
        return self

    def transform(self, labels):
        log_labels = np.log(np.asarray(labels, dtype=np.float64))
        return (log_labels - self.mean) / self.std

    def to_log_torch(self, vals, eps=1e-8):
        return (vals * self.std) + self.mean

    def unnormalize_torch(self, vals):
        return torch.exp(self.to_log_torch(vals))


NORMALIZER_CLASSES = {
    "log_minmax": LogMinMaxNormalizer,
    "log_only": LogOnlyNormalizer,
    "minmax_only": MinMaxOnlyNormalizer,
    "clipped_log_minmax": ClippedLogMinMaxNormalizer,
    "z_score": LogZScoreNormalizer,
}

def build_normalizer(norm_type):
    if norm_type not in NORMALIZER_CLASSES:
        available = list(NORMALIZER_CLASSES.keys())
        raise ValueError(f"Unknown normalizer: '{norm_type}'. Available: {available}")

    return NORMALIZER_CLASSES[norm_type]()


def compute_qerrors_with_normalizer(preds, targets, normalizer, eps=1e-8):
    p = torch.clamp(normalizer.unnormalize_torch(preds).view(-1), min=eps)
    t = torch.clamp(normalizer.unnormalize_torch(targets).view(-1), min=eps)
    q = torch.where(p > t, p / t, t / p)
    return q.detach().cpu().tolist()


def sel_loss_qerror(preds, targets, normalizer, eps=1e-8):
    p = torch.clamp(normalizer.unnormalize_torch(preds).view(-1), min=eps)
    t = torch.clamp(normalizer.unnormalize_torch(targets).view(-1), min=eps)
    q = torch.where(p > t, p / t, t / p)
    return torch.mean(q)

def sel_loss_weight_qerror(preds, targets, normalizer, eps=1e-8):
    p = torch.clamp(normalizer.unnormalize_torch(preds).view(-1), min=eps)
    t = torch.clamp(normalizer.unnormalize_torch(targets).view(-1), min=eps)
    q = torch.where(p > t, p / t, t / p)
    return torch.mean(q * t)

def sel_loss_log_weight_qerror(preds, targets, normalizer, eps=1e-8):
    p = torch.clamp(normalizer.unnormalize_torch(preds).view(-1), min=eps)
    t = torch.clamp(normalizer.unnormalize_torch(targets).view(-1), min=eps)
    q = torch.where(p > t, p / t, t / p)
    weights = torch.clamp(normalizer.to_log_torch(targets, eps=eps).view(-1), min=0.0)
    return torch.mean(q * weights)

def sel_loss_l1(preds, targets, normalizer):
    p = preds.view(-1)
    t = targets.view(-1)
    return nn.functional.l1_loss(p, t)

def sel_loss_weight_l1(preds, targets, normalizer, eps=1e-8):
    p = preds.view(-1)
    t = targets.view(-1)
    weights = torch.clamp(normalizer.unnormalize_torch(targets).view(-1), min=eps)
    return nn.functional.l1_loss(p, t, weight=weights)

def sel_loss_log_weight_l1(preds, targets, normalizer, eps=1e-8):
    p = preds.view(-1)
    t = targets.view(-1)
    weights = torch.clamp(normalizer.to_log_torch(targets, eps=eps).view(-1), min=0.0)
    return nn.functional.l1_loss(p, t, weight=weights)

def sel_loss_safe_qerror(preds, targets, normalizer, max_log_err=10.0, eps=1e-8):
    log_p = normalizer.to_log_torch(preds, eps=eps).view(-1)
    log_t = normalizer.to_log_torch(targets, eps=eps).view(-1)
    log_diff = torch.clamp(torch.abs(log_p - log_t), max=max_log_err)
    return torch.mean(torch.exp(log_diff))

def sel_loss_tail_huber(preds, targets, normalizer, beta=0.5, eps=1e-8):
    p = preds.view(-1)
    t = targets.view(-1)
    raw_log_t = normalizer.to_log_torch(targets, eps=eps).view(-1)
    weights = torch.clamp(raw_log_t, min=0.0) + 1.0
    element_loss = nn.functional.smooth_l1_loss(p, t, reduction="none", beta=beta)
    return torch.mean(weights * element_loss)

SELECTIVITY_LOSS_FUNCTIONS = {
    "qerror" : sel_loss_qerror,
    "weighted_qerror" : sel_loss_weight_qerror,
    "log_weighted_qerror" : sel_loss_log_weight_qerror,
    "linear_l1" : sel_loss_l1,
    "weighted_linear_l1" : sel_loss_weight_l1,
    "log_weighted_linear_l1" : sel_loss_log_weight_l1,

    "safe_qerror" : sel_loss_safe_qerror,
    "weighted_smoothl1" : sel_loss_tail_huber,
}

def build_sel_loss_fn(loss_type):
    if loss_type not in SELECTIVITY_LOSS_FUNCTIONS:
        available = list(SELECTIVITY_LOSS_FUNCTIONS.keys())
        raise ValueError(f"Unknown loss_fn: '{loss_type}'. Available: {available}")

    return SELECTIVITY_LOSS_FUNCTIONS[loss_type]