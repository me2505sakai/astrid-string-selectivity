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


class LogMinMaxNormalizer:
    def __init__(self, min_val=None, max_val=None):
        self.min_val = min_val
        self.max_val = max_val

    def fit_transform(self, labels):
        labels = np.array([np.log(float(l)) for l in labels])
        if self.min_val is None:
            self.min_val = labels.min()
        if self.max_val is None:
            self.max_val = labels.max()
        labels_norm = (labels - self.min_val) / (self.max_val - self.min_val)
        # Threshold labels
        labels_norm = np.minimum(labels_norm, 1.0)
        labels_norm = np.maximum(labels_norm, 0.0)
        return labels_norm

    def unnormalize_torch(self, vals):
        vals = (vals * (self.max_val - self.min_val)) + self.min_val
        return torch.exp(vals)

class LogOnlyNormalizer:
    def __init__(self):
        self.min_val = 0.0
        self.max_val = 1.0

    def fit_transform(self, labels):
        return np.array([np.log(float(l)) for l in labels])

    def unnormalize_torch(self, vals):
        return torch.exp(vals)

class MinMaxOnlyNormalizer:
    def __init__(self, min_val=None, max_val=None):
        self.min_val = min_val
        self.max_val = max_val

    def fit_transform(self, labels):
        labels = np.array([float(l) for l in labels])
        if self.min_val is None:
            self.min_val = labels.min()
        if self.max_val is None:
            self.max_val = labels.max()
        labels_norm = (labels - self.min_val) / (self.max_val - self.min_val)
        # Threshold labels
        labels_norm = np.minimum(labels_norm, 1.0)
        labels_norm = np.maximum(labels_norm, 0.0)
        return labels_norm

    def unnormalize_torch(self, vals):
        return (vals * (self.max_val - self.min_val)) + self.min_val

class ClippedLogMinMaxNormalizer:
    def __init__(self, min_val=None, max_val=None):
        self.min_val = min_val
        self.max_val = max_val

    def fit_transform(self, labels):
        labels = np.array([np.log(float(l)) for l in labels])
        if self.min_val is None:
            self.min_val = labels.min()
        if self.max_val is None:
            self.max_val = labels.max()
        labels_norm = 0.1 + 0.8 * (
            (labels - self.min_val) / (self.max_val - self.min_val)
        )
        labels_norm = np.minimum(labels_norm, 0.9)
        labels_norm = np.maximum(labels_norm, 0.1)
        return labels_norm

    def unnormalize_torch(self, vals):
        vals = (((vals - 0.1) / 0.8) * (self.max_val - self.min_val)) + self.min_val
        return torch.exp(vals)


class LogZScoreNormalizer:
    def __init__(self, mean=None, std=None, eps=1e-8):
        self.mean = mean
        self.std = std
        self.eps = eps

    def fit_transform(self, labels):
        log_labels = np.log(np.asarray(labels, dtype=np.float64))
        if self.mean is None:
            self.mean = float(log_labels.mean())
        if self.std is None:
            self.std = float(log_labels.std())
            if self.std < self.eps:
                self.std = 1.0  # すべて同じ値だった場合のゼロ除算防止
        return (log_labels - self.mean) / self.std

    def unnormalize_torch(self, vals):
        vals = (vals * self.std) + self.mean
        return torch.exp(vals)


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


def compute_qerrors_with_normalizer(preds, targets, normalizer):
    preds = normalizer.unnormalize_torch(preds)
    targets = normalizer.unnormalize_torch(targets)
    qerror = []
    for i in range(len(targets)):
        if (preds[i] > targets[i]).cpu().data.numpy()[0]:
            qerror.append((preds[i] / targets[i]).item())
        else:
            qerror.append((targets[i] / preds[i]).item())
    return qerror


def sel_loss_qerror(preds, targets, normalizer):
    p = normalizer.unnormalize_torch(preds).view(-1)
    t = normalizer.unnormalize_torch(targets).view(-1)
    q = torch.where(p > t, p / t, t / p)
    return torch.mean(q)

def sel_loss_weight_qerror(preds, targets, normalizer):
    p = normalizer.unnormalize_torch(preds).view(-1)
    t = normalizer.unnormalize_torch(targets).view(-1)
    q = torch.where(p > t, p / t, t / p)
    weights = t
    return torch.mean(q * weights)

def sel_loss_log_weight_qerror(preds, targets, normalizer):
    p = normalizer.unnormalize_torch(preds).view(-1)
    t = normalizer.unnormalize_torch(targets).view(-1)
    q = torch.where(p > t, p / t, t / p)
    weights = torch.log(t)
    return torch.mean(q * weights)

def sel_loss_l1(preds, targets, normalizer):
    p = preds.view(-1)
    t = targets.view(-1)
    return nn.functional.l1_loss(p, t)

def sel_loss_weight_l1(preds, targets, normalizer):
    p = preds.view(-1)
    t = targets.view(-1)
    unnorm_t = normalizer.unnormalize_torch(targets).view(-1)
    weights = unnorm_t
    return nn.functional.l1_loss(p, t, weight=weights)

def sel_loss_log_weight_l1(preds, targets, normalizer):
    p = preds.view(-1)
    t = targets.view(-1)
    unnorm_t = normalizer.unnormalize_torch(targets).view(-1)
    weights = torch.log(unnorm_t)
    return nn.functional.l1_loss(p, t, weight=weights)

def sel_loss_safe_qerror(preds, targets, normalizer, max_log_err=10.0):
    log_diff = torch.abs(preds.view(-1) - targets.view(-1)) * normalizer.std
    log_diff = torch.clamp(log_diff, max=max_log_err)
    return torch.mean(torch.exp(log_diff))

def sel_loss_tail_huber(preds, targets, normalizer, beta=0.5):
    p = preds.view(-1)
    t = targets.view(-1)
    raw_log_t = t * normalizer.std + normalizer.mean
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