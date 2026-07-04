import torch
from torch import nn

class RankingLosses:
    @staticmethod
    def get_bce_loss():
        return nn.BCEWithLogitsLoss()
        
    @staticmethod
    def get_pairwise_margin_loss(margin: float = 1.0):
        return nn.MarginRankingLoss(margin=margin)
