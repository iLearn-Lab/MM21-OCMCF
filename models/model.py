import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .branch_module import GABlock
from .resnet_18 import resnet18


class BranchScore(nn.Module):
    def __init__(self, **kwargs):
        super(BranchScore, self).__init__()
        self.trans_w = nn.Linear(kwargs["node_dim"], kwargs["node_dim"], bias=False)
        self.attr_gablock = GABlock(**kwargs)
        self.attr_score = nn.Linear(self.attr_gablock.output_dim, 1)

        self.reset_parameters()

    @staticmethod
    def _init_sequential(m):
        if type(m) == nn.Linear:
            nn.init.normal_(m.weight, 0, 0.001)
            nn.init.constant_(m.bias, 0)

    def reset_parameters(self):
        self.attr_score.apply(self._init_sequential)

    def forward(self, data):
        img = data.x
        img2attr = self.trans_w(img)
        data.x = img2attr
        attr, type_mask_norm = self.attr_gablock(data)  # (Graph_N,D)
        score_attr = self.attr_score(attr)
        return img2attr, attr, score_attr, type_mask_norm


class CORL(nn.Module):
    def __init__(self, attr_aspect, **kwargs):
        super(CORL, self).__init__()
        self.attr_aspect = attr_aspect
        self.attr_branches = self._make_branch(attr_aspect, **kwargs)

    @staticmethod
    def _make_branch(attr_aspect, **kwargs):
        branches = nn.ModuleList()
        for branch in range(attr_aspect):
            branches.append(BranchScore(**kwargs))
        return branches

    def forward(self, data):
        img_node = data.x.clone()  # N,D
        img2attrs, attrs, score_attrs, type_mask_norms = [], [], [], []
        for branch in self.attr_branches:
            data.x = img_node
            img2attr, attr, score_attr, type_mask_norm = branch(data)  # (N,D),(Graph_N,D),(N,1),(1)
            img2attrs.append(img2attr)
            attrs.append(attr)
            score_attrs.append(score_attr)
            type_mask_norms.append(type_mask_norm)

        # complementarity regularization loss
        mat_feats = F.normalize(torch.stack(img2attrs, dim=1), p=2, dim=-1)  # N,branch,D
        diversity_mat = torch.bmm(mat_feats, mat_feats.transpose(1, 2))  # N,branch,branch
        eye_mat = torch.eye(diversity_mat.size(-1)).unsqueeze(0).repeat(diversity_mat.size(0), 1, 1).to(
            diversity_mat.device)
        diversity_loss = torch.pow(eye_mat - diversity_mat, exponent=2).sum()

        # type mask norm
        tot_type_mask_norm = torch.stack(type_mask_norms).mean()

        # fine score
        fine_score = torch.stack(score_attrs, dim=1).sum(dim=1)

        # fine_feature
        attr_weight = F.softmax(torch.cat(score_attrs, dim=-1), dim=-1)  # N,branch
        fine_feature = torch.bmm(attr_weight.unsqueeze(1), torch.stack(attrs, dim=1)).squeeze(1)  # N,D
        return fine_feature, fine_score, tot_type_mask_norm, diversity_loss


class CF(nn.Module):
    def __init__(self, num_node_features: int, num_cotpye: int, depth: int, nhead: int,
                 dim_feedforward: int, num_layers: int, num_category: int, num_branch: int = 5):
        super(CF, self).__init__()
        # self.cotpye_embedding = nn.Embedding(num_cotpye + 1, num_node_features)  # 加个 L1 loss 需要稀疏
        self.num_cotpye = num_cotpye
        self.num_node_features = num_node_features
        self.depth = depth
        self.nhead = nhead
        self.num_category = num_category
        self.num_negative = 1

        self.embedding = resnet18(pretrained=True, embedding_size=self.num_node_features)

        self.disentangle_gablock = CORL(attr_aspect=num_branch, node_dim=num_node_features, gnn_deep=depth,
                                        attention_head=nhead, attention_layer=num_layers,
                                        attention_feed_dim=dim_feedforward)

    def forward(self, data):
        # get img embed
        data.x = self.embedding(data.x)
        img_embed_norm = data.x.norm(2) / np.sqrt(data.x.size(0))
        disentangle_data = data.clone()

        # attr branch
        fine_feature, fine_score, attr_type_mask_norm, diversity_loss = self.disentangle_gablock(disentangle_data)

        return fine_score, attr_type_mask_norm, img_embed_norm, diversity_loss

    def bpr_loss(self, output):
        output = output.view(-1, (self.num_negative + 1))  # each row: (pos, neg, neg, neg, ..., neg)

        # the first score (pos scores) minus each remainder scores (neg scores)
        output = output[:, 0].unsqueeze(-1).expand_as(output[:, 1:]) - output[:, 1:]

        batch_acc = (output > 0).sum().item() * 1.0 / output.nelement()

        return -F.logsigmoid(output).mean(), batch_acc

    @torch.no_grad()
    def test_fitb(self, batch):
        self.eval()
        output, _, _, _ = self(batch)
        output = output.view(-1, 4)  # each row: (pos, neg, neg, neg)
        _, max_idx = output.max(dim=-1)
        return (max_idx == 0).sum().item()

    @torch.no_grad()
    def test_auc(self, batch):
        self.eval()
        output, _, _, _ = self(batch)
        return output.view(-1)

    @torch.no_grad()
    def test_retrieval(self, batch, ranking_neg_num):
        self.eval()
        output = self(batch)[0]
        return output.view(-1, ranking_neg_num + 1)
