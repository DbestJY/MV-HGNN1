# -*- coding: utf-8 -*-
from utils import *
import torch
import torch.nn as nn
import torch.nn.functional as F
import dgl
from dgl.nn.pytorch import GraphConv
from torch_geometric.nn.conv import MessagePassing
#import dgl.nn.pytorch
from GCNLayer import *
import torch
import numpy as np
from scipy import sparse

device = "cpu" if torch.cuda.is_available() else "cpu"


class SemanticAttention(nn.Module):
    def __init__(self, in_size, hidden_size=32):
        super(SemanticAttention, self).__init__()
        self.project = nn.Sequential(
            nn.Linear(in_size, hidden_size).apply(init),
            nn.Tanh(),
            nn.Linear(hidden_size, 1, bias=False).apply(init)
        )

    def forward(self, z):
        w = self.project(z).mean(0)
        beta = torch.softmax(w, dim=0) # 计算注意力权重
        beta = beta.expand((z.shape[0],) + beta.shape) # 扩展维度匹配输入
        return (beta * z).sum(1) # 加权求和


class HANLayer(nn.Module):

    def __init__(self, meta_paths, in_size, out_size, layer_num_heads, dropout):

        super(HANLayer, self).__init__()
        self.gat_layers = nn.ModuleList()
        self.gat_layers.append(GraphConv(in_size, out_size, activation=F.relu, allow_zero_in_degree=True).apply(init))
        self.semantic_attention = SemanticAttention(in_size=out_size * layer_num_heads)
        self.meta_paths = list(tuple(meta_path) for meta_path in meta_paths)
        self._cached_graph = None
        self._cached_coalesced_graph = {}

    def forward(self, g, h):
        semantic_embeddings = []
        if self._cached_graph is None or self._cached_graph is not g:
            self._cached_graph = g
            self._cached_coalesced_graph.clear()
            for meta_path in self.meta_paths:
                self._cached_coalesced_graph[meta_path] = dgl.metapath_reachable_graph(
                    g, meta_path)
        for i, meta_path in enumerate(self.meta_paths):
            new_g = self._cached_coalesced_graph[meta_path]
            semantic_embeddings.append(self.gat_layers[0](new_g, h).flatten(1))

        semantic_embeddings = torch.stack(semantic_embeddings, dim=1)  # (N, M, D * K)

        return self.semantic_attention(semantic_embeddings)  # (N, D * K)

class HAN(nn.Module):
    def __init__(self, meta_paths, in_size, hidden_size, out_size, dropout, num_heads=1):
        super(HAN, self).__init__()
        self.layers = nn.ModuleList()
        self.predict = nn.Linear(hidden_size * num_heads, out_size, bias=False).apply(init)
        self.layers.append(
            HANLayer(meta_paths, in_size, hidden_size, num_heads, dropout)
        )

    def forward(self, g, h):
        for gnn in self.layers:
            h = gnn(g, h)
        return self.predict(h)


class HAN_DTI(nn.Module):
    def __init__(self, all_meta_paths, in_size, hidden_size, out_size, dropout):
        super(HAN_DTI, self).__init__()
        self.sum_layers = nn.ModuleList()

        for i in range(0, len(all_meta_paths)):
            self.sum_layers.append(
                HAN(all_meta_paths[i], in_size[i], hidden_size[i], out_size[i], dropout))


    def forward(self, s_g, s_h_1, s_h_2):
        h1  = self.sum_layers[0](s_g[0], s_h_1) #药物通道
        h2  = self.sum_layers[1](s_g[1], s_h_2) # 蛋白通道
        return h1, h2

class GCN1(nn.Module):
    def __init__(self,in_size, hidden_size, out_size, dropout):
        super(GCN1, self).__init__()
        self.gc1 = GraphConvolution(in_size, hidden_size)
        self.gc2= GraphConvolution(hidden_size, out_size)

        self.dropout = dropout

    def forward(self, x, adj):
        x = F.relu(self.gc1(x, adj))
        x = F.dropout(x, self.dropout, training=self.training)
        x = F.relu(self.gc2(x, adj))
        x = F.dropout(x, self.dropout, training=self.training)
        return x



class MLP(nn.Module):
    def __init__(self, nfeat,):
        super(MLP, self).__init__()
        self.MLP = nn.Sequential(
            nn.Linear(nfeat, 32, bias=False).apply(init),
            nn.ELU(),
            nn.Linear(32, 2, bias=False),
            nn.LogSoftmax(dim=1))
            #nn.Sigmoid())
    def forward(self, x):
        output = self.MLP(x)
        return output

class Attention(nn.Module):
    def __init__(self, in_size, hidden_size=16):
        super(Attention, self).__init__()
        self.project = nn.Sequential(
            nn.Linear(in_size, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, 1, bias=False)
        )

    def forward(self, z):
        w = self.project(z)
        beta = torch.sigmoid(w)
        return beta * z, beta



class DMNDTI(nn.Module):
    def __init__(self, hidden_size1, dropout):
        super(DMNDTI, self).__init__()

        #加入的
        hidden_size2 = int(hidden_size1/2) # 64
        # hidden_size3 = int(hidden_size1*2) # 256
        self.linear = nn.Linear (100,hidden_size2)
        self.sim = GraphConv(hidden_size2, hidden_size2)
        self.gcn = GraphConv(hidden_size2, hidden_size2)
        self.semantic = SemanticAttention(hidden_size2)
        self.linear1 = nn.Linear(100, hidden_size2)
        self.sim1 = GraphConv(hidden_size2, hidden_size2)
        self.gcn1 = GraphConv(hidden_size2, hidden_size2)
        self.semantic1 = SemanticAttention(hidden_size2)
        self.featuresim = GraphConv(hidden_size2, hidden_size2)
        self.featuresim1 = GraphConv(hidden_size2, hidden_size2)
        self.CGCN = GCN1(hidden_size1, hidden_size1, hidden_size2, dropout)
        self.a = nn.Parameter(torch.zeros(size=(hidden_size1, 1)))

        nn.init.xavier_uniform_(self.a.data, gain=1.414)
        self.attention = Attention(hidden_size2) # 64
        self.MLP = MLP(hidden_size2)


    def forward(self, graph, dateset_index, data, all_meta_paths, d1_sim, p1_sim, dfeature_sim, pfeature_sim, iftrain=True, d=None, p=None):
        if iftrain:
            d1 = torch.tensor(np.loadtxt(
                "D:\新建文件夹\论文代码\生物\DMHGNN-main\DMHGNN-main\dtiseed\DAE_model\drug_dae.txt"))  # 2634，100
            p1 = torch.tensor(
                np.loadtxt("D:\新建文件夹\论文代码\生物\DMHGNN-main\DMHGNN-main\dtiseed\DAE_model\protein_dae.txt"))
            d1 = d1.to(torch.float32)
            p1 = p1.to(torch.float32)
            d1 = self.linear (d1)
            p1 = self.linear1 (p1) # 100->64
            d1_sim = self.sim(d1_sim, d1) #相似性聚合
            p1_sim = self.sim1(p1_sim, p1)
            dfeature_sim = self.featuresim(dfeature_sim, d1)  # 相似性聚合
            pfeature_sim = self.featuresim1(pfeature_sim, p1)
            dd_graph = graph[0]['drug', 'dd', 'drug']
            dd_graph = dgl.add_self_loop(dd_graph)  # 确保添加自环
            pp_graph = graph[1]['protein', 'pp', 'protein']
            pp_graph = dgl.add_self_loop(pp_graph)  # 确保添加自环
            d2 = self.gcn (dd_graph, d1)
            p2 = self.gcn1 (pp_graph, p1)
            d = torch.stack([d1_sim, dfeature_sim, d2], dim=1)
            p = torch.stack([p1_sim, pfeature_sim, p2], dim=1)
            d = self.semantic (d)
            p = self.semantic1 (p)
            # 将张量转换为稀疏矩阵
            # d_sparse = sparse.csr_matrix(d.cpu().detach().numpy())
            # p_sparse = sparse.csr_matrix(p.cpu().detach().numpy())

        #创建topology和 余弦定义的sesmatic
        edge, as_edge,feature = constructure_graph(data, d,p )  # 输出图边特征 特征21518，456=228+228

        emb1 = self.CGCN(feature, edge)  # 特征21518，64 edge 21518,21518
        emb, att= self.attention (emb1) #21518,64  21518,3,1

        pred1 = self.MLP(emb[dateset_index]) # 17214,2

        if iftrain:
            return d,p,pred1
        return pred1




def init(i):
    if isinstance(i, nn.Linear):
        torch.nn.init.xavier_uniform_(i.weight)
