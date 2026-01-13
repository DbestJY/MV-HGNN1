import datetime
import dgl
import errno
import numpy as np
import os
import pickle
import random
import torch
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import roc_auc_score, f1_score,  precision_recall_curve
from sklearn.metrics import auc as auc3
from dgl.data.utils import download, get_download_dir, _get_dgl_url
from pprint import pprint
from scipy import sparse
from scipy import io as sio
from sklearn.metrics.pairwise import cosine_similarity as cos
import time
import scipy.spatial.distance as dist
from CLaugmentdti import *


def set_random_seed(seed=0):
    """Set random seed.
    Parameters
    ----------
    seed : int
        Random seed to use
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)


default_configure = {
    'batch_size': 20
}

heter_configure = {
    "lr": 0.0001,
    "dropout": 0,
    "cl_loss_co": 0.5,
    "reg_co": 0.0003,
    "in_size": 512,
    "hidden_size": 256,
    "out_size": 128,
    "weight_decay": 1e-10

}



def setup(args,seed):
    args.update(default_configure)
    set_random_seed(seed)
    return args


def load_dataset(network_path, neg_ratio=1, cold_start_ratio=0.0, seed=42):
    """
    加载数据集并创建冷启动场景

    Args:
        network_path: 数据路径
        neg_ratio: 负样本比例
        cold_start_ratio: 冷启动节点比例
        seed: 随机种子
    """
    # 设置随机种子
    np.random.seed(seed)
    random.seed(seed)

    # 加载相似性矩阵（保持不变）
    d1_sim = sp.load_npz("D:\新建文件夹\董俊月\工作\药物-分子/01 - 副本 - 副本/adj_topo_sim.npz")
    d1_sim = dgl.DGLGraph(d1_sim)
    d1_sim = dgl.add_self_loop(d1_sim)

    p1_sim = sp.load_npz("D:\新建文件夹\董俊月\工作\药物-分子/01 - 副本 - 副本/protein_topo_sim.npz")
    p1_sim = dgl.DGLGraph(p1_sim)
    p1_sim = dgl.add_self_loop(p1_sim)

    dfeature_sim = sp.load_npz("D:\新建文件夹\董俊月\工作\药物-分子/01 - 副本 - 副本/drug_feature_sim.npz")
    dfeature_sim = dgl.DGLGraph(dfeature_sim)
    dfeature_sim = dgl.add_self_loop(dfeature_sim)

    pfeature_sim = sp.load_npz("D:\新建文件夹\董俊月\工作\药物-分子/01 - 副本 - 副本/protein_feature_sim.npz")
    pfeature_sim = dgl.DGLGraph(pfeature_sim)
    pfeature_sim = dgl.add_self_loop(pfeature_sim)

    # 加载原始网络数据
    drug_drug = np.loadtxt(network_path + 'mat_drug_drug.txt')
    drug_disease = np.loadtxt(network_path + 'mat_drug_disease.txt')
    disease_drug = drug_disease.T
    drug_sideeffect = np.loadtxt(network_path + 'mat_drug_se.txt')
    sideeffect_drug = drug_sideeffect.T
    drug_drug_protein = np.loadtxt(network_path + 'mat_drug_protein_o.txt')

    protein_protein = np.loadtxt(network_path + 'mat_protein_protein.txt')
    protein_protein_drug = drug_drug_protein.T
    protein_disease = np.loadtxt(network_path + 'mat_protein_disease.txt')
    disease_protein = protein_disease.T

    # 获取节点数量
    num_drugs = drug_drug.shape[0]
    num_proteins = protein_protein.shape[0]
    num_diseases = drug_disease.shape[1]
    num_sideeffects = drug_sideeffect.shape[1]

    # 选择冷启动节点
    cold_start_drugs = np.random.choice(
        num_drugs,
        size=int(num_drugs * cold_start_ratio),
        replace=False
    )
    cold_start_proteins = np.random.choice(
        num_proteins,
        size=int(num_proteins * cold_start_ratio),
        replace=False
    )

    print(f"冷启动药物数量: {len(cold_start_drugs)}")
    print(f"冷启动蛋白质数量: {len(cold_start_proteins)}")

    # 创建冷启动掩码
    def create_cold_start_mask(matrix, cold_start_indices, axis=0):
        """
        创建冷启动掩码，移除冷启动节点的所有连接
        """
        mask = np.ones_like(matrix, dtype=bool)
        if axis == 0:  # 行方向（药物或蛋白质作为源节点）
            mask[cold_start_indices, :] = 0
        else:  # 列方向（药物或蛋白质作为目标节点）
            mask[:, cold_start_indices] = 0
        return mask

    # 应用冷启动掩码到所有相关矩阵
    # 药物相关矩阵
    drug_drug_mask = create_cold_start_mask(drug_drug, cold_start_drugs, axis=0)
    drug_drug_mask &= create_cold_start_mask(drug_drug, cold_start_drugs, axis=1)
    drug_drug_cold = drug_drug * drug_drug_mask

    drug_disease_mask = create_cold_start_mask(drug_disease, cold_start_drugs, axis=0)
    drug_disease_cold = drug_disease * drug_disease_mask

    drug_sideeffect_mask = create_cold_start_mask(drug_sideeffect, cold_start_drugs, axis=0)
    drug_sideeffect_cold = drug_sideeffect * drug_sideeffect_mask

    drug_drug_protein_mask = create_cold_start_mask(drug_drug_protein, cold_start_drugs, axis=0)
    drug_drug_protein_mask &= create_cold_start_mask(drug_drug_protein, cold_start_proteins, axis=1)
    drug_drug_protein_cold = drug_drug_protein * drug_drug_protein_mask

    # 蛋白质相关矩阵
    protein_protein_mask = create_cold_start_mask(protein_protein, cold_start_proteins, axis=0)
    protein_protein_mask &= create_cold_start_mask(protein_protein, cold_start_proteins, axis=1)
    protein_protein_cold = protein_protein * protein_protein_mask

    protein_disease_mask = create_cold_start_mask(protein_disease, cold_start_proteins, axis=0)
    protein_disease_cold = protein_disease * protein_disease_mask

    # 转置矩阵也需要处理
    disease_drug_cold = drug_disease_cold.T
    sideeffect_drug_cold = drug_sideeffect_cold.T
    disease_protein_cold = protein_disease_cold.T
    protein_protein_drug_cold = drug_drug_protein_cold.T

    # 创建异构图的数据字典（使用冷启动后的矩阵）
    data_dict_dd = {
        ('drug', 'dd', 'drug'): (sparse.csr_matrix(drug_drug_cold).nonzero())
    }
    data_dict_di = {
        ('drug', 'ddi', 'disease'): (sparse.csr_matrix(drug_disease_cold).nonzero()),
        ('disease', 'did', 'drug'): (sparse.csr_matrix(disease_drug_cold).nonzero())
    }
    data_dict_dse = {
        ('drug', 'dse', 'sideeffect'): (sparse.csr_matrix(drug_sideeffect_cold).nonzero()),
        ('sideeffect', 'sed', 'drug'): (sparse.csr_matrix(sideeffect_drug_cold).nonzero())
    }
    data_dict_dp = {
        ('drug', 'ddp', 'protein'): (sparse.csr_matrix(drug_drug_protein_cold).nonzero())
    }

    data_dict_pp = {
        ('protein', 'pp', 'protein'): (sparse.csr_matrix(protein_protein_cold).nonzero())
    }
    data_dict_pi = {
        ('protein', 'pdi', 'disease'): (sparse.csr_matrix(protein_disease_cold).nonzero()),
        ('disease', 'dip', 'protein'): (sparse.csr_matrix(disease_protein_cold).nonzero())
    }
    data_dict_pd = {
        ('protein', 'pdd', 'drug'): (sparse.csr_matrix(protein_protein_drug_cold).nonzero())
    }

    # 计算每种节点类型的数量
    num_nodes_dict = {
        'drug': num_drugs,
        'disease': num_diseases,
        'sideeffect': num_sideeffects,
        'protein': num_proteins
    }

    # 创建异构图
    dg = dgl.heterograph({**data_dict_dd, **data_dict_di, **data_dict_dse, **data_dict_pd, **data_dict_dp},
                         num_nodes_dict=num_nodes_dict)
    pg = dgl.heterograph({**data_dict_pp, **data_dict_pi, **data_dict_pd, **data_dict_dp},
                         num_nodes_dict=num_nodes_dict)

    # 添加自环到'drug', 'dd', 'drug' 和 'protein', 'pp', 'protein'
    etypes_to_add_self_loops = [('drug', 'dd', 'drug'), ('protein', 'pp', 'protein')]

    for etype in etypes_to_add_self_loops:
        if etype in dg.etypes:
            dg = dgl.add_self_loop(dg, etype=etype)
        if etype in pg.etypes:
            pg = dgl.add_self_loop(pg, etype=etype)

    # 更新graph列表
    graph = [dg, pg]

    # 加载DTI矩阵
    dti_o = np.loadtxt(network_path + 'mat_drug_protein.txt')

    # 获取正负样本索引
    positive_indices = np.argwhere(dti_o == 1)  # 正样本索引
    negative_indices = np.argwhere(dti_o == 0)  # 所有负样本索引

    # 按1:5比例采样负样本
    num_positives = len(positive_indices)
    num_negatives = num_positives * neg_ratio

    # 确保不超过可用负样本数量
    num_negatives = min(num_negatives, len(negative_indices))
    selected_neg_indices = np.random.choice(
        range(len(negative_indices)),
        size=num_negatives,
        replace=False
    )
    negative_samples = negative_indices[selected_neg_indices]

    # 构建数据集 (drug_idx, protein_idx, label)
    dataset = np.zeros((num_positives + num_negatives, 3), dtype=int)

    # 填充正样本
    dataset[:num_positives, :2] = positive_indices
    dataset[:num_positives, 2] = 1

    # 填充负样本
    dataset[num_positives:, :2] = negative_samples
    dataset[num_positives:, 2] = 0

    # 保存数据集文件
    np.savetxt(network_path + "dti_index.txt", dataset, fmt="%d", delimiter="\t")

    node_num = [num_nodes_dict['drug'], num_nodes_dict['protein']]
    all_meta_paths = [[['dd'], ['dse', 'sed'], ['ddi', 'did'], ['ddp', 'pdd']],
                      [['pp'], ['pdi', 'dip'], ['ddp', 'pdd']]]

    # 不返回cold_start_info
    return dataset, graph, node_num, all_meta_paths, d1_sim, p1_sim, dfeature_sim, pfeature_sim


def load_graph(feature_edges, n):
    fedges = np.array(list(feature_edges), dtype=np.int32).reshape(feature_edges.shape)
    fadj = sparse.coo_matrix((np.ones(fedges.shape[0]), (fedges[:, 0], fedges[:, 1])), shape=(n, n),
                             dtype=np.float32)
    fadj = fadj + fadj.T.multiply(fadj.T > fadj) - fadj.multiply(fadj.T > fadj)
    nfadj = normalize(fadj + sparse.eye(fadj.shape[0]))
    nfadj = sparse_mx_to_torch_sparse_tensor(nfadj)

    return nfadj



def normalize(mx):
    """Row-normalize sparse matrix"""
    rowsum = np.array(mx.sum(1))
    r_inv = np.power(rowsum, -1).flatten()
    r_inv[np.isinf(r_inv)] = 0.
    r_mat_inv = sparse.diags(r_inv)
    mx = r_mat_inv.dot(mx)
    return mx


def sparse_mx_to_torch_sparse_tensor(sparse_mx):
    """Convert a scipy sparse matrix to a torch sparse tensor."""
    sparse_mx = sparse_mx.tocoo().astype(np.float32)
    indices = torch.from_numpy(np.vstack((sparse_mx.row, sparse_mx.col)).astype(np.int64))
    values = torch.from_numpy(sparse_mx.data)
    shape = torch.Size(sparse_mx.shape)
    return torch.sparse.FloatTensor(indices, values, shape)


def construct_fgraph(features, topk):

    #### Cosine
    dist = cos(features) # 计算余弦相似度矩阵 N*N21518，21518
    inds = [] #21518列表 每个里面k+1个点
    for i in range(dist.shape[0]):
        ind = np.argpartition(dist[i, :], -(topk + 1))[-(topk + 1):] # 获取每个节点topk+1个最近邻的索引
        inds.append(ind)
    edge = []
    for i, v in enumerate(inds):
        for vv in v:
            if vv == i: # 跳过自连接边
                pass
            else:
                edge.append([i, vv])
    return edge #返回边列表


def generate_knn(data):
    """ top-k number"""
    topk = 3

    edge = construct_fgraph(data, topk)
    res = []

    for line in edge:
        start, end = line[0], line[1]
        if int(start) < int(end):
            res.append([start, end]) # 避免双向边重复储存
    return res


def constructure_graph(dateset, h1, h2, task="dti", aug=False):
    feature = torch.cat((h1[dateset[:, :1]], h2[dateset[:, 1:2]]), dim=2) # 21518，1，456=228+228

    feature = feature.squeeze(1)

    edge = np.loadtxt(f"{task}edge.txt", dtype=int)

    if aug:
        edge_aug = aug_random_edge(np.array(edge)) #增强边信息
        edge_aug = load_graph(np.array(edge_aug), dateset.shape[0])
        edge = load_graph(np.array(edge), dateset.shape[0])

        feature_aug = aug_random_mask(feature) # 增强特征
        return edge, feature, edge_aug, feature_aug
    edge = torch.from_numpy(edge.T)
    edge1 = load_graph(np.array(edge), dateset.shape[0]) # 21518，21518

    return edge1,edge, feature


def constructure_knngraph(dateset, h1, h2, aug=False):
    feature = torch.cat((h1[dateset[:, :1]], h2[dateset[:, 1:2]]), dim=2)

    feature = feature.squeeze(1)

    fedge = np.array(generate_knn(feature.cpu().detach().numpy())) #根据余弦相似度保留topk边列表

    if aug:
        fedge_aug = aug_random_edge(np.array(fedge))
        feature_aug = aug_random_mask(feature)
        fedge_aug = load_graph(np.array(fedge_aug), dateset.shape[0])
        fedge = load_graph(np.array(fedge), dateset.shape[0])

        return fedge, feature, fedge_aug, feature_aug
    else:
        fedge = torch.from_numpy(fedge.T)
        fedge1 = load_graph(np.array(fedge), dateset.shape[0])

        return fedge1,fedge, feature


def get_clGraph(data, task):
    cledg = np.loadtxt(f"{task}_cledge.txt", dtype=int)

    cl = torch.eye(len(data))
    for i in cledg:
        cl[i[0]][i[1]] = 1
    return cl

def get_cross(data, split=5):
    """
    :param data: dataset and label
    :return:
    testset index and trainset index
    """
    set1 = []
    set2 = []
    skf = StratifiedKFold(n_splits=split, shuffle=True)
    for train_index, test_index in skf.split(data[:, :2], data[:, 2:3]):
        set1.append(train_index)
        set2.append(test_index)
    return set1, set2


def get_roc(out, label):
    return roc_auc_score(label.cpu(), out[:, 1:].cpu().detach().numpy())

def get_pr(out, label):
    precision, recall, thresholds = precision_recall_curve(label.cpu(), out[:, 1:].cpu().detach().numpy())
    return auc3(recall, precision)


def get_f1score(out, label):
    return f1_score(label.cpu(), out.argmax(dim=1).cpu().detach().numpy())


def get_L2reg(parameters):
    reg = 0
    for param in parameters:
        reg += 0.5 * (param ** 2).sum()
    return reg


