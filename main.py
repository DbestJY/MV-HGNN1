import dgl
import psutil

from utils import *
from model import *
from tqdm import tqdm
import numpy as np
import torch
import torch.nn.functional as F
import torch.nn as nn
import dgl.nn.pytorch as dglnn
from sklearn.metrics import roc_auc_score, f1_score
import warnings
import os
from sklearn.metrics.pairwise import cosine_similarity as cos

warnings.filterwarnings("ignore")
seed = 47
args = setup(default_configure,seed)
s = 47
in_size = 512
hidden_size = 256
out_size =512
dropout = 0.5
lr = 0.001     #0.005
weight_decay = 1e-10
epochs = 1000       #500
cl_loss_co = 1
reg_loss_co = 0.0001
fold = 0
dir = "../modelSave"

args['device'] = "cpu" if torch.cuda.is_available() else "cpu"

dtidata, graph, num, all_meta_paths, d1_sim, p1_sim, dfeature_sim, pfeature_sim = load_dataset("D:\新建文件夹\论文代码\生物\DMHGNN-main\DMHGNN-main\data/")
# dtidata是一个包含药物-蛋白质相互作用数据的NumPy数组或类似结构的数据集。
# 假设其每一行代表一个样本，列分别表示药物ID、蛋白质ID和它们之间的相互作用标签（例如0或1）。

dti_label = torch.tensor(dtidata[:, 2:3]).to(args['device']) # 从数据中提取DTI标签并转换为PyTorch张量格式
# dtidata[:, 2:3]：从dtidata中提取所有样本的第三列（索引从0开始），即药物-蛋白质相互作用的标签。使用切片[:, 2:3]而不是[:, 2]保持结果为二维数组，
data = dtidata
label = dti_label


def main(tr,te,seed):
        all_acc = []
        all_roc = []
        all_pr = []
        all_f1 = []
        for  i in range(len(tr)):
            f = open(f"{i}foldtrain.txt","w",encoding="utf-8") # 第i次交叉验证的训练集索引
            train_index = tr[i]
            for train_index_one in train_index:
                f.write(f"{train_index_one}\n")
            test_index = te[i]
            f = open(f"{i}foldtest.txt","w",encoding="utf-8")
            for test_index_one in test_index:
                f.write(f"{test_index_one}\n")
            model = DMNDTI(
                hidden_size1 = out_size,
                dropout=dropout,
            ).to(args['device'])
            # model.load_state_dict(torch.load(f"{dir}/net{i}.pth"))
            optim = torch.optim.Adam(lr=lr, weight_decay=weight_decay, params=model.parameters())
            best_acc = 0
            best_pr = 0
            best_roc = 0
            best_f1 = 0
            for epoch in tqdm(range(epochs)):
                t0 = time.time()
                loss, train_acc, task1_roc, task1_pr, test_acc, test_roc, test_pr, test_f1 = train(model,optim,
                                                                                              data,
                                                                                              train_index,
                                                                                              test_index,
                                                                                              epoch, i)

                print("train_time:",time.time() - t0)
                print(u'当前进程的内存使用:%.4f 6B' % (psutil.Process(os.getpid()).memory_info().rss / 1024 / 1024 / 1024))

                if test_acc > best_acc:
                   best_acc = test_acc
                if test_pr > best_pr:
                    best_pr = test_pr
                if test_roc > best_roc:
                    best_roc = test_roc
                if test_f1 > best_f1:
                    best_f1 = test_f1
                    # torch.save(obj=model.state_dict(), f=f"{dir}/net.pth")

            all_acc.append(best_acc)
            all_roc.append(best_roc)
            all_pr.append(best_pr)
            all_f1.append(best_f1)
            print ("评估时间")
            t1 = time.time()
            print (time.time() - t1)
            print(f"fold{i}  auroc is {best_roc:.4f} aupr is {best_pr:.4f}  f1 is {best_f1:.4f}")

        print(f"{sum(all_acc) / len(all_acc):.4f},  {sum(all_roc) / len(all_roc):.4f} ,{sum(all_pr) / len(all_pr):.4f} ,{sum(all_f1) / len(all_f1):.4f}")

# 在 train 函数中临时修改数据
def train(model, optim, data, train_index, test_index, epoch, fold):
        model.train()

    # 保存原始数据
        original_data = data.copy()

    # 临时将测试边的标签设为-1（或其他特殊值），让模型忽略它们
        masked_data = data.copy()
        masked_data[test_index, 2] = -1  # 标记测试边

        d, p, out = model(graph, train_index, masked_data, all_meta_paths, d1_sim, p1_sim, dfeature_sim, pfeature_sim)

    # 恢复数据
        data = original_data
        train_acc = (out.argmax(dim=1) == label[train_index].reshape(-1)).sum(dtype=float) / len(train_index)

        task1_roc = get_roc(out, label[train_index])
        task1_pr = get_pr(out, label[train_index])
        task1_f1= get_f1score(out, label[train_index])

        loss = F.nll_loss(out, label[train_index].reshape(-1).long())
        optim.zero_grad()
        loss.backward()
        optim.step()
        print(f" {epoch} epoch loss  {loss:.4f} train is acc  {train_acc:.4f}, train roc is {task1_roc:.4f},train pr is{task1_pr},train f1 is{task1_f1}")
        te_acc, te_task1_roc1, te_task1_pr, task1_f1 = main_test(model, d, p, test_index, epoch, fold)

        return loss.item(), train_acc, task1_roc, task1_pr, te_acc, te_task1_roc1, te_task1_pr, task1_f1



def main_test(model, d, p, test_index, epoch, fold):
    model.eval()
    # model(graph, node_feature, train_index, data)
    out = model(graph, test_index, data, all_meta_paths, d1_sim, p1_sim, dfeature_sim, pfeature_sim, iftrain=False, d=d, p=p) # test index 4303

    acc1 = (out.argmax(dim=1) == label[test_index].reshape(-1)).sum(dtype=float) / len(test_index)

    task_roc = get_roc(out, label[test_index])

    task_pr = get_pr(out, label[test_index])
    task1_f1 = get_f1score(out, label[test_index])

    return acc1, task_roc, task_pr, task1_f1


train_indeces, test_indeces = get_cross(dtidata) # 训练集测试集索引
main(train_indeces, test_indeces, seed)

