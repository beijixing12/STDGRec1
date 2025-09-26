import sys
import copy
import logging
from utils.EarlyStop import EarlyStoppingCriterion
import torch
import numpy as np
import random
from tqdm import tqdm
import dgl
from models.models import DGRec, LightGCN, NGCF, BaseGraphModel, LightGCN, LRGCCF ,woLA , DGRecO, SASRec
import os
from multiprocessing import Process, Queue
from collections import defaultdict


def load_mf_model(args, dataloader):
    model = np.MF(args, dataloader)
    path = './datasets/' + args.dataset + '/mf.pt'
    model.load_state_dict(torch.load(path))
    return model


def choose_model(args, dataloader, data_config):
    if args.model == 'DGRec':
        return DGRec(args, dataloader, data_config)
    if args.model == 'LightGCN':
        return LightGCN(args, dataloader, data_config)
    if args.model == 'NGCF':
        return NGCF(args, dataloader, data_config)
    if args.model == 'LRGCCF':
        return LRGCCF(args, dataloader, data_config)
    if args.model == 'woLA':
        return woLA(args, dataloader, data_config)
    if args.model == 'LRGCCF':
        return LRGCCF(args, dataloader, data_config)
    if args.model == 'DGRecO':
        return DGRecO(args, dataloader, data_config)
    if args.model == 'SASRec':
        return SASRec(args, dataloader, data_config)




class NegativeGraph(object):
    def __init__(self, dic):
        self.historical_dic = dic

    def __call__(self, graph, etype):
        utype, _, vtype = etype
        src, _ = graph.edges(etype=etype)

        dst = []
        for i in tqdm(range(src.shape[0])):
            s = int(src[i])
            while True:
                negitem = np.random.randint(0, graph.num_nodes(vtype))
                if negitem in self.historical_dic[s]:
                    continue
                else:
                    break
            dst.append(negitem)
        dst = torch.tensor(dst, device=src.device)
        return dgl.heterograph({etype: (src, dst)},
                               num_nodes_dict={ntype: graph.number_of_nodes(ntype) for ntype in graph.ntypes}).to(
            graph.device)


def construct_negative_graph(graph, etype):
    utype, _, vtype = etype
    src, _ = graph.edges(etype=etype)
    dst = torch.randint(graph.num_nodes(vtype), size=src.shape, device=src.device)
    return dgl.heterograph({etype: (src, dst)},
                           num_nodes_dict={ntype: graph.number_of_nodes(ntype) for ntype in graph.ntypes}).to(
        graph.device)


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def config(args):
    setup_seed(args.seed)

    path = f"{args.dataset}model{args.model}lr{args.lr}embed_size{args.embed_size}batch_size{args.batch_size}weight_decay{args.weight_decay}layers{args.layers}neg_number{args.neg_number}k{args.k}epoch{args.epoch}sigma{args.sigma}gamma{args.gamma}beta_class{args.beta_class}n_heads{args.n_heads}input_dim{args.input_dim}pat{args.patience}hidden_dim{args.hidden_dim}dim{args.dim}maxlen{args.maxlen}attn_drop{args.attn_drop}num_layers{args.num_layers}"
    # _n_heads_{args.n_heads}_input_dim_{args.input_dim}_maxlen_{args.maxlen}_hidden_dim_{args.hidden_dim}_dim_{args.dim}_attn_drop_{args.attn_drop}_num_layers_ {args.num_layers}
    if os.path.exists('./logs/' + path + '.log'):
        os.remove('./logs/' + path + '.log')

    logging.basicConfig(level=logging.DEBUG,
                        format='%(asctime)s  %(levelname)s %(message)s',
                        datefmt='%a, %d %b %Y %H:%M:%S',
                        filename='./logs/' + path + '.log')
    logger = logging.getLogger()
    stream_handler = logging.StreamHandler()
    logger.addHandler(stream_handler)
    early_stop = EarlyStoppingCriterion(patience=args.patience, save_path='./best_models/' + path + '.pt')
    return early_stop

