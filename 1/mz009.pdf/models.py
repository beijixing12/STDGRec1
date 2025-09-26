import torch.nn as nn
import torch.nn.functional as F
import torch
import dgl
import dgl.function as fn
import numpy as np
import torch.sparse
from models.layers import DGRecLayer
from models.layers import STAMLayer, TorchGraphInterface, LightGCNlayer, NGCFLayer

class TorchGraphInterface(object):
    def __init__(self):
        pass

    @staticmethod
    def convert_sparse_mat_to_tensor(X):
        coo = X.tocoo()
        i = torch.LongTensor([coo.row, coo.col])
        v = torch.from_numpy(coo.data).float()
        return torch.sparse.FloatTensor(i, v, coo.shape)

class HeteroDotProductPredictor(nn.Module):
    def forward(self, graph, h, etype):
        with graph.local_scope():
            graph.ndata['h'] = h
            # 这行代码将输入的节点特征（node feature）存储在图的节点数据（node data）中，键为'h'
            graph.apply_edges(fn.u_dot_v('h', 'h', 'score'), etype=etype)
            # 这行代码对图的边（edges）应用一个函数fn.u_dot_v，该函数计算两个节点的特征
            # （在这种情况下，是键为'h'的特征）之间的点积，并将结果存储在边的数据（edgedata）中，
            # 键为'score'  函数的应用是根据边的类型（由etype指定）来选择的
            return graph.edges[etype].data['score']


class BaseGraphModel(nn.Module):
    def __init__(self, args, dataloader, data_config):  
        super().__init__()
        self.args = args
        self.input_dim = args.embed_size  # input_dim
        self.input_length = args.maxlen
        self.layer_num = args.layers
        self.n_heads = args.n_heads
        self.hidden_dim = args.hidden_dim
        self.dim = args.dim  # FNN_dim
        self.n_fold = 10
        self.batch_size = args.batch_size
        self.graph = dataloader.train_graph
        self.user_number = dataloader.user_number
        self.item_number = dataloader.item_number
        self.num_layers = args.num_layers

        self.n_users = data_config['n_users']
        self.n_items = data_config['n_items']
        self.norm_adj = data_config['norm_adj']
        self.mask = data_config['temporal_index']

        self.temporal_table = torch.nn.Parameter(torch.tensor(data_config['temporal_table']), requires_grad=False)
        self.indices = np.squeeze(np.stack((np.repeat(np.arange(0, self.n_users + self.n_items),
                                                      self.input_length).reshape(-1, 1),
                                            data_config['temporal_table'].reshape(-1, 1)), 1))
        self.user_embedding = torch.nn.Parameter(torch.randn(self.graph.nodes('user').shape[0], self.input_dim))
        # 为用户节点生成一个随机嵌入矩阵，并将其存储在实例变量self.user_embedding中。这个嵌入矩阵的形状是（用户节点的数量，嵌入维度）
        # shape[0]获取这个元组或列表的长度，也就是用户节点的数量
        self.item_embedding = torch.nn.Parameter(torch.randn(self.graph.nodes('item').shape[0], self.input_dim))

        self.init_embeddings = torch.cat((self.user_embedding, self.item_embedding), dim=0)

        self.predictor = HeteroDotProductPredictor()

        self.build_model()

        self.node_features = {'user': self.user_embedding, 'item': self.item_embedding}

    def build_layer(self, idx):
        pass

    def build_model(self):
        self.layers = nn.ModuleList()
        for idx in range(self.layer_num):
            h2h = self.build_layer(idx)
            self.layers.append(h2h)

    def get_embedding(self):
        h = self.node_features
        # 字典h，在上方的BASEGRAPH中存在

        graph_user2item = dgl.edge_type_subgraph(self.graph, ['rate'])
        # 从原始图中提取出所有'rate'类型的边，得到一个子图graph_user2item。这个子图表示用户对物品的评分关系
        graph_item2user = dgl.edge_type_subgraph(self.graph, ['rated by'])
        # 从原始图中提取出所有'rated by'类型的边，得到一个子图graph_item2user。这个子图表示物品被哪些用户所评价

        for layer in self.layers:
            user_feat = h['user']
            item_feat = h['item']
            #############

            h_item = layer(graph_user2item, (user_feat, item_feat))
            h_user = layer(graph_item2user, (item_feat, user_feat))
            ######拼起来得到stam_weight,最后再分开
            h = {'user': h_user, 'item': h_item}
            
            # 更新操作
        return h
    

    def forward(self, graph_pos, graph_neg):
        h = self.get_embedding()
        score_pos = self.predictor(graph_pos, h, 'rate')
        score_neg = self.predictor(graph_neg, h, 'rate')
        return score_pos, score_neg
        # 这是一个定义在某个类中的前向传播函数。这个函数接收两个图（graph_pos和graph_neg）作为输入，
        # 然后使用图的位置信息和一些其他参数来预测或计算出对应的分数（score_pos和score_neg）。
        # 这个函数主要在做图的相似度或者距离计算

    def get_score(self, h, users):
        user_embed = h['user'][users]
        item_embed = h['item']
        scores = torch.mm(user_embed, item_embed.t())
        return scores


class LightGCN(BaseGraphModel):
    def __init__(self, args, dataloader, data_config):
        super(LightGCN, self).__init__(args, dataloader, data_config)
        # self.W = torch.nn.Parameter(torch.randn(self.args.embed_size, self.args.embed_size))
        # self.a = torch.nn.Parameter(torch.randn(self.args.embed_size))

    def build_layer(self, idx):
        return LightGCNlayer(self.args)

    # def layer_attention(self, ls, W, a):
    #     tensor_layers = torch.stack(ls, dim = 0)
    #     weight = torch.matmul(tensor_layers, W)
    #     weight = F.softmax(torch.matmul(weight, a), dim = 0).unsqueeze(-1)
    #     tensor_layers = torch.sum(tensor_layers * weight, dim = 0)
    #     return tensor_layers

    def layer_attention(self, ls):
        tensor_layers = torch.stack(ls, dim = 0)
    
        tensor_layers = torch.sum(tensor_layers, dim = 0)
        return tensor_layers

    def get_embedding(self):
        user_embed = [self.user_embedding]
        item_embed = [self.item_embedding]
        h = self.node_features

        for layer in self.layers:

            h_item = layer(self.graph, h, ('user', 'rate', 'item'))
            h_user = layer(self.graph, h, ('item', 'rated by', 'user'))
            h = {'user': h_user, 'item': h_item}
            user_embed.append(h_user)
            item_embed.append(h_item)
        # user_embed = self.layer_attention(user_embed, self.W, self.a)
        # item_embed = self.layer_attention(item_embed, self.W, self.a)
        user_embed = self.layer_attention(user_embed)
        item_embed = self.layer_attention(item_embed)
        h = {'user': user_embed, 'item': item_embed}
        return h
    


class LRGCCF(BaseGraphModel):
    def __init__(self, args, dataloader, data_config):
        super(LRGCCF, self).__init__(args, dataloader, data_config)
        # self.W = torch.nn.Parameter(torch.randn(self.args.embed_size, self.args.embed_size))
        # self.a = torch.nn.Parameter(torch.randn(self.args.embed_size))

    def build_layer(self, idx):
        return LightGCNlayer(self.args)

    # def layer_attention(self, ls, W, a):
    #     tensor_layers = torch.stack(ls, dim = 0)
    #     weight = torch.matmul(tensor_layers, W)
    #     weight = F.softmax(torch.matmul(weight, a), dim = 0).unsqueeze(-1)
    #     tensor_layers = torch.sum(tensor_layers * weight, dim = 0)
    #     return tensor_layers

    def layer_attention(self, ls):
        tensor_layers = torch.stack(ls, dim = 0)
    
        tensor_layers = torch.sum(tensor_layers, dim = 0)
        return tensor_layers

    def get_embedding(self):
        user_embed = [self.user_embedding]
        item_embed = [self.item_embedding]
        h = self.node_features

        # h_item = layer(self.graph, h, ('user', 'rate', 'item'))
        # h_user = layer(self.graph, h, ('item', 'rated by', 'user'))

        # i0 = h_item
        # u0 = h_user
        # h = {'user': h_user, 'item': h_item}
        # user_embed.append(h_user)
        # item_embed.append(h_item)

        for i, layer in enumerate(self.layers):
            h_item = layer(self.graph, h, ('user', 'rate', 'item'))
            h_user = layer(self.graph, h, ('item', 'rated by', 'user'))
            h = {'user': h_user, 'item': h_item}
            
            # user_embed.append(h_user)
            # item_embed.append(h_item)
            
            if i == 0:
                u0 = h_user.clone().detach()
                i0 = h_item.clone().detach()
                user_embed.append(h_user)
                item_embed.append(h_item)
            else: 
                h_item = h_item + 0.5 * i0
                h_user = h_user + 0.5 * u0
                user_embed.append(h_user)
                item_embed.append(h_item)
        # for layer in self.layers:

        #     h_item = layer(self.graph, h, ('user', 'rate', 'item')) 
        #     h_user = layer(self.graph, h, ('item', 'rated by', 'user'))
        #     h = {'user': h_user, 'item': h_item}
        #     user_embed.append(h_user)
        #     item_embed.append(h_item)
        # user_embed = self.layer_attention(user_embed, self.W, self.a)
        # item_embed = self.layer_attention(item_embed, self.W, self.a)
        user_embed = self.layer_attention(user_embed)
        item_embed = self.layer_attention(item_embed)
        h = {'user': user_embed, 'item': item_embed}
        return h

class NGCF(BaseGraphModel):
    def __init__(self, args, dataloader, data_config):
        super(NGCF, self).__init__(args, dataloader, data_config)
        # self.W = torch.nn.Parameter(torch.randn(self.args.embed_size, self.args.embed_size))
        # self.a = torch.nn.Parameter(torch.randn(self.args.embed_size))

    def build_layer(self, idx):
        return NGCFLayer(self.args)

    # def layer_attention(self, ls, W, a):
    #     tensor_layers = torch.stack(ls, dim = 0)
    #     weight = torch.matmul(tensor_layers, W)
    #     weight = F.softmax(torch.matmul(weight, a), dim = 0).unsqueeze(-1)
    #     tensor_layers = torch.sum(tensor_layers * weight, dim = 0)
    #     return tensor_layers

    def layer_attention(self, ls):
        tensor_layers = torch.stack(ls, dim = 0)
    
        tensor_layers = torch.sum(tensor_layers, dim = 0)
        return tensor_layers

    def get_embedding(self):
        user_embed = [self.user_embedding]
        item_embed = [self.item_embedding]
        h = self.node_features

        for layer in self.layers:

            h_item = layer(self.graph, h, ('user', 'rate', 'item'))
            h_user = layer(self.graph, h, ('item', 'rated by', 'user'))
            h = {'user': h_user, 'item': h_item}
            user_embed.append(h_user)
            item_embed.append(h_item)
        # user_embed = self.layer_attention(user_embed, self.W, self.a)
        # item_embed = self.layer_attention(item_embed, self.W, self.a)
        user_embed = self.layer_attention(user_embed)
        item_embed = self.layer_attention(item_embed)
        h = {'user': user_embed, 'item': item_embed}
        return h


class DGRec(BaseGraphModel):
    def __init__(self, args, dataloader, data_config):
        super(DGRec, self).__init__(args, dataloader, data_config)
        self.W = torch.nn.Parameter(torch.randn(self.args.embed_size, self.args.embed_size))
        self.a = torch.nn.Parameter(torch.randn(self.args.embed_size))

        self.stam_layer = STAMLayer(input_dim=self.input_dim, n_heads=self.n_heads,
                                    input_length=self.input_length, hidden_dim=self.hidden_dim)

        self.A_new = self.get_stam_weights()
        self.All_final_embedding = self.get_stam_weight()


    def layer_attention(self, ls, W, a):
        tensor_layers = torch.stack(ls, dim=0)
        weight = torch.matmul(tensor_layers, W)
        weight = F.softmax(torch.matmul(weight, a), dim=0).unsqueeze(-1)
        tensor_layers = torch.sum(tensor_layers * weight, dim=0)
        return tensor_layers 
      
    def build_layer(self, idx):
        return DGRecLayer(self.args)
    
    def get_embedding(self):
        # 假设self.init_embeddings是一个张量
        # 首先，我们需要知道每个张量的长度
        user_embedding_length = len(self.user_embedding)
        item_embedding_length = len(self.item_embedding)
        # print(self.A_new.shape)
        # self.A_new = torch.nn.Parameter(self.A_new)
        # 然后，我们可以使用torch.split将init_embeddings拆分为user_embeddings和item_embeddings
        user_embeddings, item_embeddings = torch.split(self.All_final_embedding, [user_embedding_length,
                                                                                  item_embedding_length],
                                                       dim=0)
        user_embeddings = user_embeddings.to('cuda:1')
        item_embeddings = item_embeddings.to('cuda:1')
        self.user_embedding = torch.nn.Parameter(user_embeddings)
        self.item_embedding = torch.nn.Parameter(item_embeddings)
        # print(self.user_embedding.device)
        # print(self.user_embedding)
        # self.user_embedding = torch.nn.functional.embedding(self.user_embedding, self.All_final_embedding)
        # self.item_embedding = torch.nn.functional.embedding(self.item_embedding, self.All_final_embedding)
        user_embed = [self.user_embedding]
        item_embed = [self.item_embedding]
        h = self.node_features

        for layer in self.layers:
            h_item = layer(self.graph, h, ('user', 'rate', 'item'))
            # 每一层都可以调用这个STAM，得到对应的STAM_weight值
            h_user = layer(self.graph, h, ('item', 'rated by', 'user'))
            h = {'user': h_user, 'item': h_item}

            user_embed.append(h_user)
            item_embed.append(h_item)

        user_embed = self.layer_attention(user_embed,self.W,self.a)
        item_embed = self.layer_attention(item_embed,self.W,self.a)
        h = {'user': user_embed, 'item': item_embed}

        return h

    def get_temporal_neighbors(self, input_idx):
        neigh_idx = F.embedding(input_idx, self.temporal_table)
        # [len(input_idx), S]
        stam_inputs = F.embedding(neigh_idx, self.init_embeddings)
        # [len(input_idx), S, d]
        return stam_inputs

    def get_stam_weights(self):
        # obtain spatiotemporal attention weights [M+N, M+N]
        length = self.n_users + self.n_items

        stam_batch_size = self.batch_size // 8
        # 整除（也称为地板除）操作符
        batch_num = int(length // stam_batch_size)
        
        # print(batch_num)  # 109
        for i in range(batch_num):
            start = i * stam_batch_size
            end = (i + 1) * stam_batch_size
            input_idx_batch = torch.arange(start, end)
            stam_inputs = self.get_temporal_neighbors(input_idx_batch)
            stam_outs_batch = self.stam_layer(stam_inputs)  # spatiotemporal neighbor embeddings [batch_size, S, d]
            # print(stam_outs_batch.shape)
            W_1 = torch.nn.functional.embedding(input_idx_batch, self.init_embeddings).unsqueeze(
                1)  # [batch_size, 1, d]
            stam_weights_batch = F.softmax(torch.squeeze(torch.matmul(stam_outs_batch, W_1.transpose(1, 2))),
                                           dim=1)  # [batch_size, S]
            if i == 0:
                stam_weights = stam_weights_batch
            else:
                stam_weights = torch.cat((stam_weights, stam_weights_batch), dim=0)
            # print(stam_weights.shape)
        input_idx_last = torch.arange(batch_num * stam_batch_size, self.n_users + self.n_items)
        stam_inputs = self.get_temporal_neighbors(input_idx_last)  # [batch_size, S, d]
        stam_outs_batch = self.stam_layer(stam_inputs)
        W_1 = torch.nn.functional.embedding(input_idx_last, self.init_embeddings).unsqueeze(1)  # [batch_size, 1, d]
        stam_weights_batch = F.softmax(torch.squeeze(torch.matmul(stam_outs_batch, torch.transpose(W_1, 1, 2))),
                                       dim=1)  # [batch_size, S]
        stam_weights = torch.cat((stam_weights, stam_weights_batch), dim=0)

        adj_mask = torch.multiply(stam_weights, torch.Tensor(self.mask))
        # print(adj_mask)
        adj_sum = torch.where(torch.sum(adj_mask, dim=1, keepdim=True).isnan(), torch.zeros_like(adj_mask),
                              adj_mask / torch.sum(adj_mask, dim=1, keepdim=True))
        bool_mask = self.mask > 0
        bool_mask = torch.from_numpy(bool_mask)
        adj = torch.masked_select(adj_sum, bool_mask)
        # print(bool_mask.reshape(1, -1)[0].view(-1, 1).repeat(1,2).shape)

        adj_indices = torch.masked_select(torch.from_numpy(self.indices),
                                          bool_mask.reshape(1, -1)[0].view(-1, 1).repeat(1, 2))
        adj_indices = adj_indices.tolist()
        adj_indices = [adj_indices[i:i + 2] for i in range(0, len(adj_indices), 2)]
        adj_indices = torch.tensor(adj_indices)
        # print(adj_indices)
        # print(adj.shape)
        self.stam_weights = torch.sparse.FloatTensor(adj_indices.t(), adj, torch.Size(
            [self.n_users + self.n_items, self.n_users + self.n_items]))
        # print(self.init_embeddings.shape)
        # print(self.stam_weights.shape)
        return self.stam_weights

    def get_stam_weight(self):
        # stacking L layers
        ego_embeddings = self.init_embeddings
        all_embeddings = [ego_embeddings]
        for k in range(self.num_layers):
            side_embeddings = torch.sparse.mm(self.A_new, ego_embeddings)
            ego_embeddings = side_embeddings
            all_embeddings += [ego_embeddings]
        all_embeddings = torch.stack(all_embeddings, dim=1)
        all_embeddings = torch.mean(all_embeddings, dim=1, keepdim=False)
        return all_embeddings




class woLA(BaseGraphModel):
    def __init__(self, args, dataloader, data_config):
        super(woLA, self).__init__(args, dataloader, data_config)
        # self.W = torch.nn.Parameter(torch.randn(self.args.embed_size, self.args.embed_size))
        # self.a = torch.nn.Parameter(torch.randn(self.args.embed_size))

        self.stam_layer = STAMLayer(input_dim=self.input_dim, n_heads=self.n_heads,
                                    input_length=self.input_length, hidden_dim=self.hidden_dim)

        self.A_new = self.get_stam_weights()
        self.All_final_embedding = self.get_stam_weight()


    def layer_attention(self, ls):
        tensor_layers = torch.stack(ls)
        tensor_layers = torch.sum(tensor_layers, dim=0)
        return tensor_layers 
      
    def build_layer(self, idx):
        return DGRecLayer(self.args)
    
    def get_embedding(self):
        # 假设self.init_embeddings是一个张量
        # 首先，我们需要知道每个张量的长度
        user_embedding_length = len(self.user_embedding)
        item_embedding_length = len(self.item_embedding)
        # print(self.A_new.shape)
        # self.A_new = torch.nn.Parameter(self.A_new)
        # 然后，我们可以使用torch.split将init_embeddings拆分为user_embeddings和item_embeddings
        user_embeddings, item_embeddings = torch.split(self.All_final_embedding, [user_embedding_length,
                                                                                  item_embedding_length],
                                                       dim=0)
        user_embeddings = user_embeddings.to('cuda:1')
        item_embeddings = item_embeddings.to('cuda:1')
        self.user_embedding = torch.nn.Parameter(user_embeddings)
        self.item_embedding = torch.nn.Parameter(item_embeddings)
        # print(self.user_embedding.device)
        # print(self.user_embedding)
        # self.user_embedding = torch.nn.functional.embedding(self.user_embedding, self.All_final_embedding)
        # self.item_embedding = torch.nn.functional.embedding(self.item_embedding, self.All_final_embedding)
        user_embed = [self.user_embedding]
        item_embed = [self.item_embedding]
        h = self.node_features

        for layer in self.layers:
            h_item = layer(self.graph, h, ('user', 'rate', 'item'))
            # 每一层都可以调用这个STAM，得到对应的STAM_weight值
            h_user = layer(self.graph, h, ('item', 'rated by', 'user'))
            h = {'user': h_user, 'item': h_item}

            user_embed.append(h_user)
            item_embed.append(h_item)

        user_embed = self.layer_attention(user_embed)
        item_embed = self.layer_attention(item_embed)
        h = {'user': user_embed, 'item': item_embed}

        return h

    def get_temporal_neighbors(self, input_idx):
        neigh_idx = F.embedding(input_idx, self.temporal_table)
        # [len(input_idx), S]
        stam_inputs = F.embedding(neigh_idx, self.init_embeddings)
        # [len(input_idx), S, d]
        return stam_inputs

    def get_stam_weights(self):
        # obtain spatiotemporal attention weights [M+N, M+N]
        length = self.n_users + self.n_items

        stam_batch_size = self.batch_size // 8
        # 整除（也称为地板除）操作符
        batch_num = int(length // stam_batch_size)
        
        # print(batch_num)  # 109
        for i in range(batch_num):
            start = i * stam_batch_size
            end = (i + 1) * stam_batch_size
            input_idx_batch = torch.arange(start, end)
            stam_inputs = self.get_temporal_neighbors(input_idx_batch)
            stam_outs_batch = self.stam_layer(stam_inputs)  # spatiotemporal neighbor embeddings [batch_size, S, d]
            # print(stam_outs_batch.shape)
            W_1 = torch.nn.functional.embedding(input_idx_batch, self.init_embeddings).unsqueeze(
                1)  # [batch_size, 1, d]
            stam_weights_batch = F.softmax(torch.squeeze(torch.matmul(stam_outs_batch, W_1.transpose(1, 2))),
                                           dim=1)  # [batch_size, S]
            if i == 0:
                stam_weights = stam_weights_batch
            else:
                stam_weights = torch.cat((stam_weights, stam_weights_batch), dim=0)
            # print(stam_weights.shape)
        input_idx_last = torch.arange(batch_num * stam_batch_size, self.n_users + self.n_items)
        stam_inputs = self.get_temporal_neighbors(input_idx_last)  # [batch_size, S, d]
        stam_outs_batch = self.stam_layer(stam_inputs)
        W_1 = torch.nn.functional.embedding(input_idx_last, self.init_embeddings).unsqueeze(1)  # [batch_size, 1, d]
        stam_weights_batch = F.softmax(torch.squeeze(torch.matmul(stam_outs_batch, torch.transpose(W_1, 1, 2))),
                                       dim=1)  # [batch_size, S]
        stam_weights = torch.cat((stam_weights, stam_weights_batch), dim=0)

        adj_mask = torch.multiply(stam_weights, torch.Tensor(self.mask))
        # print(adj_mask)
        adj_sum = torch.where(torch.sum(adj_mask, dim=1, keepdim=True).isnan(), torch.zeros_like(adj_mask),
                              adj_mask / torch.sum(adj_mask, dim=1, keepdim=True))
        bool_mask = self.mask > 0
        bool_mask = torch.from_numpy(bool_mask)
        adj = torch.masked_select(adj_sum, bool_mask)
        # print(bool_mask.reshape(1, -1)[0].view(-1, 1).repeat(1,2).shape)

        adj_indices = torch.masked_select(torch.from_numpy(self.indices),
                                          bool_mask.reshape(1, -1)[0].view(-1, 1).repeat(1, 2))
        adj_indices = adj_indices.tolist()
        adj_indices = [adj_indices[i:i + 2] for i in range(0, len(adj_indices), 2)]
        adj_indices = torch.tensor(adj_indices)
        # print(adj_indices)
        # print(adj.shape)
        self.stam_weights = torch.sparse.FloatTensor(adj_indices.t(), adj, torch.Size(
            [self.n_users + self.n_items, self.n_users + self.n_items]))
        # print(self.init_embeddings.shape)
        # print(self.stam_weights.shape)
        return self.stam_weights
    def get_stam_weight(self):
        # stacking L layers
        ego_embeddings = self.init_embeddings
        all_embeddings = [ego_embeddings]
        for k in range(self.num_layers):
            side_embeddings = torch.sparse.mm(self.A_new, ego_embeddings)
            ego_embeddings = side_embeddings
            all_embeddings += [ego_embeddings]
        all_embeddings = torch.stack(all_embeddings, dim=1)
        all_embeddings = torch.mean(all_embeddings, dim=1, keepdim=False)
        return all_embeddings


class woLR(BaseGraphModel):
    def __init__(self, args, dataloader, data_config):
        super(woLR, self).__init__(args, dataloader, data_config)
        # self.W = torch.nn.Parameter(torch.randn(self.args.embed_size, self.args.embed_size))
        # self.a = torch.nn.Parameter(torch.randn(self.args.embed_size))

        self.stam_layer = STAMLayer(input_dim=self.input_dim, n_heads=self.n_heads,
                                    input_length=self.input_length, hidden_dim=self.hidden_dim)

        self.A_new = self.get_stam_weights()
        self.All_final_embedding = self.get_stam_weight()


    def layer_attention(self, ls, W, a):
        tensor_layers = torch.stack(ls, dim=0)
        weight = torch.matmul(tensor_layers, W)
        weight = F.softmax(torch.matmul(weight, a), dim=0).unsqueeze(-1)
        tensor_layers = torch.sum(tensor_layers * weight, dim=0)
        return tensor_layers 
      
    def build_layer(self, idx):
        return DGRecLayer(self.args)
    
    def get_embedding(self):
        # 假设self.init_embeddings是一个张量
        # 首先，我们需要知道每个张量的长度
        user_embedding_length = len(self.user_embedding)
        item_embedding_length = len(self.item_embedding)
        # print(self.A_new.shape)
        # self.A_new = torch.nn.Parameter(self.A_new)
        # 然后，我们可以使用torch.split将init_embeddings拆分为user_embeddings和item_embeddings
        user_embeddings, item_embeddings = torch.split(self.All_final_embedding, [user_embedding_length,
                                                                                  item_embedding_length],
                                                       dim=0)
        user_embeddings = user_embeddings.to('cuda:1')
        item_embeddings = item_embeddings.to('cuda:1')
        self.user_embedding = torch.nn.Parameter(user_embeddings)
        self.item_embedding = torch.nn.Parameter(item_embeddings)
        # print(self.user_embedding.device)
        # print(self.user_embedding)
        # self.user_embedding = torch.nn.functional.embedding(self.user_embedding, self.All_final_embedding)
        # self.item_embedding = torch.nn.functional.embedding(self.item_embedding, self.All_final_embedding)
        user_embed = [self.user_embedding]
        item_embed = [self.item_embedding]
        h = self.node_features

        for layer in self.layers:
            h_item = layer(self.graph, h, ('user', 'rate', 'item'))
            # 每一层都可以调用这个STAM，得到对应的STAM_weight值
            h_user = layer(self.graph, h, ('item', 'rated by', 'user'))
            h = {'user': h_user, 'item': h_item}

            user_embed.append(h_user)
            item_embed.append(h_item)

        user_embed = self.layer_attention(user_embed,self.W,self.a)
        item_embed = self.layer_attention(item_embed,self.W,self.a)
        h = {'user': user_embed, 'item': item_embed}

        return h

    def get_temporal_neighbors(self, input_idx):
        neigh_idx = F.embedding(input_idx, self.temporal_table)
        # [len(input_idx), S]
        stam_inputs = F.embedding(neigh_idx, self.init_embeddings)
        # [len(input_idx), S, d]
        return stam_inputs

    def get_stam_weights(self):
        # obtain spatiotemporal attention weights [M+N, M+N]
        length = self.n_users + self.n_items

        stam_batch_size = self.batch_size // 8
        # 整除（也称为地板除）操作符
        batch_num = int(length // stam_batch_size)
        
        # print(batch_num)  # 109
        for i in range(batch_num):
            start = i * stam_batch_size
            end = (i + 1) * stam_batch_size
            input_idx_batch = torch.arange(start, end)
            stam_inputs = self.get_temporal_neighbors(input_idx_batch)
            stam_outs_batch = self.stam_layer(stam_inputs)  # spatiotemporal neighbor embeddings [batch_size, S, d]
            # print(stam_outs_batch.shape)
            W_1 = torch.nn.functional.embedding(input_idx_batch, self.init_embeddings).unsqueeze(
                1)  # [batch_size, 1, d]
            stam_weights_batch = F.softmax(torch.squeeze(torch.matmul(stam_outs_batch, W_1.transpose(1, 2))),
                                           dim=1)  # [batch_size, S]
            if i == 0:
                stam_weights = stam_weights_batch
            else:
                stam_weights = torch.cat((stam_weights, stam_weights_batch), dim=0)
            # print(stam_weights.shape)
        input_idx_last = torch.arange(batch_num * stam_batch_size, self.n_users + self.n_items)
        stam_inputs = self.get_temporal_neighbors(input_idx_last)  # [batch_size, S, d]
        stam_outs_batch = self.stam_layer(stam_inputs)
        W_1 = torch.nn.functional.embedding(input_idx_last, self.init_embeddings).unsqueeze(1)  # [batch_size, 1, d]
        stam_weights_batch = F.softmax(torch.squeeze(torch.matmul(stam_outs_batch, torch.transpose(W_1, 1, 2))),
                                       dim=1)  # [batch_size, S]
        stam_weights = torch.cat((stam_weights, stam_weights_batch), dim=0)

        adj_mask = torch.multiply(stam_weights, torch.Tensor(self.mask))
        # print(adj_mask)
        adj_sum = torch.where(torch.sum(adj_mask, dim=1, keepdim=True).isnan(), torch.zeros_like(adj_mask),
                              adj_mask / torch.sum(adj_mask, dim=1, keepdim=True))
        bool_mask = self.mask > 0
        bool_mask = torch.from_numpy(bool_mask)
        adj = torch.masked_select(adj_sum, bool_mask)
        # print(bool_mask.reshape(1, -1)[0].view(-1, 1).repeat(1,2).shape)

        adj_indices = torch.masked_select(torch.from_numpy(self.indices),
                                          bool_mask.reshape(1, -1)[0].view(-1, 1).repeat(1, 2))
        adj_indices = adj_indices.tolist()
        adj_indices = [adj_indices[i:i + 2] for i in range(0, len(adj_indices), 2)]
        adj_indices = torch.tensor(adj_indices)
        # print(adj_indices)
        # print(adj.shape)
        self.stam_weights = torch.sparse.FloatTensor(adj_indices.t(), adj, torch.Size(
            [self.n_users + self.n_items, self.n_users + self.n_items]))
        # print(self.init_embeddings.shape)
        # print(self.stam_weights.shape)
        return self.stam_weights

    def get_stam_weight(self):
        # stacking L layers
        ego_embeddings = self.init_embeddings
        all_embeddings = [ego_embeddings]
        for k in range(self.num_layers):
            side_embeddings = torch.sparse.mm(self.A_new, ego_embeddings)
            ego_embeddings = side_embeddings
            all_embeddings += [ego_embeddings]
        all_embeddings = torch.stack(all_embeddings, dim=1)
        all_embeddings = torch.mean(all_embeddings, dim=1, keepdim=False)
        return all_embeddings
    
class DGRecO(BaseGraphModel):
    def __init__(self, args, dataloader, data_config):
        super(DGRecO, self).__init__(args, dataloader, data_config)
        self.W = torch.nn.Parameter(torch.randn(self.args.embed_size, self.args.embed_size))
        self.a = torch.nn.Parameter(torch.randn(self.args.embed_size))

        self.stam_layer = STAMLayer(input_dim=self.input_dim, n_heads=self.n_heads,
                                    input_length=self.input_length, hidden_dim=self.hidden_dim)

        self.All_final_embedding = self.get_stam_weight()


    def layer_attention(self, ls, W, a):
        tensor_layers = torch.stack(ls, dim=0)
        weight = torch.matmul(tensor_layers, W)
        weight = F.softmax(torch.matmul(weight, a), dim=0).unsqueeze(-1)
        tensor_layers = torch.sum(tensor_layers * weight, dim=0)
        return tensor_layers 
      
    def build_layer(self, idx):
        return DGRecLayer(self.args)
    
    def get_embedding(self):
        # 假设self.init_embeddings是一个张量
        # 首先，我们需要知道每个张量的长度
        user_embedding_length = len(self.user_embedding)
        item_embedding_length = len(self.item_embedding)
        # print(self.A_new.shape)
        # self.A_new = torch.nn.Parameter(self.A_new)
        # 然后，我们可以使用torch.split将init_embeddings拆分为user_embeddings和item_embeddings
        user_embeddings, item_embeddings = torch.split(self.All_final_embedding, [user_embedding_length,
                                                                                  item_embedding_length],
                                                       dim=0)
        user_embeddings = user_embeddings.to('cuda:0')
        item_embeddings = item_embeddings.to('cuda:0')
        self.user_embedding = torch.nn.Parameter(user_embeddings)
        self.item_embedding = torch.nn.Parameter(item_embeddings)
        # print(self.user_embedding.device)
        # print(self.user_embedding)
        # self.user_embedding = torch.nn.functional.embedding(self.user_embedding, self.All_final_embedding)
        # self.item_embedding = torch.nn.functional.embedding(self.item_embedding, self.All_final_embedding)
        user_embed = [self.user_embedding]
        item_embed = [self.item_embedding]
        h = self.node_features

        for layer in self.layers:
            h_item = layer(self.graph, h, ('user', 'rate', 'item'))
            # 每一层都可以调用这个STAM，得到对应的STAM_weight值
            h_user = layer(self.graph, h, ('item', 'rated by', 'user'))
            h = {'user': h_user, 'item': h_item}

            user_embed.append(h_user)
            item_embed.append(h_item)

        user_embed = self.layer_attention(user_embed,self.W,self.a)
        item_embed = self.layer_attention(item_embed,self.W,self.a)
        h = {'user': user_embed, 'item': item_embed}

        return h

    def get_temporal_neighbors(self, input_idx):
        neigh_idx = F.embedding(input_idx, self.temporal_table)
        # [len(input_idx), S]
        stam_inputs = F.embedding(neigh_idx, self.init_embeddings)
        # [len(input_idx), S, d]
        return stam_inputs

    
    def get_stam_weight(self):
        # stacking L layers
        ego_embeddings = self.init_embeddings
        all_embeddings = [ego_embeddings]
        self.norm_adj = TorchGraphInterface.convert_sparse_mat_to_tensor(self.norm_adj)
        for k in range(self.num_layers):
            side_embeddings = torch.sparse.mm(self.norm_adj, ego_embeddings)
            ego_embeddings = side_embeddings
            all_embeddings += [ego_embeddings]
        all_embeddings = torch.stack(all_embeddings, dim=1)
        all_embeddings = torch.mean(all_embeddings, dim=1, keepdim=False)
        return all_embeddings

# =======================================================================================
#  ↓↓↓ 将以下代码添加到您最初的 models.py 文件中 ↓↓↓
# =======================================================================================
import torch
import torch.nn as nn
import numpy as np

# 这是 SASRec 模型依赖的前馈网络模块
class PointWiseFeedForward(torch.nn.Module):
    def __init__(self, hidden_units, dropout_rate):
        super(PointWiseFeedForward, self).__init__()
        self.conv1 = torch.nn.Conv1d(hidden_units, hidden_units, kernel_size=1)
        self.dropout1 = torch.nn.Dropout(p=dropout_rate)
        self.relu = torch.nn.ReLU()
        self.conv2 = torch.nn.Conv1d(hidden_units, hidden_units, kernel_size=1)
        self.dropout2 = torch.nn.Dropout(p=dropout_rate)

    def forward(self, inputs):
        # PyTorch 的 Conv1d 需要 (N, C, L) 格式
        outputs = self.dropout2(self.conv2(self.relu(self.dropout1(self.conv1(inputs.transpose(-1, -2))))))
        outputs = outputs.transpose(-1, -2) # 转换回 (N, L, C)
        return outputs

# 这是适配后的 SASRec 模型主类
class SASRec(torch.nn.Module):
    # 修改了 __init__ 的参数以适配您的框架
    def __init__(self, args, dataloader, data_config):
        super(SASRec, self).__init__()
        
        # 从您的数据加载器中获取物品和用户数量
        item_num = data_config['n_items']
        
        self.item_num = item_num
        self.dev = args.device
        self.norm_first = args.norm_first if hasattr(args, 'norm_first') else False

        # 物品和位置嵌入层
        self.item_emb = torch.nn.Embedding(self.item_num + 1, args.hidden_units, padding_idx=0)
        self.pos_emb = torch.nn.Embedding(args.maxlen + 1, args.hidden_units, padding_idx=0)
        self.emb_dropout = torch.nn.Dropout(p=args.dropout_rate)

        # Transformer Blocks (Self-Attention + Feed Forward)
        self.attention_layernorms = torch.nn.ModuleList()
        self.attention_layers = torch.nn.ModuleList()
        self.forward_layernorms = torch.nn.ModuleList()
        self.forward_layers = torch.nn.ModuleList()

        self.last_layernorm = torch.nn.LayerNorm(args.hidden_units, eps=1e-8)

        for _ in range(args.num_blocks):
            new_attn_layernorm = torch.nn.LayerNorm(args.hidden_units, eps=1e-8)
            self.attention_layernorms.append(new_attn_layernorm)

            new_attn_layer = torch.nn.MultiheadAttention(args.hidden_units, args.num_heads, args.dropout_rate)
            self.attention_layers.append(new_attn_layer)

            new_fwd_layernorm = torch.nn.LayerNorm(args.hidden_units, eps=1e-8)
            self.forward_layernorms.append(new_fwd_layernorm)

            new_fwd_layer = PointWiseFeedForward(args.hidden_units, args.dropout_rate)
            self.forward_layers.append(new_fwd_layer)

    def log2feats(self, log_seqs):
        # 确保输入是 LongTensor
        if not isinstance(log_seqs, torch.Tensor):
            log_seqs = torch.LongTensor(log_seqs).to(self.dev)

        seqs = self.item_emb(log_seqs)
        seqs *= self.item_emb.embedding_dim ** 0.5
        
        # 创建位置ID
        positions = torch.arange(1, log_seqs.shape[1] + 1, device=self.dev).unsqueeze(0)
        positions = positions.repeat(log_seqs.shape[0], 1)
        positions *= (log_seqs != 0) # mask a padding

        seqs += self.pos_emb(positions)
        seqs = self.emb_dropout(seqs)

        # 创建因果关系mask (causal mask)
        tl = seqs.shape[1]
        attention_mask = ~torch.tril(torch.ones((tl, tl), dtype=torch.bool, device=self.dev))

        # Transformer blocks
        for i in range(len(self.attention_layers)):
            # PyTorch MHA需要 (Time, Batch, Channel)
            Q = torch.transpose(seqs, 0, 1)
            mha_outputs, _ = self.attention_layers[i](Q, Q, Q, attn_mask=attention_mask)
            
            seqs = self.attention_layernorms[i](Q + mha_outputs)
            seqs = torch.transpose(seqs, 0, 1)
            
            seqs = self.forward_layernorms[i](seqs + self.forward_layers[i](seqs))

        log_feats = self.last_layernorm(seqs)
        return log_feats

    def forward(self, u, seq, pos, neg): # 训练时使用
        log_feats = self.log2feats(seq)

        if not isinstance(pos, torch.Tensor):
            pos = torch.LongTensor(pos).to(self.dev)
        if not isinstance(neg, torch.Tensor):
            neg = torch.LongTensor(neg).to(self.dev)

        pos_embs = self.item_emb(pos)
        neg_embs = self.item_emb(neg)

        pos_logits = (log_feats * pos_embs).sum(dim=-1)
        neg_logits = (log_feats * neg_embs).sum(dim=-1)

        return pos_logits, neg_logits

    # !!! 新增的 get_score 方法，用于兼容您原有的 tester.py !!!
    def get_score(self, users, seqs):
        # users 在这里没用到，但保持接口一致性
        log_feats = self.log2feats(seqs)

        # 只使用序列最后一个物品的输出来做预测
        final_feat = log_feats[:, -1, :]

        # 与所有物品的嵌入进行矩阵乘法，得到分数
        all_item_embs = self.item_emb.weight # (item_num+1, hidden_units)
        
        # (batch_size, hidden_units) * (hidden_units, item_num+1) -> (batch_size, item_num+1)
        scores = torch.matmul(final_feat, all_item_embs.t())

        return scores
# =======================================================================================
#  ↓↓↓ 将这个 predict 方法添加到 models.py 的 SASRec 类中 ↓↓↓
# =======================================================================================

    # 在 class SASRec(torch.nn.Module): 内部
    
    def predict(self, user_ids, log_seqs, item_indices): # for inference
        # 确保输入是正确的类型和设备
        log_seqs_tensor = torch.LongTensor(log_seqs).to(self.dev)
        item_indices_tensor = torch.LongTensor(item_indices).to(self.dev)
        
        log_feats = self.log2feats(log_seqs_tensor) # (U, T, C)

        final_feat = log_feats[:, -1, :] # (U, C)

        item_embs = self.item_emb(item_indices_tensor) # (U, I, C)

        logits = item_embs.matmul(final_feat.unsqueeze(-1)).squeeze(-1) # (U, I)

        return logits.cpu().numpy() # 返回numpy数组以便排序