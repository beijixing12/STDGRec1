import torch.nn as nn
import torch as th
import torch
import torch.nn.functional as F
from utils.parser import parse_args
import dgl.function as fn
args = parse_args()

class TorchGraphInterface(object):
    def __init__(self):
        pass

    @staticmethod
    def convert_sparse_mat_to_tensor(X):
        coo = X.tocoo()
        i = torch.LongTensor([coo.row, coo.col])
        v = torch.from_numpy(coo.data).float()
        return torch.sparse.FloatTensor(i, v, coo.shape)
    

class DGRecLayer(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.k = args.k
        self.sigma = args.sigma
        self.gamma = args.gamma

    def similarity_matrix(self, X, sigma=1.0, gamma=2.0):
        dists = th.cdist(X, X)  # 计算两个输入张量之间距离的函数
        sims = th.exp(-dists / (sigma * dists.mean(dim=-1).mean(dim=-1).reshape(-1, 1, 1)))
        # 对dists进行操作，计算每个距离除以一个缩放因子。这个缩放因子是由参数sigma和dists的平均值计算得到的。
        # 具体来说，首先使用dists.mean(dim=-1)计算出所有距离的平均值，
        # 然后使用mean(dim=-1).reshape(-1, 1, 1)将这个平均值转换成一个三维的张量，以便于进行元素级的除法操作。
        # 接着，将上一步得到的结果取负数，然后应用指数函数th.exp(- ...)
        return sims

    def submodular_selection_feature(self, nodes):
        device = nodes.mailbox['m'].device
        feature = nodes.mailbox['m']
        # 这里的mailbox是一个在图神经网络（GraphNeuralNetwork，GNN）中的概念，
        # 通常用于指代节点（nodes）之间传递的消息或者数据。
        # 在图神经网络中，每个节点（node）会与其邻居节点进行信息的交互和更新。
        # 这些信息可能包括节点的特征、邻居节点的特征、节点与其邻居节点的相似度等。
        # 这些信息会被封装成消息（message）并存储在每个节点的mailbox中，以便节点在后续的迭代中更新自己的状态。
        # 在你的代码中，nodes.mailbox['m']
        # 表示从节点nodes的mailbox中获取消息m。这个消息可能包含了节点的特征以及其他一些信息，然后被用于计算相似度矩阵sims。
        # 这是一种在图神经网络中传递信息的方式，使得每个节点可以获取到其邻居节点的信息，从而更好地进行节点的特征更新和节点的选择。
        sims = self.similarity_matrix(feature, self.sigma, self.gamma)

        batch_num, neighbor_num, feature_size = feature.shape
        nodes_selected = []
        cache = th.zeros((batch_num, 1, neighbor_num), device=device)

        for i in range(self.k):
            gain = th.sum(th.maximum(sims, cache) - cache, dim=-1)

            selected = th.argmax(gain, dim=1)
            cache = th.maximum(sims[th.arange(batch_num, device=device), selected].unsqueeze(1), cache)

            nodes_selected.append(selected)
            # 它计算了每个节点与之前选择的节点的最大相似性得分((th.maximum(sims,cache))，然后减去缓存中的相似性得分(cache)
            # 通过这样的操作，我们得到一个得分矩阵gain，其中每个元素表示相应节点相对于之前选择的节点的增益。
            # 然后，我们找到得分最大的节点索引（th.argmax(gain, dim=1)），并将其添加到已选择的节点列表中。
            # 同时，更新缓存为新选择的节点与之前选择的节点的最大相似性得分

        return th.stack(nodes_selected).t()
        # th.stack(nodes_selected)：这一步是将一个列表（nodes_selected）转换为一个新的张量（即多维数组）。
        # 在PyTorch中，th.stack()函数可以将一个列表或者一个具有相同形状的张量序列沿着某个维度进行连接。
        # 在这里，它沿着第一维度（即行）进行了连接，使得每个节点都有一个单独的行。
        # .t()：这是转置操作。
        # 在PyTorch中，.t()或者.permute(1,0) * 可以将一个二维张量转置，即将行和列互换。

    def sub_reduction(self, nodes):
        # -1 indicate user-> node, which does not include category information
        mail = nodes.mailbox['m']
        batch_size, neighbor_size, feature_size = mail.shape

        if (-1 in nodes.mailbox['c']) or nodes.mailbox['m'].shape[1] <= self.k:
            # 判断节点的类别信息中是否包含 - 1或者节点特征矩阵的列数是否小于等于k
            mail = mail.sum(dim=1)
            # 如果上述条件为真，对邮件按行求和。
            # 这意味着对于这些节点，我们只需考虑它们的类别或特征的总体影响，而无需考虑其邻居的影响
        else:
            neighbors = self.submodular_selection_feature(nodes)
            mail = mail[th.arange(batch_size, dtype=th.long, device=mail.device).unsqueeze(-1), neighbors]
            # th.arange是PyTorch中的一个函数，用于生成一个范围的一维张量。这里，它生成了一个长度为batch_size的一维张量，
            # 其中的元素都是从0到batch_size - 1的整数。dtype = th.long指定了生成的元素的类型为长整型。
            # device = mail.device指定了生成的张量应该在与mail相同的设备上（例如，如果在GPU上，则生成的张量也会在GPU上）。
            # unsqueeze(-1)是用于在最后一个维度上添加一个维度，这样生成的张量就变成了二维的
            # 具体来说，它首先选取了mail中每个位置的行（即每个节点），然后根据neighbors中的列索引来选取对应的行（即邻居节点）
            mail = mail.sum(dim=1)
            # 对切片结果按行求和。这意味着，对于这些节点，我们不仅需要考虑它们自身的类别或特征，还需要考虑其邻居的影响
        return {'h': mail}

    def category_aggregation(self, edges):
        return {'c': edges.src['category'], 'm': edges.src['h']}

    def forward(self, graph, h, etype):
        with graph.local_scope():
            src, _, dst = etype
            # 从etype中解包源节点（src）和目标节点（dst）
            feat_src = h[src]
            feat_dst = h[dst]

            degs = graph.out_degrees(etype=etype).float().clamp(min=1)
            # 获取与给定边类型etype相关的出度，并将其转换为浮点数，确保每个节点的度数至少为1
            norm = th.pow(degs, -0.5)
            # 计算每个节点的度的倒数的平方根，用于归一化源节点的特征
            shp = norm.shape + (1,) * (feat_src.dim() - 1)
            # 计算归一化因子的形状，并将其与源节点特征的形状相加
            norm = th.reshape(norm, shp)
            # 将归一化因子重塑为与源节点特征相同的形状
            feat_src = feat_src * norm
            # 将源节点特征与归一化因子相乘，得到归一化的源节点特征

            graph.nodes[src].data['h'] = feat_src
            graph.update_all(self.category_aggregation, self.sub_reduction, etype=etype)

            rst = graph.nodes[dst].data['h']
            degs = graph.in_degrees(etype=etype).float().clamp(min=1)
            norm = th.pow(degs, -0.5)
            shp = norm.shape + (1,) * (feat_dst.dim() - 1)
            norm = th.reshape(norm, shp)
            rst = rst * norm
            return rst
            # 这段代码的作用是在给定的图上执行一次消息传递过程。
            # 它首先获取源节点和目标节点的特征，然后对源节点进行归一化处理，并将其特征存储在源节点的数据中。
            # 接下来，它更新图中的所有与给定边类型相关的节点，并从目标节点的数据中获取更新后的特征。
            # 最后，它再次对目标节点进行归一化处理，并返回更新后的目标节点的特征

class NGCFLayer(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.args = args
        self.weight = torch.nn.Parameter(torch.randn(self.args.embed_size, self.args.embed_size))
        # self.weight = nn.Parameter(th.Tensor(in_feats, out_feats))
        self.activation = F.relu
        nn.init.xavier_uniform_(self.weight, gain=nn.init.calculate_gain('relu'))
        
    def forward(self, graph, h, etype):
        with graph.local_scope():
            src, _, dst = etype
            # 从etype中解包源节点（src）和目标节点（dst）
            feat_src = h[src]
            feat_dst = h[dst]

            degs = graph.out_degrees(etype=etype).float().clamp(min=1)
            # 获取与给定边类型etype相关的出度，并将其转换为浮点数，确保每个节点的度数至少为1
            norm = th.pow(degs, -0.5)
            # 计算每个节点的度的倒数的平方根，用于归一化源节点的特征
            shp = norm.shape + (1,) * (feat_src.dim() - 1)
            # 计算归一化因子的形状，并将其与源节点特征的形状相加
            norm = th.reshape(norm, shp)
            # 将归一化因子重塑为与源节点特征相同的形状
            feat_src = feat_src * norm
            # 将源节点特征与归一化因子相乘，得到归一化的源节点特征

            graph.nodes[src].data['h'] = feat_src
            # graph.update_all(self.category_aggregation, self.sub_reduction, etype=etype)
            graph.update_all(fn.copy_u('h', 'm'), fn.sum('m', 'h'), etype=etype)
            rst = graph.nodes[dst].data['h']
            degs = graph.in_degrees(etype=etype).float().clamp(min=1)
            norm = th.pow(degs, -0.5)
            shp = norm.shape + (1,) * (feat_dst.dim() - 1)
            norm = th.reshape(norm, shp)
            rst = rst * norm
            rst = th.matmul(rst, self.weight)
            rst = self.activation(rst)
            return rst

class LightGCNlayer(nn.Module): 
    def __init__(self, args): 
        super().__init__() 
        
    def forward(self, graph, h, etype):
        with graph.local_scope():
            src, _, dst = etype
            # 从etype中解包源节点（src）和目标节点（dst）
            feat_src = h[src]
            feat_dst = h[dst]

            degs = graph.out_degrees(etype=etype).float().clamp(min=1)
            # 获取与给定边类型etype相关的出度，并将其转换为浮点数，确保每个节点的度数至少为1
            norm = th.pow(degs, -0.5)
            # 计算每个节点的度的倒数的平方根，用于归一化源节点的特征
            shp = norm.shape + (1,) * (feat_src.dim() - 1)
            # 计算归一化因子的形状，并将其与源节点特征的形状相加
            norm = th.reshape(norm, shp)
            # 将归一化因子重塑为与源节点特征相同的形状
            feat_src = feat_src * norm
            # 将源节点特征与归一化因子相乘，得到归一化的源节点特征

            graph.nodes[src].data['h'] = feat_src
            # graph.update_all(self.category_aggregation, self.sub_reduction, etype=etype)
            graph.update_all(fn.copy_u('h', 'm'), fn.sum('m', 'h'), etype=etype)
            rst = graph.nodes[dst].data['h']
            degs = graph.in_degrees(etype=etype).float().clamp(min=1)
            norm = th.pow(degs, -0.5)
            shp = norm.shape + (1,) * (feat_dst.dim() - 1)
            norm = th.reshape(norm, shp)
            rst = rst * norm
            return rst
        
class SimLayer(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.k = args.k
        self.sigma = args.sigma
        self.gamma = args.gamma

    def similarity_matrix(self, X, sigma=1.0, gamma=2.0):
        dists = th.cdist(X, X)  # 计算两个输入张量之间距离的函数
        sims = th.exp(-dists / (sigma * dists.mean(dim=-1).mean(dim=-1).reshape(-1, 1, 1)))
        # 对dists进行操作，计算每个距离除以一个缩放因子。这个缩放因子是由参数sigma和dists的平均值计算得到的。
        # 具体来说，首先使用dists.mean(dim=-1)计算出所有距离的平均值，
        # 然后使用mean(dim=-1).reshape(-1, 1, 1)将这个平均值转换成一个三维的张量，以便于进行元素级的除法操作。
        # 接着，将上一步得到的结果取负数，然后应用指数函数th.exp(- ...)
        return sims

    def submodular_selection_feature(self, nodes):
        device = nodes.mailbox['m'].device
        feature = nodes.mailbox['m']
        # 这里的mailbox是一个在图神经网络（GraphNeuralNetwork，GNN）中的概念，
        # 通常用于指代节点（nodes）之间传递的消息或者数据。
        # 在图神经网络中，每个节点（node）会与其邻居节点进行信息的交互和更新。
        # 这些信息可能包括节点的特征、邻居节点的特征、节点与其邻居节点的相似度等。
        # 这些信息会被封装成消息（message）并存储在每个节点的mailbox中，以便节点在后续的迭代中更新自己的状态。
        # 在你的代码中，nodes.mailbox['m']
        # 表示从节点nodes的mailbox中获取消息m。这个消息可能包含了节点的特征以及其他一些信息，然后被用于计算相似度矩阵sims。
        # 这是一种在图神经网络中传递信息的方式，使得每个节点可以获取到其邻居节点的信息，从而更好地进行节点的特征更新和节点的选择。
        sims = self.similarity_matrix(feature, self.sigma, self.gamma)

        batch_num, neighbor_num, feature_size = feature.shape
        nodes_selected = []
        cache = th.zeros((batch_num, 1, neighbor_num), device=device)

        for i in range(self.k):
            gain = th.sum(th.maximum(sims, cache) - cache, dim=-1)

            selected = th.argmax(gain, dim=1)
            cache = th.maximum(sims[th.arange(batch_num, device=device), selected].unsqueeze(1), cache)

            nodes_selected.append(selected)
            # 它计算了每个节点与之前选择的节点的最大相似性得分((th.maximum(sims,cache))，然后减去缓存中的相似性得分(cache)
            # 通过这样的操作，我们得到一个得分矩阵gain，其中每个元素表示相应节点相对于之前选择的节点的增益。
            # 然后，我们找到得分最大的节点索引（th.argmax(gain, dim=1)），并将其添加到已选择的节点列表中。
            # 同时，更新缓存为新选择的节点与之前选择的节点的最大相似性得分

        return th.stack(nodes_selected).t()
        # th.stack(nodes_selected)：这一步是将一个列表（nodes_selected）转换为一个新的张量（即多维数组）。
        # 在PyTorch中，th.stack()函数可以将一个列表或者一个具有相同形状的张量序列沿着某个维度进行连接。
        # 在这里，它沿着第一维度（即行）进行了连接，使得每个节点都有一个单独的行。
        # .t()：这是转置操作。
        # 在PyTorch中，.t()或者.permute(1,0) * 可以将一个二维张量转置，即将行和列互换。

    def sub_reduction(self, nodes):
        # -1 indicate user-> node, which does not include category information
        mail = nodes.mailbox['m']
        batch_size, neighbor_size, feature_size = mail.shape

        if (-1 in nodes.mailbox['c']) or nodes.mailbox['m'].shape[1] <= self.k:
            # 判断节点的类别信息中是否包含 - 1或者节点特征矩阵的列数是否小于等于k
            mail = mail.sum(dim=1)
            # 如果上述条件为真，对邮件按行求和。
            # 这意味着对于这些节点，我们只需考虑它们的类别或特征的总体影响，而无需考虑其邻居的影响
        else:
            neighbors = self.submodular_selection_feature(nodes)
            mail = mail[th.arange(batch_size, dtype=th.long, device=mail.device).unsqueeze(-1), neighbors]
            # th.arange是PyTorch中的一个函数，用于生成一个范围的一维张量。这里，它生成了一个长度为batch_size的一维张量，
            # 其中的元素都是从0到batch_size - 1的整数。dtype = th.long指定了生成的元素的类型为长整型。
            # device = mail.device指定了生成的张量应该在与mail相同的设备上（例如，如果在GPU上，则生成的张量也会在GPU上）。
            # unsqueeze(-1)是用于在最后一个维度上添加一个维度，这样生成的张量就变成了二维的
            # 具体来说，它首先选取了mail中每个位置的行（即每个节点），然后根据neighbors中的列索引来选取对应的行（即邻居节点）
            mail = mail.sum(dim=1)
            # 对切片结果按行求和。这意味着，对于这些节点，我们不仅需要考虑它们自身的类别或特征，还需要考虑其邻居的影响
        return {'h': mail}

    def category_aggregation(self, edges):
        return {'c': edges.src['category'], 'm': edges.src['h']}

    def forward(self, graph, h, etype):
        with graph.local_scope():
            src, _, dst = etype
            # 从etype中解包源节点（src）和目标节点（dst）
            feat_src = h[src]
            feat_dst = h[dst]

            degs = graph.out_degrees(etype=etype).float().clamp(min=1)
            # 获取与给定边类型etype相关的出度，并将其转换为浮点数，确保每个节点的度数至少为1
            norm = th.pow(degs, -0.5)
            # 计算每个节点的度的倒数的平方根，用于归一化源节点的特征
            shp = norm.shape + (1,) * (feat_src.dim() - 1)
            # 计算归一化因子的形状，并将其与源节点特征的形状相加
            norm = th.reshape(norm, shp)
            # 将归一化因子重塑为与源节点特征相同的形状
            feat_src = feat_src * norm
            # 将源节点特征与归一化因子相乘，得到归一化的源节点特征

            graph.nodes[src].data['h'] = feat_src
            graph.update_all(self.category_aggregation, self.sub_reduction, etype=etype)

            rst = graph.nodes[dst].data['h']
            degs = graph.in_degrees(etype=etype).float().clamp(min=1)
            norm = th.pow(degs, -0.5)
            shp = norm.shape + (1,) * (feat_dst.dim() - 1)
            norm = th.reshape(norm, shp)
            rst = rst * norm
            return rst
            # 这段代码的作用是在给定的图上执行一次消息传递过程。
            # 它首先获取源节点和目标节点的特征，然后对源节点进行归一化处理，并将其特征存储在源节点的数据中。
            # 接下来，它更新图中的所有与给定边类型相关的节点，并从目标节点的数据中获取更新后的特征。
            # 最后，它再次对目标节点进行归一化处理，并返回更新后的目标节点的特征



class STAMLayer(nn.Module):
    def __init__(self, input_dim, n_heads, input_length, hidden_dim, **kwargs):
        super(STAMLayer, self).__init__()
        self.n_heads = n_heads
        self.input_dim = input_dim
        self.input_length = input_length
        self.hidden_dim = hidden_dim  # D'
        self.attn_drop = args.attn_drop
        self.attention_head_size = int(hidden_dim / n_heads)

        # Initialize the embeddings
        self.position_embedding = nn.Parameter(torch.randn((input_length, input_dim), dtype=torch.float32))
        self.Q_embedding = nn.Parameter(torch.randn((input_dim, hidden_dim), dtype=torch.float32))
        self.K_embedding = nn.Parameter(torch.randn((input_dim, hidden_dim), dtype=torch.float32))
        self.V_embedding = nn.Parameter(torch.randn((input_dim, hidden_dim), dtype=torch.float32))
        self.conv1d = nn.Conv1d(in_channels=self.input_length, out_channels=self.input_length, kernel_size=1)

    def __call__(self, inputs):
        position_inputs = torch.arange(self.input_length).unsqueeze(0).repeat(inputs.shape[0], 1)
        temporal_inputs = inputs + torch.nn.functional.embedding(position_inputs, self.position_embedding)

        q = torch.tensordot(temporal_inputs, self.Q_embedding, dims=([2], [0]))  # [batch_size, S, D']
        k = torch.tensordot(temporal_inputs, self.K_embedding, dims=([2], [0]))  # [batch_size, S, D']
        v = torch.tensordot(temporal_inputs, self.V_embedding, dims=([2], [0]))  # [batch_size, S, D']

        batch_size = inputs.shape[0]
        q = q.reshape(batch_size, self.input_length, self.n_heads, self.attention_head_size).permute(0, 2, 1, 3)
        k = k.reshape(batch_size, self.input_length, self.n_heads, self.attention_head_size).permute(0, 2, 1, 3)
        v = v.reshape(batch_size, self.input_length, self.n_heads, self.attention_head_size).permute(0, 2, 1, 3)

        outputs = torch.matmul(q, k.transpose(-2, -1)) / (self.input_length ** 0.5)
        input_mask = torch.ones(size=(batch_size, self.input_length), dtype=torch.int32)
        to_mask = torch.reshape(input_mask, [batch_size, 1, self.input_length]).float()
        broadcast_ones = torch.ones(size=(batch_size, self.input_length, 1), dtype=torch.float32)
        mask = broadcast_ones * to_mask
        attention_mask = mask.unsqueeze(1)
        adder = (1.0 - attention_mask.float()) * -10000.0
        outputs += adder

        att_weights = F.softmax(outputs, dim=-1)
        att_weights = F.dropout(att_weights, p=self.attn_drop)

        h = torch.matmul(att_weights, v)
        h = h.permute(0, 2, 1, 3)
        h = h.reshape(batch_size, self.input_length, self.hidden_dim)
        ST_emb = self.feedforward(h)
        ST_emb += temporal_inputs
        return nn.functional.normalize(ST_emb, p=2, dim=2)

    def feedforward(self, inputs):
        outputs = self.conv1d(inputs)
        outputs += inputs
        return outputs
