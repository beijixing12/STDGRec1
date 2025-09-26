import torch
from torch.utils.data import WeightedRandomSampler

class NegativeSampler:
    def __init__(self, args, dataloader, device):
        self.num_user = dataloader.user_number
        self.num_item = dataloader.item_number
        self.adj = dataloader.train_csr
        self.batch_size = args.batch_size
        self.neg_number = args.neg_number
        self.device = device

    def random_sample(self, users):
        weight = torch.ones((users.shape[0], self.num_item)).to(self.device)
        # 建一个(用户的数量x物品的数量)的全1张量，并将其移到设备上
        mask = torch.tensor(self.adj[users.cpu()].toarray()).bool().to(self.device)
        # 根据用户列表创建了一个布尔掩码，其中对应的物品与用户有交互（即物品在用户的邻接矩阵中）
        weight[mask] = 0.0
        # 将掩码中对应的位置设置为0，意味着这些物品不能被选择为负物品
        items = WeightedRandomSampler(weight, self.neg_number, replacement = False)
        # 使用权重随机选择物品作为负物品，其中weight是前面创建的权重张量，
        # self.neg_number表示要选择的负物品数量，
        # replacement = False表示选择过程中不能重复选择同一个物品
        items = torch.tensor(list(items)).reshape(-1)
        # 将选择的负物品列表转换为张量，并将其形状重新调整为(-1)，这样可以将其作为一行代码返回
        return items
