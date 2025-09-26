import argparse


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', default='TaoBao', type=str,
                        help='Dataset to use')
    parser.add_argument('--seed', default=2022, type=int,
                        help='seed for experiment')
    parser.add_argument('--embed_size', default=64, type=int,
                        help='embedding size for all layer')  ####和hiddendim一个维度
    parser.add_argument('--lr', default=0.08, type=float,
                        help='learning rate')
    parser.add_argument('--weight_decay', default=9e-9, type=float,
                        help="weight decay for adam optimizer")
    parser.add_argument('--model', default='DGRecO', type=str,
                        help='model selection')
    parser.add_argument('--epoch', default=1000, type=int,
                        help='epoch number')
    parser.add_argument('--patience', default=15, type=int,
                        help='early_stop validation')
    parser.add_argument('--batch_size', default=1024, type=int,
                        help='batch size')  #######
    parser.add_argument('--layers', default=1, type=int,
                        help='layer number')  #######
    parser.add_argument('--gpu', default=0, type=int,
                        help='-1 for cpu, 0 for gpu:0')
    parser.add_argument('--k_list', default=[100,300], type=list,
                        help='topk evaluation')
    parser.add_argument('--k', default=100, type=int,
                        help='neighbor number in each GNN aggregation')  #######
    parser.add_argument('--neg_number', default=4, type=int,
                        help='negative sampler number for each positive pair')
    parser.add_argument('--metrics', default=['recall', 'hit_ratio', 'coverage'])
    parser.add_argument('--sigma', default=2.0, type=float,
                        help='sigma for gaussian kernel')
    parser.add_argument('--gamma', default=1.0, type=float,
                        help='gamma for gaussian kernel')
    parser.add_argument('--category_balance', default=True, type=bool,
                        help='whether make loss category balance')
    parser.add_argument('--beta_class', default=0.97, type=float,
                        help='class re-balanced loss beta')  ##########
    parser.add_argument('--layer_size', nargs='?', default='[64]',
                        help='Output sizes of every layer')

    # STAM新加的
    parser.add_argument('--n_heads', type=int, default=8,
                        help='the number of attention heads')  ########
    parser.add_argument('--input_dim', type=int, default=64,
                        help='input dim(embedding size)')
    parser.add_argument('--maxlen', type=int, default=30,
                        help='the length of input sequence')
    parser.add_argument('--hidden_dim', type=int, default=64,
                        help='hidden dim for STAM')  #######
    parser.add_argument('--dim', type=int, default=32,
                        help='dim for FFN')
    parser.add_argument('--attn_drop', type=float, default=0.5,
                        help='attn drop')  ##############
    parser.add_argument('--num_layers', type=int, default=5,
                        help='the layer sizes of propagations')  ###################

    args = parser.parse_args()
    return args
