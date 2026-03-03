import numpy as np
import math
from utils import comm_pair_and_traffic
from utils.config import model_param


def generate_communicate_matrix(model_name):
    N = model_param[model_name]["n"] // model_param[model_name]["t"]
    E = model_param[model_name]["e"]
    ep_expert_block, nep_data_block, ep_data_block = get_traffic_block(model_name)

    A = np.zeros((N, N))

    D_nep = N 
    n_1 = int(math.log2(D_nep))
    for k in range(0, n_1):
        comm_pair = comm_pair_and_traffic.rhd_nep_comm_pair_m(n_1, k)
        comm_traffic = (1 / 2 **k) * nep_data_block
        for pair in comm_pair:
            A[pair[0]][pair[1]] += comm_traffic
            A[pair[1]][pair[0]] += comm_traffic

    n_2 = int(math.log2(D_nep // E))
    for k in range(n_2):
        comm_pair = comm_pair_and_traffic.rhd_ep_comm_pair_m(n_2, k, E)
        comm_traffic = (1 / 2 **k) * ep_data_block
        for pair in comm_pair:
            A[pair[0]][pair[1]] += comm_traffic
            A[pair[1]][pair[0]] += comm_traffic

    for k in range(E):
        comm_pair = comm_pair_and_traffic.pairwise_ep_comm_pair_m(N // E, k, E)
        comm_traffic = ep_expert_block / E
        for pair in comm_pair:
            A[pair[0]][pair[1]] += comm_traffic
    return A



def cross_tracffic(N, B, E, placement, model_name):
    # -------- calculate non-expert data parallelism --------
    ep_cross_traffic = 0
    dpm_cross_traffic = 0
    dpa_cross_traffic = 0
    cross_traffic = 0

    ep_expert_block, nep_data_block, ep_data_block = get_traffic_block(model_name)
    
    D_nep = N 
    n_1 = int(math.log2(D_nep))
    for k in range(0, n_1):
        comm_pair = comm_pair_and_traffic.rhd_nep_comm_pair_m(n_1, k)
        comm_traffic = (1 / 2 **k) * nep_data_block
        sum_cross_tp = comm_pair_and_traffic.calculate_sum_cross_tp(comm_pair, placement, B)
        cross_traffic += 2 * sum_cross_tp * comm_traffic
        dpa_cross_traffic += 2 * sum_cross_tp * comm_traffic


    n_2 = int(math.log2(D_nep // E))
    for k in range(0, n_2):
        comm_pair = comm_pair_and_traffic.rhd_ep_comm_pair_m(n_2, k, E)
        comm_traffic = (1 / 2 **k) * ep_data_block
        sum_cross_tp = comm_pair_and_traffic.calculate_sum_cross_tp(comm_pair, placement, B)
        cross_traffic += 2 * sum_cross_tp * comm_traffic
        dpm_cross_traffic += 2 * sum_cross_tp * comm_traffic


    for k in range(0, E):
        comm_pair = comm_pair_and_traffic.pairwise_ep_comm_pair_m(N // E, k, E)
        comm_traffic = ep_expert_block / E
        sum_cross_tp = comm_pair_and_traffic.calculate_sum_cross_tp(comm_pair, placement, B)
        cross_traffic += sum_cross_tp * comm_traffic
        ep_cross_traffic += sum_cross_tp * comm_traffic
    return (cross_traffic, dpa_cross_traffic, dpm_cross_traffic, ep_cross_traffic)


def get_traffic_block(model_name):
    model = model_param[model_name]
    ep_block = 6 * model["mbn"] * model["l"] * model["mbs"] * model["s"] * model["h"] * model["k"] * model["c"] / 1024**3
    dnep_traffic_block  = 2 * model["l"] * ((4 * model["h"] ** 2 + 3 * model["h"]) / model["t"] + 3 * model["h"]) * model["t"] / 1024**3 
    dep_block = 2 * model["l"] * (((8 * model["h"]** 2 + 4 * model["h"]) / model["t"] + model["h"]) * model["F"] / model["e"] + 2 *model["h"])* model["t"]/ 1024**3
    return ep_block, dnep_traffic_block, dep_block

    