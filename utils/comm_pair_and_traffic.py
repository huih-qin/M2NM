import math
from utils.tools import generate_hb_pair, find_one_node_placement
import copy

def rhd_nep_comm_pair_d(n_1, k) ->list:
    """
    the communication pair of the non expert block in the kth phase of all-reduce (from definition method)
    """
    k = k-1
    visited = set()
    phase_comm_pair = []
    D_nep = 2**n_1
    for j in range(1, D_nep + 1):
        if j not in visited:
            phase_comm_pair.append((j, j + 2**k))
            visited.add(j + 2**k)
    return phase_comm_pair


def rhd_nep_comm_pair_m(n_1, k) -> list:
    """
    the communication pair of the non expert block in the kth phase of all-reduce (from math method) 

    param n_1: n_1 = log_2(D^nep)
    param k : k \in [0, n_1)  
    """
    phase_comm_pair = []
    for j in range(0, 2**(n_1 - k -1)):
        for i  in range(j * 2**(k+1), j * 2**(k+1) + 2**k):
            phase_comm_pair.append((i, i + 2**k))
    
    return phase_comm_pair


def rhd_ep_comm_pair_d(n_2, k, E):
    """
    the communication pair of the expert block in the kth phase of all-reduce (from definition method) 
    """
    D_ep = 2 ** n_2 
    exp_nodes = [[m + (i - 1) *E for i in range(1, D_ep + 1)] for m in range(1, E + 1)]
    k  = k - 1
    phase_comm_pair = []
    for m in range(0, E):
        visited = set()
        for j in range(1, D_ep + 1):
            if j not in visited:
                phase_comm_pair.append((exp_nodes[m][j - 1], exp_nodes[m][j + 2**k -1]))
                visited.add(j + 2**k)
    return phase_comm_pair


def rhd_ep_comm_pair_m(n_2, k, E, PP = 1):
    """
    the communication pair of the expert block in the kth phase of all-reduce (from math method) 

    param n_2: n_2 = log_2(D^ep)
    param k : k \in [0, n_2)
    param E: the number of experts  
    """
    phase_comm_pair = []
    for d in range(0, E):
        for j in range(0, 2**(n_2 - k - 1)):
            for i in range(j * 2**(k + 1), j * 2**(k+1) + 2**k):
                phase_comm_pair.append((d + i * E, d + (i + 2**k)*E))
    return phase_comm_pair


def pairwise_ep_comm_pair_d(D_ep, k, E):
    """
    the communtion pair of the expert block in the kth phase of all-to-all (from definition method)
    """
    expert_groups = [[i + (m - 1) * E for i in range(1, E + 1)] for m in range(1, D_ep + 1)]
    phase_comm_pair = []
    for m in range(0, D_ep):
        for i in range(0, E):
            phase_comm_pair.append((expert_groups[m][i], expert_groups[m][(i + k) % E]))
    return phase_comm_pair



def pairwise_ep_comm_pair_m(D_ep, k, E):
    """
    the communtion pair of the expert block in the kth phase of all-to-all (from math method)

    param D_ep: D_ep data parallemlism
    param k: k \in [0, E)
    param E: the number of experts 
    """
    phase_comm_pair = []
    for e in range(0, D_ep):
        for i in range(0, E):
            phase_comm_pair.append((i + e*E, (i + k) % E + e*E))
    return phase_comm_pair


def calculate_sum_cross_tp(comm_pair, placement, B):
    """
    calculate the max number of tp groups communicates with each other cross domainin the kth phase
    
    param comm_pair: the communication pair of the kth phase
    param placement: the placement
    """
    hb_pair = generate_hb_pair(B)
    for tp_1, tp_2 in comm_pair:
        domain_1 = find_one_node_placement(tp_1, placement)
        domain_2 = find_one_node_placement(tp_2, placement)
        if domain_1 != domain_2:
            if domain_1 > domain_2:
                domain_1, domain_2 = domain_2, domain_1
            hb_pair[(domain_1, domain_2)] += 1
    return sum(hb_pair.values())
