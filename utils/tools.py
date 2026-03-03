import random

def generate_hb_pair(B):
    """
    generate the high bandwidth domain pair
    """
    hb_pair = {}
    for i in range(1, B):
        for j in range(0,i):
            hb_pair[(j, i)] = 0
    return hb_pair


def find_one_node_placement(node, placement):
    idx = -1
    for i in range(len(placement)):
        for j in range(len(placement[i])):
            if placement[i][j] == node:
                return i
    return idx

