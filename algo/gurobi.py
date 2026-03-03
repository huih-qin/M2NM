import gurobipy as gp
from gurobipy import GRB
import numpy as np
from utils import comm_matrix
from utils.logger import logger
from utils.config import model_param

def solve_by_gurobi(model_name, L):
    B =  len(L)
    model = model_param[model_name]
    tp_group_num = model["n"] // model["t"]
    EP = model["e"] 
    A = comm_matrix.generate_communicate_matrix(model_name)

    model = gp.Model()

    x = model.addVars(tp_group_num, B, vtype=GRB.BINARY, name="x")
    Ax = [gp.quicksum(A[i][k] * x[k, j]  for k in range(tp_group_num)) 
                                    for i in range(tp_group_num) 
                                for j in range(B)
                                ]

    x_TAx = [gp.quicksum(x[k, i] * Ax[k*B + j] for k in range(tp_group_num)) for i in range(B) for j in range(B)]


    model.setObjective(1/2 * gp.quicksum(x_TAx[j*B + j] for j in range(B)), GRB.MAXIMIZE)
    for i in range(tp_group_num):
        model.addConstr(gp.quicksum(x[i,j] for j in range(B)) == 1)

    for j in range(B):
        model.addConstr(gp.quicksum(x[i,j] for i in range(tp_group_num)) == L[j])

    model.update()
    model.setParam('TimeLimit', 3600)
    model.optimize()


    if model.status == GRB.OPTIMAL or model.status == GRB.TIME_LIMIT:
        placement = []
        for j in range(B):
            placement.append([])
        for i in range(tp_group_num):
            for j in range(B):
                if int(x[i,j].x) == 1:
                    print(j,i)
                    placement[j].append(i)
        logger.warning("========== gurobi result ==========")
        logger.warning(comm_matrix.cross_tracffic(tp_group_num, B, EP, placement, model_name))
        return placement
    else:
        logger.error(f"Gurobi failed with status {model.status}")
        return None
    
