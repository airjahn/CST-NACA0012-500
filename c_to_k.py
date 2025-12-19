# coord_to_kulfan.py (Python 3 compatible)
__author__ = 'ryanbarr'

import numpy as np
import matplotlib.pylab as plt
from k_to_c import CST_shape
from pyoptsparse import Optimization, SLSQP
import os, sys, time

# --- SETUP ---
# 将这里的文件名改为您要分析的翼型文件，例如 'naca0012.dat'
file_name = 'DU21_A17.pfl' 
# --- END SETUP ---

airfoil_coord_file = open(file_name, "r")

# Read the header
header = airfoil_coord_file.readline().replace("\n"," ").replace("\t"," ").split()
header2 = airfoil_coord_file.readline().replace("\n"," ").replace("\t"," ").split()

# Read the body
body = airfoil_coord_file.read().replace("\n"," ").replace("\t"," ").split()
airfoil_coord_file.close() # Close after reading

# Ensure body has an even number of elements
if len(body) % 2 != 0:
    body = body[:-1]

points = len(body)//2
x1 = np.zeros(points)
y1 = np.zeros(points)

# Re-open to read coordinates line-by-line
airfoil_coord_file = open(file_name, "r")
header = airfoil_coord_file.readline() # Skip headers
header2 = airfoil_coord_file.readline()
for i in range(points):
    try:
        coordinate_point = airfoil_coord_file.readline().replace("\n"," ").replace("\t"," ").split()
        x1[i] = float(coordinate_point[0])
        y1[i] = float(coordinate_point[1])
    except (ValueError, IndexError):
        print(f"Warning: Could not read line {i+3}. Skipping.")
        # Reduce point count if a line fails to read properly
        points = i
        x1 = x1[:points]
        y1 = y1[:points]
        break
airfoil_coord_file.close()

global airfoil_CST
dz = 0
N = points

# def objfunc(x_dict):
#     # Read variables from the dictionary passed by pyOptSparse
#     wl = [x_dict['x1'], x_dict['x2'], x_dict['x3'], x_dict['x4']]
#     wu = [x_dict['x5'], x_dict['x6'], x_dict['x7'], x_dict['x8']]

#     global airfoil_CST
#     airfoil_CST = CST_shape(wl, wu, dz, N)
#     coordinates = airfoil_CST.inv_airfoil_coor(x1)
#     y2 = coordinates[1] # Only need the y-coordinates for comparison

#     # Calculate objective function (sum of squared errors)
#     f = np.sum((y1 - y2)**2)

#     # No constraints in this problem
#     g = {}

#     fail = 0
#     return f, g, fail
def objfunc(x_dict):
    # 读取优化变量
    wl = [x_dict['x1'], x_dict['x2'], x_dict['x3'], x_dict['x4']]
    wu = [x_dict['x5'], x_dict['x6'], x_dict['x7'], x_dict['x8']]

    global airfoil_CST
    airfoil_CST = CST_shape(wl, wu, dz, N)
    coordinates = airfoil_CST.inv_airfoil_coor(x1)
    y2 = coordinates[1]

    # 目标函数：平方误差和
    f = float(np.sum((y1 - y2)**2))

    # pyOptSparse 需要一个“funcs”字典，键名必须和 addObj/addCon 中注册的名字一致
    funcs = {'f': f}

    # 无约束就不要返回约束字典了，直接返回 funcs 与 fail
    fail = False
    return funcs, fail

# =============================================================================
# Optimization Problem Setup
# =============================================================================
opt_prob = Optimization('CST Parameterization', objfunc)
opt_prob.addVar('x1','c', lower=-2.0,upper=2.0, value=-1.0)
opt_prob.addVar('x2','c', lower=-2.0,upper=2.0, value=-1.0)
opt_prob.addVar('x3','c', lower=-2.0,upper=2.0, value=-1.0)
opt_prob.addVar('x4','c', lower=-2.0,upper=2.0, value=-1.0)
opt_prob.addVar('x5','c', lower=-2.0, upper=2.0, value=1.0)
opt_prob.addVar('x6','c', lower=-2.0, upper=2.0, value=1.0)
opt_prob.addVar('x7','c', lower=-2.0, upper=2.0, value=1.0)
opt_prob.addVar('x8','c', lower=-2.0, upper=2.0, value=1.0)
opt_prob.addObj('f')
print(opt_prob)

# Instantiate Optimizer (SLSQP) & Solve Problem
slsqp = SLSQP()
slsqp.setOption('IPRINT', 0) # Set to 0 for less verbose output
solution = slsqp(opt_prob, sens='FD')
print(solution)

# Extract the final optimized weights
sol_x = solution.getDVs()
wl_new = [sol_x['x1'], sol_x['x2'], sol_x['x3'], sol_x['x4']]
wu_new = [sol_x['x5'], sol_x['x6'], sol_x['x7'], sol_x['x8']]

def plot():
    if N % 2 == 0:
        z = 0
    else:
        z = 1
    airfoil_CST2 = CST_shape(wl_new, wu_new, dz, N+z)
    coordinates = airfoil_CST2.airfoil_coor()
    x_coor = coordinates[0]
    y_coor = coordinates[1]
    
    fig, ax = plt.subplots()
    ax.plot(x_coor, y_coor, 'g-', label='CST Fit')
    ax.plot(x1, y1, 'bo', markersize=2, label='Original Data')
    legend = ax.legend(loc='lower center', frameon=False)
    plt.xlabel('x/c')
    plt.ylabel('y/c')
    plt.ylim(ymin=-0.5, ymax=0.5)
    plt.axis('equal')
    ax.spines['right'].set_visible(False)
    ax.spines['top'].set_visible(False)
    ax.yaxis.set_ticks_position('left')
    ax.xaxis.set_ticks_position('bottom')
    plt.title(f"CST Fit for {file_name}")
    plt.show()
    

# UNCOMMENT TO PLOT
plot()
# 原始坐标：连成曲线并在尾缘闭合
x1c = np.r_[x1, x1[0]]
y1c = np.r_[y1, y1[0]]
plt.plot(x1c, y1c, '-', linewidth=1.5, label='Original Data')  # 不再用散点

# 若希望CST拟合也更“顺滑”，可以在更密的x上评估
x_dense = np.linspace(x1.min(), x1.max(), 1000)
y2_dense = airfoil_CST.inv_airfoil_coor(x_dense)[1]
plt.plot(x_dense, y2_dense, '-', linewidth=2, label='CST Fit')

# plt.gca().set_aspect('equal', adjustable='box')
plt.legend()
plt.show()
print('wl = ' + str(wl_new))
print('wu = ' + str(wu_new))