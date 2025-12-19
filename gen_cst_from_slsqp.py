# gen_cst_from_slsqp.py
import os, re, argparse, shutil
import numpy as np
import matplotlib.pyplot as plt
from math import factorial

# 兼容你的模块名
from k_to_c import CST_shape
from pyoptsparse import Optimization, SLSQP

# ------------- 放到文件顶部：新增严格的 TE->LE->TE 重排 ----------------
def enforce_te_le_te(x, y):
    """将任意顺序的坐标稳健整理为 TE->LE->TE，并避免 TE->LE 半圈过短。"""
    import numpy as np
    n = len(x)
    x = np.asarray(x, float); y = np.asarray(y, float)

    # 1) 先找 LE（x 最小）
    le = int(np.argmin(x))
    xmax = x.max()

    # 2) TE 候选 = x≈xmax 的所有索引，从中选一个“绕圈距离”离 LE 最远的 TE
    te_cands = np.flatnonzero(np.isclose(x, xmax, rtol=0, atol=1e-12))
    if te_cands.size == 0:
        te_cands = np.array([int(np.argmax(x))])
    circ = lambda i, j: min(abs(i - j), n - abs(i - j))
    te = max(te_cands, key=lambda i: circ(i, le))

    # 3) 旋到 TE 为起点
    x2 = np.roll(x, -te); y2 = np.roll(y, -te)
    le2 = int(np.argmin(x2))

    # 4) 检查 TE->LE 是否“先降后升”。如不是，整体反向后再对齐“最远 TE”
    if not np.all(np.diff(x2[:le2+1]) < -1e-10):
        x2 = x2[::-1]; y2 = y2[::-1]
        # 反向后重新选 “最远 TE”
        te_cands = np.flatnonzero(np.isclose(x2, x2.max(), rtol=0, atol=1e-12))
        if te_cands.size == 0:
            te_cands = np.array([int(np.argmax(x2))])
        le = int(np.argmin(x2))
        te = max(te_cands, key=lambda i: circ(i, le))
        x2 = np.roll(x2, -te); y2 = np.roll(y2, -te)
        le2 = int(np.argmin(x2))

    # 5) 去掉首尾重复点（常见于 TE/LE 重复）
    if np.isclose(x2[0], x2[-1]) and np.isclose(y2[0], y2[-1]):
        x2 = x2[:-1]; y2 = y2[:-1]
        le2 = int(np.argmin(x2))

    # 6) 诊断
    if le2 <= max(3, int(0.25*len(x2))):
        print(f"[warn] TE->LE 点数偏少（le_idx={le2}, n={len(x2)}）")
    print(f"[order] n={len(x2)}, TE idx=0, LE idx={le2}, "
          f"x[:3]={x2[:3]}, x[-3:]={x2[-3:]}")
    return x2, y2, le2
# -------------------------------------------------------------------------
def _bernstein_matrix(x, n):
    j = np.arange(n+1)
    K = np.array([factorial(n)//(factorial(i)*factorial(n-i)) for i in j], float)
    # 形函数基：B_{j,n}(x) = C(n,j) x^j (1-x)^{n-j}
    Phi = np.vstack([K[i] * (x**i) * ((1-x)**(n-i)) for i in j]).T
    return Phi  # shape (m, n+1)

def fit_cst_ls(x_te_le_te, y_te_le_te, order=6, dz=0.0, symmetric=True):
    N1, N2 = 0.5, 1.0
    le = int(np.argmin(x_te_le_te))
    xl = x_te_le_te[:le+1]  # 下表面: TE->LE
    xu = x_te_le_te[le:]    # 上表面: LE->TE
    yl = y_te_le_te[:le+1]
    yu = y_te_le_te[le:]

    eps = 1e-8
    Cl = np.maximum(xl**N1 * (1-xl)**N2, eps)
    Cu = np.maximum(xu**N1 * (1-xu)**N2, eps)

    Al = _bernstein_matrix(xl, order-1)
    Au = _bernstein_matrix(xu, order-1)

    bl = (yl - xl*0.0*dz)/Cl
    bu = (yu - xu*0.0*dz)/Cu

    # 单侧最小二乘
    wl_ls, *_ = np.linalg.lstsq(Al, bl, rcond=None)
    wu_ls, *_ = np.linalg.lstsq(Au, bu, rcond=None)

    if symmetric:
        # 强制对称：以“上表面”为准，wl = -wu
        wu = wu_ls
        wl = -wu
    else:
        wl, wu = wl_ls, wu_ls
    return wl.astype(float), wu.astype(float)
def robust_read_xy(path):
    """尽量不动原始顺序地读取 (x,y)。忽略非数字行。"""
    xs, ys = [], []
    with open(path, 'r', encoding='utf-8', errors='ignore') as f:
        for line in f:
            nums = re.findall(r'[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?', line)
            if len(nums) >= 2:
                xs.append(float(nums[0])); ys.append(float(nums[1]))
    x = np.asarray(xs, float); y = np.asarray(ys, float)
    m = np.isfinite(x) & np.isfinite(y)
    x, y = x[m], y[m]
    if len(x) < 10:
        raise ValueError("读取点太少，检查 .dat 是否为两列数字坐标。")
    return x, y
# -------------------------------------------------------------------------
# def fit_cst_with_slsqp(x1, y1, order=8, dz=0.0):
#     """完全沿用你当前的 SLSQP 拟合流程，返回 wl, wu。"""
#     N = len(x1)
#     names_l = [f'wl{i}' for i in range(order)]
#     names_u = [f'wu{i}' for i in range(order)]

#     def objfunc(dv):
#         wl = [dv[n] for n in names_l]
#         wu = [dv[n] for n in names_u]
#         airfoil = CST_shape(wl, wu, dz, N)
#         y2 = airfoil.inv_airfoil_coor(x1)[1]
#         f = float(np.sum((y1 - y2)**2))
#         return {'f': f}, False

#     opt = Optimization('CST Parameterization', objfunc)
#     # 初值与你现在的一致（下 -1，上 +1），保持可比性
#     for n in names_l: opt.addVar(n, 'c', lower=-2.0, upper=2.0, value=-1)
#     for n in names_u: opt.addVar(n, 'c', lower=-2.0, upper=2.0, value= 1)
#     opt.addObj('f')

#     slsqp = SLSQP(); slsqp.setOption('IPRINT', 0)
#     sol = slsqp(opt, sens='FD')
#     dvs = sol.getDVs()
#     wl = np.array([dvs[n] for n in names_l], float)
#     wu = np.array([dvs[n] for n in names_u], float)
#     return wl, wu
def fit_cst_with_slsqp(x1, y1, order=8, dz=0.0):
    """
    使用对称性约束来拟合翼型 (专门针对NACA0012这类对称翼型)
    """
    N = len(x1)
    # 只定义上表面的变量名
    names_u = [f'wu{i}' for i in range(order)]

    def objfunc(dv):
        # 1. 从优化器获取上表面权重
        wu = [dv[n] for n in names_u]
        # 2. 强制施加对称性约束
        wl = [-w for w in wu]
        
        airfoil = CST_shape(wl, wu, dz, N)
        y2 = airfoil.inv_airfoil_coor(x1)[1]
        
        f = float(np.sum((y1 - y2)**2))
        return {'f': f}, False

    opt = Optimization('CST Parameterization', objfunc)
    
    # 只需要为上表面权重添加变量和初始值
    # 使用更合理的 0.1 作为初始值
    for n in names_u: opt.addVar(n, 'c', lower=-2.0, upper=2.0, value= 0.1)
    opt.addObj('f')

    slsqp = SLSQP(); slsqp.setOption('IPRINT', 0)
    sol = slsqp(opt, sens='FD')
    dvs = sol.getDVs()
    
    # 从优化结果中重建上下表面权重
    wu_final = np.array([dvs[n] for n in names_u], float)
    wl_final = -wu_final # 再次施加对称性
    
    return wl_final, wu_final
    
def save_dat(path, x, y, title):
    with open(path, 'w') as f:
        f.write(title + "\n")
        for xi, yi in zip(x, y):
            f.write(f"{xi:.8f} {yi:.8f}\n")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dat',  default='uiuc/n0012.dat')
    ap.add_argument('--order', type=int, default=8, help='CST 权重个数（默认 4）')
    ap.add_argument('--n', type=int, default=499, help='扰动样本数（默认 499）')
    ap.add_argument('--amp', type=float, default=0.15, help='相对扰动幅度 ±（默认 0.15）')
    ap.add_argument('--dz', type=float, default=0.0, help='尾缘厚度（默认 0）')
    ap.add_argument('--seed', type=int, default=2025)
    ap.add_argument('--sym', action='store_true', help='对称扰动：下表面权重始终等于上表面权重的相反数')
    args = ap.parse_args()

    # # 1) 读取原始坐标（保持你的顺序，不做 TE/LE 重排）
    # x1, y1 = robust_read_xy(args.dat)
    # print(f"[read] n={len(x1)}, y-range=[{y1.min():.4g},{y1.max():.4g}]")
    # 1) 读取
    x_raw, y_raw = robust_read_xy(args.dat)
    # 2) 重排为 TE->LE->TE
    x1, y1, le_idx = enforce_te_le_te(x_raw, y_raw)

    # # 3) 用你现有的 SLSQP + inv_airfoil_coor 拟合（保持不变，但传 x1,y1）
    wl_base, wu_base = fit_cst_with_slsqp(x1, y1, order=args.order, dz=args.dz)
    print("[fit] wl_base =", np.round(wl_base, 6))
    print("[fit] wu_base =", np.round(wu_base, 6))

    
    # 2) 用你当前的 LS + CST_shape 做一次拟合，拿到基准权重
    # wl_base, wu_base = fit_cst_ls(x1, y1, order=args.order, dz=args.dz, symmetric=True)
    # print("[fit-LS] wl_base =", np.round(wl_base, 5))
    # print("[fit-LS] wu_base =", np.round(wu_base, 5))

    # 3) 以基准为中心做扰动，并批量导出
    outdir = "naca12_cst_slsqp"
    os.makedirs(outdir, exist_ok=True)


    # 扰动尺度：相对加性（即使某权重为 0 也能动）
    rng = np.random.default_rng(args.seed)
    scale_wl = np.maximum(np.abs(wl_base), 0.5)   # 下限从 0.05 提到 0.15
    scale_wu = np.maximum(np.abs(wu_base), 0.5)

    # 建议命令行用更高阶和更大幅度（例如 --order 6 --amp 0.6）
    wl = wl_base + rng.uniform(-args.amp, args.amp, size=wl_base.shape) * scale_wl
    wu = wu_base + rng.uniform(-args.amp, args.amp, size=wu_base.shape) * scale_wu

    # rng = np.random.default_rng(args.seed)
    # # 加性相对扰动：即使基准为 0 也能动起来
    # scale_wl = np.maximum(np.abs(wl_base), 0.05)
    # scale_wu = np.maximum(np.abs(wu_base), 0.05)

    # 基准 CST 曲线（用 airfoil_coor 保证 TE->LE->TE 顺序）
    base_airfoil = CST_shape(wl_base.tolist(), wu_base.tolist(), args.dz, max(len(x1), 801))
    xb, yb = base_airfoil.airfoil_coor()
    save_dat(os.path.join(outdir, f"base_order{args.order:02d}.dat"), xb, yb, "CST base (from SLSQP fit)")

    # 同时保存原始曲线（便于你对照）
    save_dat(os.path.join(outdir, "orig.dat"), x1, y1, "original (as-read)")

    # 权重记录
    with open(os.path.join(outdir, 'weights.csv'), 'w') as f:
        f.write('id,' + ','.join([f'wl{i}' for i in range(args.order)]) + ',' +
                ','.join([f'wu{i}' for i in range(args.order)]) + '\n')
        f.write('base,' + ','.join(map(str, wl_base)) + ',' + ','.join(map(str, wu_base)) + '\n')

    curves = [(xb, yb)]
    for k in range(1, args.n + 1):
        if args.sym:
            # 对称扰动：只对上表面采样，再镜像到下表面
            delta = rng.uniform(-args.amp, args.amp, size=wu_base.shape) * scale_wu
            wu = wu_base + delta
            wl = -wu
        else:
            # 非对称扰动：上下表面各自独立采样
            wl = wl_base + rng.uniform(-args.amp, args.amp, size=wl_base.shape) * scale_wl
            wu = wu_base + rng.uniform(-args.amp, args.amp, size=wu_base.shape) * scale_wu

        af = CST_shape(wl.tolist(), wu.tolist(), args.dz, 801)
        xk, yk = af.airfoil_coor()

        save_dat(os.path.join(outdir, f"cst_{k:03d}.dat"), xk, yk, f"CST_{k:03d}")
        with open(os.path.join(outdir, 'weights.csv'), 'a') as f:
            f.write(f'{k:03d},' + ','.join(map(str, wl)) + ',' + ','.join(map(str, wu)) + '\n')

        curves.append((xk, yk))

    # for k in range(1, args.n + 1):
    #     wl = wl_base + rng.uniform(-args.amp, args.amp, size=wl_base.shape) * scale_wl
    #     wu = wu_base + rng.uniform(-args.amp, args.amp, size=wu_base.shape) * scale_wu

    #     af = CST_shape(wl.tolist(), wu.tolist(), args.dz, 801)
    #     xk, yk = af.airfoil_coor()

    #     save_dat(os.path.join(outdir, f"cst_{k:03d}.dat"), xk, yk, f"CST_{k:03d}")
    #     with open(os.path.join(outdir, 'weights.csv'), 'a') as f:
    #         f.write(f'{k:03d},' + ','.join(map(str, wl)) + ',' + ','.join(map(str, wu)) + '\n')

    #     curves.append((xk, yk))

    # 4) 绘图：原始、基准CST、扰动族
    plt.figure(figsize=(7, 4.5))
    # 原始（连线）
    plt.plot(np.r_[x1, x1[0]], np.r_[y1, y1[0]], '-', linewidth=1.0, alpha=0.8, label='Original')
    # 基准CST
    plt.plot(xb, yb, '-', linewidth=2.0, label='CST base')
    # 扰动族
    for i, (xx, yy) in enumerate(curves[1:]):
        plt.plot(xx, yy, '-', linewidth=0.6, alpha=0.25)
    # plt.gca().set_aspect('equal', adjustable='box')
    plt.xlabel('x/c'); plt.ylabel('y/c'); plt.title('NACA0012 CST family (base + perturbations)')
    plt.legend(); plt.tight_layout(); plt.show()

if __name__ == '__main__':
    main()
