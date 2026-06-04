"""
弹簧振子模型仿真
方程：m * x'' + c * x' + k * x = F(t)
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from scipy.integrate import solve_ivp

# ── 参数设置 ──────────────────────────────────────────────
m = 1.0       # 质量 (kg)
k = 10.0      # 弹簧刚度 (N/m)
c = 0.5       # 阻尼系数 (N·s/m)
F0 = 2.0      # 外力幅值 (N)
omega_f = 3.0 # 外力角频率 (rad/s)

x0 = 1.0      # 初始位移 (m)
v0 = 0.0      # 初始速度 (m/s)

t_start = 0.0
t_end = 20.0
dt = 0.01

# ── 固有频率 ──────────────────────────────────────────────
omega_n = np.sqrt(k / m)          # 固有角频率
zeta = c / (2 * np.sqrt(m * k))   # 阻尼比

print(f"固有角频率 ω_n = {omega_n:.3f} rad/s")
print(f"固有频率   f_n = {omega_n/(2*np.pi):.3f} Hz")
print(f"阻尼比     ζ   = {zeta:.3f}", end="  →  ")
if zeta < 1:
    print("欠阻尼")
elif zeta == 1:
    print("临界阻尼")
else:
    print("过阻尼")

# ── 运动方程（状态空间）─────────────────────────────────────
def ode(t, y):
    x, v = y
    F = F0 * np.sin(omega_f * t)   # 简谐外力
    a = (F - c * v - k * x) / m
    return [v, a]

# ── 数值求解 ──────────────────────────────────────────────
t_eval = np.arange(t_start, t_end, dt)
sol = solve_ivp(ode, [t_start, t_end], [x0, v0],
                method='RK45', t_eval=t_eval, rtol=1e-8)

t = sol.t
x = sol.y[0]
v = sol.y[1]
a = np.array([(F0 * np.sin(omega_f * ti) - c * vi - k * xi) / m
              for ti, xi, vi in zip(t, x, v)])

# ── 绘图 ──────────────────────────────────────────────────
fig = plt.figure(figsize=(14, 10))
fig.suptitle("弹簧振子模型仿真", fontsize=16, fontweight='bold')

# 位移-时间
ax1 = fig.add_subplot(3, 2, 1)
ax1.plot(t, x, 'b-', linewidth=1.2)
ax1.axhline(0, color='k', linewidth=0.5)
ax1.set_xlabel("时间 (s)")
ax1.set_ylabel("位移 x (m)")
ax1.set_title("位移-时间曲线")
ax1.grid(True, alpha=0.3)

# 速度-时间
ax2 = fig.add_subplot(3, 2, 2)
ax2.plot(t, v, 'g-', linewidth=1.2)
ax2.axhline(0, color='k', linewidth=0.5)
ax2.set_xlabel("时间 (s)")
ax2.set_ylabel("速度 v (m/s)")
ax2.set_title("速度-时间曲线")
ax2.grid(True, alpha=0.3)

# 加速度-时间
ax3 = fig.add_subplot(3, 2, 3)
ax3.plot(t, a, 'r-', linewidth=1.2)
ax3.axhline(0, color='k', linewidth=0.5)
ax3.set_xlabel("时间 (s)")
ax3.set_ylabel("加速度 a (m/s²)")
ax3.set_title("加速度-时间曲线")
ax3.grid(True, alpha=0.3)

# 相平面（x-v）
ax4 = fig.add_subplot(3, 2, 4)
ax4.plot(x, v, 'm-', linewidth=1.0, alpha=0.8)
ax4.plot(x[0], v[0], 'go', markersize=8, label='起点')
ax4.plot(x[-1], v[-1], 'rs', markersize=8, label='终点')
ax4.set_xlabel("位移 x (m)")
ax4.set_ylabel("速度 v (m/s)")
ax4.set_title("相平面轨迹")
ax4.legend()
ax4.grid(True, alpha=0.3)

# 能量
E_kinetic = 0.5 * m * v**2
E_potential = 0.5 * k * x**2
E_total = E_kinetic + E_potential
ax5 = fig.add_subplot(3, 2, 5)
ax5.plot(t, E_kinetic, 'b-', label='动能', linewidth=1.0)
ax5.plot(t, E_potential, 'r-', label='势能', linewidth=1.0)
ax5.plot(t, E_total, 'k--', label='总机械能', linewidth=1.2)
ax5.set_xlabel("时间 (s)")
ax5.set_ylabel("能量 (J)")
ax5.set_title("能量变化")
ax5.legend()
ax5.grid(True, alpha=0.3)

# 频率响应（扫频幅值）
ax6 = fig.add_subplot(3, 2, 6)
omega_range = np.linspace(0.1, 3 * omega_n, 500)
H = F0 / np.sqrt((k - m * omega_range**2)**2 + (c * omega_range)**2)
ax6.plot(omega_range, H, 'darkorange', linewidth=1.5)
ax6.axvline(omega_n, color='r', linestyle='--', label=f'ω_n={omega_n:.2f}')
ax6.axvline(omega_f, color='b', linestyle='--', label=f'ω_f={omega_f:.2f}')
ax6.set_xlabel("激励角频率 (rad/s)")
ax6.set_ylabel("幅值 |X| (m)")
ax6.set_title("频率响应曲线")
ax6.legend()
ax6.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("spring_oscillator_plots.png", dpi=150, bbox_inches='tight')
print("\n图表已保存为 spring_oscillator_plots.png")

# ── 动画 ──────────────────────────────────────────────────
fig2, (ax_anim, ax_trace) = plt.subplots(1, 2, figsize=(12, 5))
fig2.suptitle("弹簧振子动画", fontsize=14, fontweight='bold')

# 动画参数
wall_x = -2.5
spring_len_nat = 2.0       # 弹簧自然长度（画面）
mass_size = 0.3

def spring_points(x_mass, n_coils=12):
    """生成弹簧折线坐标"""
    x_start = wall_x
    x_end = x_mass - mass_size / 2
    length = x_end - x_start
    xs = np.linspace(x_start, x_end, n_coils * 2 + 2)
    ys = np.zeros_like(xs)
    ys[1:-1] = [0.3 * ((-1) ** i) for i in range(len(xs) - 2)]
    return xs, ys

ax_anim.set_xlim(-3, 3)
ax_anim.set_ylim(-1.5, 1.5)
ax_anim.set_aspect('equal')
ax_anim.axvline(wall_x, color='gray', linewidth=4)
ax_anim.axhline(0, color='lightgray', linewidth=0.5, linestyle='--')
ax_anim.set_title("弹簧振子运动")
ax_anim.axis('off')

spring_line, = ax_anim.plot([], [], 'b-', linewidth=2)
mass_patch = plt.Rectangle((0, -mass_size/2), mass_size, mass_size,
                             color='tomato', zorder=5)
ax_anim.add_patch(mass_patch)
time_text = ax_anim.text(-2.4, 1.2, '', fontsize=10)
disp_text = ax_anim.text(-2.4, 1.0, '', fontsize=9, color='navy')

# 实时轨迹
n_trace = 200
trace_line, = ax_trace.plot([], [], 'b-', linewidth=1.0)
ax_trace.set_xlim(t_start, t_end)
ax_trace.set_ylim(x.min() * 1.2, x.max() * 1.2)
ax_trace.set_xlabel("时间 (s)")
ax_trace.set_ylabel("位移 (m)")
ax_trace.set_title("实时位移")
ax_trace.axhline(0, color='k', linewidth=0.5)
ax_trace.grid(True, alpha=0.3)
current_dot, = ax_trace.plot([], [], 'ro', markersize=6)

skip = 3  # 每隔 skip 帧取一帧，加快动画

def init():
    spring_line.set_data([], [])
    trace_line.set_data([], [])
    current_dot.set_data([], [])
    return spring_line, mass_patch, trace_line, current_dot, time_text, disp_text

def update(frame):
    i = frame * skip
    xi = x[i]
    ti = t[i]

    sx, sy = spring_points(xi)
    spring_line.set_data(sx, sy)
    mass_patch.set_x(xi - mass_size / 2)

    i0 = max(0, i - n_trace)
    trace_line.set_data(t[i0:i+1], x[i0:i+1])
    current_dot.set_data([ti], [xi])

    time_text.set_text(f"t = {ti:.2f} s")
    disp_text.set_text(f"x = {xi:.3f} m")
    return spring_line, mass_patch, trace_line, current_dot, time_text, disp_text

n_frames = len(t) // skip
ani = animation.FuncAnimation(fig2, update, frames=n_frames,
                               init_func=init, interval=20, blit=True)

ani.save("spring_oscillator_anim.gif", writer='pillow', fps=30)
print("动画已保存为 spring_oscillator_anim.gif")

plt.show()
print("完成！")
