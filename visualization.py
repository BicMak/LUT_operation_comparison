import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# 한글 폰트 설정
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.unicode_minus'] = False

# 데이터
data = {
    'size': [10, 10, 10, 10, 10, 
             100, 100, 100, 100, 100,
             1000, 1000, 1000, 1000, 1000,
             5000, 5000, 5000, 5000, 5000,
             10000, 10000, 10000, 10000, 10000],
    'elements': [10, 100, 1000, 5000, 10000] * 5,
    'lut_time': [0.000085, 0.000019, 0.000014, 0.000013, 0.000013,
                 0.000108, 0.000092, 0.000076, 0.000082, 0.000071,
                 0.009826, 0.008014, 0.005853, 0.005258, 0.004449,
                 0.166371, 0.237333, 0.274309, 0.236069, 0.241211,
                 1.067737, 0.950961, 0.907015, 0.936496, 1.016744],
    'lut_interp_time': [0.000021, 0.000011, 0.000010, 0.000011, 0.000014,
                        0.000241, 0.000483, 0.000638, 0.000761, 0.000855,
                        0.020046, 0.041251, 0.062631, 0.074922, 0.083758,
                        0.449009, 0.998708, 1.427083, 1.738811, 1.985871,
                        2.238930, 3.898659, 3.651446, 7.852397, 8.434077],
    'exp_time': [0.000004, 0.000002, 0.000002, 0.000002, 0.000002,
                 0.000035, 0.000041, 0.000035, 0.000035, 0.000036,
                 0.004142, 0.003277, 0.003267, 0.003301, 0.002951,
                 0.096369, 0.090073, 0.182962, 0.091436, 0.093767,
                 0.509207, 0.377267, 0.402471, 0.402074, 0.370272],
    'loss_lut': [3583.614643, 412.256119, 46.799763, 4.360539, 3.699586,
                 2798.591033, 395.956657, 39.349782, 8.058062, 3.995310,
                 2843.133320, 396.234379, 40.177428, 8.073118, 4.029767,
                 2829.956434, 395.022211, 40.148021, 8.038388, 4.016674,
                 2833.069578, 395.452007, 40.152307, 8.041571, 4.019535],
    'loss_interp': [1302.256601, 14.504094, 0.173780, 0.003551, 0.001573,
                    1246.447946, 12.904951, 0.128579, 0.005120, 0.001311,
                    1243.918960, 13.011206, 0.127309, 0.005099, 0.001276,
                    1242.027361, 12.934093, 0.127415, 0.005086, 0.001270,
                    1242.045064, 12.943828, 0.127414, 0.005090, 0.001272]
}

df = pd.DataFrame(data)

# 그래프 생성 (3x2 레이아웃)
fig = plt.figure(figsize=(20, 15))
gs = fig.add_gridspec(3, 2, hspace=0.35, wspace=0.3)

fig.suptitle('Exponential Function Approximation Performance Analysis', 
             fontsize=22, fontweight='bold', y=0.995)

sizes = [10, 100, 1000, 5000, 10000]
colors = plt.cm.viridis(np.linspace(0, 0.9, len(sizes)))

# 1. LUT Accuracy
ax1 = fig.add_subplot(gs[0, 0])
for i, size in enumerate(sizes):
    subset = df[df['size'] == size]
    ax1.plot(subset['elements'], subset['loss_lut'], marker='o', 
             label=f'{size}x{size}', linewidth=3, color=colors[i], 
             markersize=10)
ax1.set_xlabel('Table Elements', fontsize=14, fontweight='bold')
ax1.set_ylabel('RMSE Loss', fontsize=14, fontweight='bold')
ax1.set_title('(1) LUT Accuracy', fontsize=16, fontweight='bold')
ax1.set_xscale('log')
ax1.set_yscale('log')
ax1.legend(title='Array Size', fontsize=11, title_fontsize=12)
ax1.grid(True, alpha=0.3, linestyle='--', linewidth=1.5)

# 2. LUT+Interpolation Accuracy
ax2 = fig.add_subplot(gs[0, 1])
for i, size in enumerate(sizes):
    subset = df[df['size'] == size]
    ax2.plot(subset['elements'], subset['loss_interp'], marker='s', 
             label=f'{size}x{size}', linewidth=3, color=colors[i], 
             markersize=10)
ax2.set_xlabel('Table Elements', fontsize=14, fontweight='bold')
ax2.set_ylabel('RMSE Loss', fontsize=14, fontweight='bold')
ax2.set_title('(2) LUT+Interpolation Accuracy', fontsize=16, fontweight='bold')
ax2.set_xscale('log')
ax2.set_yscale('log')
ax2.legend(title='Array Size', fontsize=11, title_fontsize=12)
ax2.grid(True, alpha=0.3, linestyle='--', linewidth=1.5)

# 3. Time Comparison (모든 사이즈)
ax3 = fig.add_subplot(gs[1, 0])
for i, size in enumerate(sizes):
    subset = df[df['size'] == size]
    ax3.plot(subset['elements'], subset['lut_time'], marker='o', 
             color=colors[i], linewidth=2.5, markersize=8, label=f'{size}x{size}')
    ax3.plot(subset['elements'], subset['lut_interp_time'], marker='s', 
             color=colors[i], linewidth=2.5, markersize=8, linestyle='--', alpha=0.7)
    ax3.plot(subset['elements'], subset['exp_time'], marker='^', 
             color=colors[i], linewidth=2.5, markersize=8, linestyle=':', alpha=0.7)

# 범례용 더미 라인 추가 (방법 구분용)
from matplotlib.lines import Line2D
legend_elements = [
    Line2D([0], [0], color='gray', linewidth=2.5, linestyle='-', label='LUT'),
    Line2D([0], [0], color='gray', linewidth=2.5, linestyle='--', label='LUT+Interp'),
    Line2D([0], [0], color='gray', linewidth=2.5, linestyle=':', label='Native EXP')
]

ax3.set_xlabel('Table Elements', fontsize=14, fontweight='bold')
ax3.set_ylabel('Time (seconds)', fontsize=14, fontweight='bold')
ax3.set_title('(3) Computation Time Comparison', fontsize=16, fontweight='bold')
ax3.set_xscale('log')
ax3.set_yscale('log')

# 범례 2개 만들기: 사이즈용 + 방법용
legend1 = ax3.legend(handles=[Line2D([0], [0], color=colors[i], linewidth=2.5, marker='o', 
                                      markersize=8, label=f'{sizes[i]}x{sizes[i]}') 
                              for i in range(len(sizes))],
                     title='Array Size', fontsize=9, title_fontsize=10,
                     loc='upper left', framealpha=0.9)
ax3.add_artist(legend1)  # 첫 번째 범례 고정

ax3.legend(handles=legend_elements, title='Method', fontsize=10, 
           title_fontsize=10, loc='lower right', framealpha=0.9)
ax3.grid(True, alpha=0.3, linestyle='--', linewidth=1.5)

# 4. Speedup Factor (EXP 대비)
ax4 = fig.add_subplot(gs[1, 1])
df_clean = df.copy()
df_clean['lut_speedup'] = df_clean['exp_time'] / df_clean['lut_time']
df_clean['interp_speedup'] = df_clean['exp_time'] / df_clean['lut_interp_time']

for i, size in enumerate(sizes):
    subset = df_clean[df_clean['size'] == size]
    ax4.plot(subset['elements'], subset['lut_speedup'], marker='o', 
             linewidth=3, color=colors[i], markersize=10)
    ax4.plot(subset['elements'], subset['interp_speedup'], marker='s', 
             linewidth=2.5, color=colors[i], markersize=8, linestyle='--', alpha=0.7)

ax4.set_xlabel('Table Elements', fontsize=14, fontweight='bold')
ax4.set_ylabel('Speedup (EXP / Method)', fontsize=14, fontweight='bold')
ax4.set_title('(4) Speed Advantage of Native EXP', fontsize=16, fontweight='bold')
ax4.set_xscale('log')
ax4.set_yscale('log')
ax4.axhline(y=1, color='red', linestyle='-.', alpha=0.8, linewidth=3, label='EXP Baseline')

# 범례 위치 조정 - 2개로 분리
legend_elements_method = [
    Line2D([0], [0], color='gray', linewidth=2.5, linestyle='-', marker='o', 
           markersize=8, label='LUT'),
    Line2D([0], [0], color='gray', linewidth=2.5, linestyle='--', marker='s', 
           markersize=8, label='LUT+Interp'),
    Line2D([0], [0], color='red', linewidth=3, linestyle='-.', label='EXP Baseline')
]

legend1 = ax4.legend(handles=[Line2D([0], [0], color=colors[i], linewidth=2.5, 
                                      marker='o', markersize=8, label=f'{sizes[i]}x{sizes[i]}') 
                              for i in range(len(sizes))],
                     title='Array Size', fontsize=9, title_fontsize=10,
                     loc='upper right', framealpha=0.9)
ax4.add_artist(legend1)

ax4.legend(handles=legend_elements_method, title='Method', fontsize=10, 
           title_fontsize=10, loc='lower left', framealpha=0.9)
ax4.grid(True, alpha=0.3, linestyle='--', linewidth=1.5)
# 5. Accuracy Improvement (LUT 대비 Interp가 얼마나 나은지)
ax5 = fig.add_subplot(gs[2, 0])
df_clean['accuracy_gain'] = df_clean['loss_lut'] / df_clean['loss_interp']
for i, size in enumerate(sizes):
    subset = df_clean[df_clean['size'] == size]
    ax5.plot(subset['elements'], subset['accuracy_gain'], marker='D', 
             label=f'{size}x{size}', linewidth=3, color=colors[i], markersize=10)
ax5.set_xlabel('Table Elements', fontsize=14, fontweight='bold')
ax5.set_ylabel('Accuracy Improvement Factor', fontsize=14, fontweight='bold')
ax5.set_title('(5) Interpolation Benefit (LUT_loss / Interp_loss)', 
              fontsize=16, fontweight='bold')
ax5.set_xscale('log')
ax5.set_yscale('log')
ax5.legend(title='Array Size', fontsize=11, title_fontsize=12)
ax5.grid(True, alpha=0.3, linestyle='--', linewidth=1.5)

# 6. Accuracy-Speed Trade-off (Scatter)
ax6 = fig.add_subplot(gs[2, 1])
# LUT
scatter1 = ax6.scatter(df['loss_lut'], df['lut_time']/df['exp_time'], 
                       c=df['elements'], s=df['size']/30, 
                       alpha=0.7, cmap='Reds', edgecolors='darkred', 
                       linewidth=1.5, marker='o', label='LUT')
# LUT+Interp
scatter2 = ax6.scatter(df['loss_interp'], df['lut_interp_time']/df['exp_time'], 
                       c=df['elements'], s=df['size']/30, 
                       alpha=0.7, cmap='Blues', edgecolors='darkblue', 
                       linewidth=1.5, marker='s', label='LUT+Interp')
# EXP (ideal point)
ax6.scatter(0.0, 1.0, s=500, c='lime', 
            edgecolors='darkgreen', linewidth=4, marker='*', 
            label='Native EXP (ideal)', zorder=10)
ax6.set_xlabel('RMSE Loss (Lower = Better)', fontsize=14, fontweight='bold')
ax6.set_ylabel('Slowdown vs EXP', fontsize=14, fontweight='bold')
ax6.set_title('(6) Accuracy vs Speed Trade-off', fontsize=16, fontweight='bold')
ax6.set_xscale('log')
ax6.set_yscale('log')
ax6.axhline(y=1, color='green', linestyle='-.', alpha=0.5, linewidth=2)
cbar = plt.colorbar(scatter1, ax=ax6)
cbar.set_label('Table Elements', fontsize=12, fontweight='bold')
ax6.legend(fontsize=12, loc='upper right')
ax6.grid(True, alpha=0.3, linestyle='--', linewidth=1.5)

# 저장
output_path = './exp_approximation_final.png'
plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
print(f"✓ 그래프 저장 완료: {output_path}")

# 통계 출력
print("\n" + "="*80)
print(" PERFORMANCE ANALYSIS SUMMARY ".center(80, "="))
print("="*80)

print(f"\n{'[ACCURACY]':-^80}")
for elem in [10, 1000, 10000]:
    avg_lut = df[df['elements']==elem]['loss_lut'].mean()
    avg_interp = df[df['elements']==elem]['loss_interp'].mean()
    print(f"\nTable Elements = {elem}:")
    print(f"  LUT:             {avg_lut:>15.4f}")
    print(f"  LUT+Interp:      {avg_interp:>15.4f}  ({avg_lut/avg_interp:.1f}x better)")

print(f"\n{'[SPEED - 10000x10000]':-^80}")
subset = df[df['size']==10000]
for method, time_col in [('Native EXP', 'exp_time'), ('LUT', 'lut_time'), ('LUT+Interp', 'lut_interp_time')]:
    avg_time = subset[time_col].mean()
    ratio = avg_time / subset['exp_time'].mean()
    print(f"  {method:15s} {avg_time:>10.4f}s  ({ratio:>5.2f}x)")

print(f"\n{'[RECOMMENDATION]':-^80}")
print("\n  → For ACCURACY:  Use LUT+Interpolation with 5000+ elements")
print("  → For SPEED:     Use Native EXP (2~20x faster)")
print("  → CONCLUSION:    Native EXP dominates both accuracy AND speed")
print("\n" + "="*80)

plt.show()