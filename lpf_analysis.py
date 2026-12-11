# lpf_analysis.py — 低通滤波器S参数指标复算
import skrf as rf, numpy as np, matplotlib.pyplot as plt

net  = rf.Network('filter.s2p')          # 7阶数据
f    = net.f / 1e9                       # GHz
S11, S21 = net.s[:, 0, 0], net.s[:, 1, 0]
s21_db = 20*np.log10(abs(S21) + 1e-15)
s11_db = 20*np.log10(abs(S11) + 1e-15)
vswr   = (1 + abs(S11)) / (1 - abs(S11))

FC = 1.0                                 # 通带边界(GHz)
PB = f <= FC

def at(fc):                              # 指定频点的S21(dB)
    return s21_db[np.argmin(abs(f - fc))]

i3  = np.where(s21_db < -3)[0]           # -3dB截止频率
fc3 = f[i3[0]] if len(i3) else np.nan

rows = [('通带最大插损(纹波)', f'{s21_db[PB].min():.2f} dB'),
        ('通带最差回波损耗',   f'{s11_db[PB].max():.2f} dB'),
        ('通带最大驻波比',     f'{vswr[PB].max():.2f}'),
        ('-3dB截止频率',       f'{fc3:.3f} GHz'),
        ('1.5GHz带外抑制',     f'{at(1.5):.1f} dB'),
        ('2.0GHz带外抑制',     f'{at(2.0):.1f} dB')]

with open('indicators.csv', 'w', encoding='utf-8-sig') as fo:
    fo.write('指标,数值\n')
    for k, v in rows: fo.write(f'{k},{v}\n')

print('===== 指标复算结果 =====')
for k, v in rows: print(f'{k:<12s} {v}')

fig, ax = plt.subplots(figsize=(7, 4.5))
ax.plot(f, s21_db, label='S21 (N=7)')
ax.plot(f, s11_db, label='S11 (N=7)')
try:                                     # 有3阶数据则叠加对比
    n3 = rf.Network('filter3.s2p')
    ax.plot(n3.f/1e9, 20*np.log10(abs(n3.s[:,1,0])+1e-15), '--', label='S21 (N=3)')
except Exception:
    pass
ax.axvline(FC, ls=':', c='gray'); ax.axhline(-3, ls=':', c='gray')
ax.set_xlabel('Freq (GHz)'); ax.set_ylabel('dB')
ax.set_title('Chebyshev LPF  fc=1GHz  ripple=0.5dB')
ax.grid(alpha=0.4); ax.legend()
plt.tight_layout()
plt.savefig('filter_results.png', dpi=150)
plt.show()