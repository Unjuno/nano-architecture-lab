"""Plot the numerical direction errors in experiment 205."""
import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def values():
    with (ROOT / 'overwrite_stability.csv').open() as source:
        table = {(r['scope'], r['metric']): float(r['mean']) for r in csv.DictReader(source)}
    cases = ('axis', 'typical', 'near6', 'near12', 'same')
    errors = np.array([[table[f'{ty} {case} lag=128', 'distance'] for case in cases]
                       for ty in ('float64', 'float32')])
    settings = ('same lag=127', 'same lag=128', 'near12 lag=128')
    guard = np.array([[table[f'float32 {case}', metric] for case in settings]
                      for metric in ('distance', 'guard_distance', 'signed_distance')])
    np.testing.assert_allclose(guard[0, 1:], errors[1, 4:2:-1], atol=0., rtol=0.)
    if errors.min() <= 0 or guard.max() > 2 or guard.min() < 0:
        raise ValueError('orientation distances outside plot range')
    return errors, guard


def plot():
    import matplotlib as mpl
    mpl.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import findfont

    font = 'Noto Sans CJK JP'
    findfont(font, fallback_to_default=False)
    dark, slate, teal, rust, navy = '#102e42', '#425d70', '#00766a', '#b24b15', '#375597'
    mpl.rcParams.update({'font.family': [font, 'DejaVu Sans'], 'text.color': dark,
                         'xtick.color': slate, 'ytick.color': dark, 'font.size': 11})
    errors, guards = values()
    fig = plt.figure(figsize=(12.2, 6.3))
    left = fig.add_axes([.171, .22, .303, .466])
    right = fig.add_axes([.661, .22, .283, .466])
    fig.text(.035, .91, '同じキーを繰り返し上書きしたときの方向のずれ', weight='bold', size=19)
    fig.text(.035, .837, '厳密解との出力の距離を通常の読み出しの大きさで割った値 D。0 は同じ向き、2 は逆向き。', size=12, color=slate)
    fig.text(.035, .735, '128件後の平均 D（対数目盛）', weight='bold', size=13)
    fig.text(.545, .735, 'float32 で微小信号を処理したときの平均 D', weight='bold', size=13)
    for ax in (left, right):
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis='x', linewidth=.9, color='#dbe4e9')
        ax.tick_params(axis='both', length=0, pad=7)
    y = np.arange(5)
    left.set_xscale('log')
    left.set_xlim(2e-17, 10.)
    left.set_ylim(4.6, -.65)
    left.set_xticks([1e-16, 1e-12, 1e-8, 1e-4, 1.], ['10⁻¹⁶', '10⁻¹²', '10⁻⁸', '10⁻⁴', '1'])
    left.set_yticks(y, ['座標軸で一致', '内積 0.93', '内積 1 − 10⁻⁶', '内積 1 − 10⁻¹²', '任意の向きで一致'])
    for i, (color, name) in enumerate(((teal, 'float64'), (rust, 'float32'))):
        left.scatter(errors[i], y+(.21*i-.105), color=color, label=name, s=55,
                     marker=('o', 's')[i])
    left.legend(loc='lower center', bbox_to_anchor=(.5, -.318), ncol=2, frameon=False)
    right.set_xlim(0, 2.24)
    right.set_xticks([0, .5, 1, 1.5, 2.])
    right.set_ylim(2.55, -.55)
    right.set_yticks(range(3), ['完全一致\n127件後', '完全一致\n128件後', '内積 1 − 10⁻¹²\n128件後'])
    for i, (color, name) in enumerate(((teal, '逐次更新'), (rust, '通常に戻す'), (navy, '一致時に符号を使う'))):
        offset = .23*(i-1)
        right.barh(np.arange(3)+offset, guards[i], height=.16, color=color, label=name)
        for j, x in enumerate(guards[i]):
            right.text(x+.038, j+offset, f'{x:.3f}' if 0 < x < 2 else str(int(x)),
                       color=color, va='center', size=10)
    right.legend(loc='lower center', bbox_to_anchor=(.395, -.318), ncol=3,
                 frameon=False, fontsize=10, columnspacing=1.1, handlelength=1.25)
    fig.text(.035, .04, '実験205　4,096シード。精度を変えたのは補助ベクトルの更新のみ。読み出しと評価は float64。', size=11, color=slate)
    fig.savefig(ROOT / 'docs' / 'overwrite_stability.png', dpi=140, facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    plot()
