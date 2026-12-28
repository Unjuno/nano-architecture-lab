"""Show all four marked readouts and conditional changes in squared distance."""
import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def panel():
    with (ROOT / 'read_direction.csv').open() as stream:
        data = {r['metric']: float(r['mean']) for r in csv.DictReader(stream) if r['scope'] == 'all'}
    losses = np.array([[data['gated'], data['resize_only']],
                       [data['turn_only'], data['prediction']]])
    gains = (losses[0]-losses[1]).mean(), (losses[:, 0]-losses[:, 1]).mean()
    np.testing.assert_allclose(gains, [data['direction_gain'], data['norm_gain']], atol=1e-13)
    return losses


def plot():
    import matplotlib as mpl
    mpl.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import findfont
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

    font = 'Noto Sans CJK JP'
    findfont(font, fallback_to_default=False)
    dark, slate = '#102e42', '#425d70'
    green, rust = '#006a62', '#aa4015'
    mpl.rcParams.update({'font.family': [font, 'DejaVu Sans'], 'text.color': dark})
    fig = plt.figure(figsize=(11.4, 6.65))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_axis_off()
    losses = panel()

    def label(x, y, content, size, color=dark, weight='normal', ha='center', **kwargs):
        ax.text(x, y, content, size=size, weight=weight, color=color, va='center', ha=ha, **kwargs)

    label(.046, .92, '読み出しの向きと大きさを別々に変える', 20, weight='bold', ha='left')
    label(.046, .849, '枠内は平均二乗誤差。矢印の数値は変更後の誤差から変更前の誤差を引いた値。', 12.5,
          color=slate, ha='left')
    x0, x1 = .351, .789
    y0, y1 = .595, .246
    dx, dy = .141, .084
    label(x0, .746, 'ゲート適用後の大きさ', 13.5, weight='bold')
    label(x1, .746, '線形予測の大きさ', 13.5, weight='bold')
    label(.115, y0, '通常の向き', 13, weight='bold')
    label(.115, y1, '予測の向き', 13, weight='bold')
    captions = [['状態ゲート', '大きさだけを変更'], ['向きだけを変更', '線形予測をそのまま出力']]
    for i, y in enumerate((y0, y1)):
        for j, x in enumerate((x0, x1)):
            color = ('#e9eff5', '#fff0e7', '#deefee', '#006a62')[i*2+j]
            ax.add_patch(FancyBboxPatch((x-dx, y-dy), 2*dx, 2*dy,
                                        boxstyle='round,pad=0.004,rounding_size=0.01',
                                        facecolor=color, edgecolor='none'))
            label(x, y+.019, f'{losses[i, j]:.4f}', 24,
                  color='white' if i and j else dark, weight='bold')
            label(x, y-.045, captions[i][j], 11.5, color='white' if i and j else slate)

    def arrow(start, end, change, vertical=False):
        color = green if change < 0 else rust
        ax.add_patch(FancyArrowPatch(start, end, arrowstyle='-|>', mutation_scale=14,
                                     color=color, linewidth=1.7))
        x, y = (np.array(start)+end)/2
        label(x+(.014 if vertical else 0), y+(0 if vertical else .038),
              f'{change:+.4f}'.replace('-', '−'), 12.5, color=color, weight='bold',
              ha='left' if vertical else 'center')

    for i, y in enumerate((y0, y1)):
        arrow((x0+dx+.01, y), (x1-dx-.01, y), losses[i, 1]-losses[i, 0])
    for j, x in enumerate((x0, x1)):
        arrow((x, y0-dy-.012), (x, y1+dy+.012), losses[1, j]-losses[0, j], True)
    label(.046, .067, '実験200　独立した8,192シード。指定した値の後に1、8、32、128件を書いた4時点を等しく平均。',
          11.5, color=slate, ha='left')
    fig.savefig(ROOT / 'docs' / 'read_direction.png', dpi=150, facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    plot()
