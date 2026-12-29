"""Two samples of the same swap, followed by four simultaneous secondary contrasts."""
import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
METRICS = ('both_gap', 'one_gap', 'either_gap', 'midpoint_gap', 'one_minus_both')


def values(source=None):
    with (ROOT/'paired_width.csv').open() as f:
        original, = [x for x in csv.DictReader(f) if x['metric'] == 'own_minus_swap']
    source = source or ROOT/'width_selection.csv'
    with source.open() as f:
        records = list(csv.DictReader(f))
    if ([r['metric'] for r in records[:5]] != list(METRICS)
            or [r['scope'] for r in records[:5]] != ['primary']+['secondary']*4):
        raise ValueError('unexpected comparison order')
    with source.with_name('width_selection_pairs.csv').open() as f:
        rows = list(csv.DictReader(f))
    results = []
    for i, rec in enumerate([original, *records[:5]]):
        center, lo, hi = [float(rec[key]) for key in ('mean', 'lower', 'upper')]
        if not lo <= center <= hi or int(rec['seeds']) != (65536 if i else 32768):
            raise ValueError('incorrect interval or sample size')
        if i:
            if int(rec['common']) != len(rows):
                raise ValueError('unknown paired sample')
            x = np.array([float(r[rec['metric']]) for r in rows])
            np.testing.assert_allclose(center, x.mean(), atol=1.e-18, rtol=0.)
        results.append((center, lo, hi))
    return np.array(results)*1.e9


def plot(source=None, target=None):
    import matplotlib as mpl
    mpl.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import findfont

    font = 'Noto Sans CJK JP'
    findfont(font, fallback_to_default=False)
    ink, muted, grid = '#103145', '#405e71', '#dce6eb'
    mpl.rcParams.update({'font.family': [font, 'DejaVu Sans'], 'text.color': ink,
                         'xtick.color': muted, 'ytick.color': ink})
    data = values(source)
    fig = plt.figure(figsize=(13.3, 7.6))
    fig.text(.035, .919, '引き下げ幅を交換したときの誤差を、同じキーを持つ2行で比べる',
             size=17, weight='bold')
    fig.text(.035, .854, '平均差と95%区間　単位は10⁻⁹。負なら左の方式の誤差が小さい。最後の行は交換する対象を変えたときの差の差。',
             color=muted, size=11.6)
    labels = ('初回196　本人 − 両方', '追試208　本人 − 両方',
              '本人 − 片方', '本人 − 全交換', '本人 − 中点', '片方の差 − 両方の差')
    for j, (top, bottom, name, start, stop) in enumerate([
            (.71, .536, '主比較　両方とも見送り後に正の幅を持つ', 0, 2),
            (.378, .105, '副次比較　実験208の4比較で同時区間を使用', 2, 6)]):
        fig.text(.035, top+.048, name, size=12.9, weight='bold')
        fig.text(.823, top+.048, '平均差  [下端, 上端]', size=11., color=muted, ha='center')
        ax = fig.add_axes([.277, bottom, .407, top-bottom])
        subset = data[start:stop]
        limit = 1.16*np.max(abs(subset[:, 1:]))
        ax.set_xlim(-limit, limit)
        ax.set_ylim(stop-start-.5, -.5)
        ax.set_yticks(range(stop-start), labels[start:stop])
        ax.tick_params(length=0, labelsize=11., pad=9)
        ax.spines[:].set_visible(False)
        ax.locator_params(axis='x', nbins=6)
        ax.grid(axis='x', color=grid)
        ax.axvline(0., color='#718c9a', lw=1.4)
        for i, (y, lo, hi) in enumerate(subset):
            color = ('#126482' if not i else '#b44512') if not j else '#007664'
            ax.errorbar(y, i, xerr=[[y-lo], [hi-y]], fmt='o', color=color,
                        capsize=5., ms=8., elinewidth=2.1)
            label = f'{y:+.3f}  [{lo:+.3f}, {hi:+.3f}]'.replace('-', '−')
            ax.text(1.342, i, label, color=color, size=11., ha='center', va='center',
                    transform=ax.get_yaxis_transform(), weight='bold')
    fig.text(.035, .022, '片方は1行だけが正の幅を持つペア。全交換は両方と片方の合計。中点ではペア内の幅を平均した。横軸の目盛りは上下で異なる。',
             size=10.8, color=muted)
    fig.savefig(target or ROOT/'docs'/'width_selection.png', dpi=132, facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    plot()
