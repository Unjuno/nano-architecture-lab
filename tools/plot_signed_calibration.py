"""Compare signed calibration protocols to the same true-variance control."""
import csv
from itertools import product
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CASES = tuple(product(('0.93', '0.99'), ('-0.6', '+0.6'), ('0.50', '1.00')))
PANELS = (('T_minus_D', 'D　共通成分なし', '同方向'),
          ('H_minus_T', 'H　どの配置でも', '同方向'),
          ('T_minus_B', 'B　出力側のみ', '半数反転'),
          ('T_minus_M', 'M　両側に等分', '半数反転'),
          ('T_minus_P', 'P　両側に等分', '全行反転'))


def values(source=None):
    with (source or ROOT/'signed_calibration.csv').open() as f:
        rows = {r['metric']: r for r in csv.DictReader(f) if r['scope'] == 'primary'}
    data = np.array([[[1000.*float(rows[f'a={a} r={r} sigma={s} {name}'][field])
                       for field in ('mean', 'joint_lower', 'joint_upper')]
                      for a, r, s in CASES] for name, _, _ in PANELS])
    # H - T is the prespecified comparison. Plot T - H for a common direction.
    data[1] = -data[1][:, [0, 2, 1]]
    return data


def plot(source=None, target=None):
    import matplotlib as mpl
    mpl.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import findfont
    from matplotlib.patches import Rectangle

    font = 'Noto Sans CJK JP'
    findfont(font, fallback_to_default=False)
    ink, muted = '#103145', '#405e71'
    mpl.rcParams.update({'font.family': [font, 'DejaVu Sans'], 'text.color': ink})
    fig = plt.figure(figsize=(14.5, 9.2))
    fig.text(.035, .924, '2回目の問い合わせを反転すると、どの雑音に効くか', weight='bold', size=18.)
    fig.text(.035, .866, '真の分散でゲートから順に決めた誤差（T）から、512成分で推定し同時に決めた誤差を引く。正なら推定を使うほうが低誤差。', size=11.7, color=muted)
    for x, label in zip((.056, .118, .173), ('キー', '値', '雑音 σ'), strict=True):
        fig.text(x, .757, label, weight='bold', size=11.7, ha='center')
    for i, (a, r, sigma) in enumerate(CASES):
        y = .705-.068*i-.008*(i//2)
        for x, label in zip((.056, .118, .173), (a, r.replace('-', '−'), sigma), strict=True):
            if x == .173 or not i % 2:
                fig.text(x, y if x == .173 else y-.034, label, size=11.8, ha='center', va='center')
        if i % 2 and i < len(CASES)-1:
            fig.add_artist(Rectangle((.03, y-.038), .94, .001, transform=fig.transFigure,
                                     facecolor='#dce6eb', edgecolor='none', zorder=-5))
    for j, (matrix, (_, label, sign)) in enumerate(zip(values(source), PANELS, strict=True)):
        x = .287+.151*j
        fig.text(x, .79, label, weight='bold', size=11.9, ha='center')
        fig.text(x, .755, sign, size=11., ha='center', color=muted)
        for i, (mean, lo, hi) in enumerate(matrix):
            y = .705-.068*i-.008*(i//2)
            if lo > 1.e-6:
                color, shade = '#006655', '#e2f4ed'
            elif hi < -1.e-6:
                color, shade = '#993c18', '#fbeae1'
            else:
                color, shade = '#425f71', '#edf1f4'
            fig.add_artist(Rectangle((x-.074, y-.032), .148, .064, transform=fig.transFigure,
                                     facecolor=shade, edgecolor='none', zorder=-5))
            fig.text(x, y+.010, f'{mean:+.3f}'.replace('-', '−'), color=color, size=12.6,
                     ha='center', va='center', weight='bold')
            fig.text(x, y-.015, f'[{lo:.3f}, {hi:.3f}]'.replace('-', '−'), size=9.6, color=ink,
                     ha='center', va='center')
    fig.text(.035, .109, '平均差と95%同時区間を1,000倍で表示。緑は推定を使うほうが低誤差、茶色は T が低誤差。左のキーと値は指定後の隣接内積。', size=10.9, color=muted)
    fig.text(.035, .058, 'H、B、M、P は分散の75%が共通。状態側だけに共通成分があるときは、どの行を反転しても H と同じ。4,096シード。', size=10.9, color=muted)
    fig.savefig(target or ROOT/'docs'/'signed_calibration.png', dpi=132, facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    plot()
