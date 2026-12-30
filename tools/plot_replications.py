"""Rebuild the comparison of independent repeats from the published seed tables."""
import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / 'docs'
# The two comparisons marked † were secondary in the first sample.
COMPARISONS = (
    ('H側の勾配順', '無作為配分', 'high_minus_shuffle',
     (180, 'high_gradient_rank'), (181, 'high_gradient_replication')),
    ('非クリップ部分の勾配順', '無作為配分', 'free_minus_shuffle',
     (183, 'free_gradient_rank'), (184, 'free_gradient_replication')),
    ('予測費用による割当', '無作為配分', 'predicted_minus_shuffle',
     (185, 'predicted_assignment'), (186, 'assignment_replication')),
    ('正の幅の均等化', '見送り後の配分', 'equal_minus_skip',
     (190, 'equal_retained'), (191, 'equal_retained_replication')),
    ('幅の連続最適化', '見送り後の配分', 'continuous_minus_skip',
     (192, 'continuous_width'), (193, 'continuous_width_replication')),
)
SECONDARY = {183, 185}


def read_csv(name):
    with (ROOT / (name+'.csv')).open(newline='') as stream:
        return list(csv.DictReader(stream))


def estimates():
    """Check counts, paired differences, means and percentile limits independently."""
    seen = set()
    for method, baseline, metric, first, repeat in COMPARISONS:
        for number, name in (first, repeat):
            summary, = (r for r in read_csv(name) if r['metric'] == metric)
            rows = read_csv(name+'_pairs')
            seeds = {int(r['seed']) for r in rows}
            if len(seeds) != len(rows) or seen.intersection(seeds):
                raise ValueError(f'duplicate evaluation seed in {name}')
            seen.update(seeds)
            counts = tuple(sum(int(r[field]) for r in rows)
                           for field in ('strong_rows', 'weak_rows'))
            if (8192, len(rows), *counts) != tuple(int(summary[field]) for field in
                                                 ('seeds', 'common', 'strong_rows', 'weak_rows')):
                raise ValueError(f'inconsistent sample size in {name}')
            lhs, rhs = metric.split('_minus_')
            diff = np.array([float(r[lhs])-float(r[rhs]) for r in rows])
            np.testing.assert_allclose(diff, [float(r[metric]) for r in rows], atol=1e-20)
            rng = np.random.default_rng(number)
            samples = rng.choice(diff, size=(20000, len(rows))).mean(1)
            actual = [diff.mean(), *np.quantile(samples, [.025, .975])]
            expected = [float(summary[k]) for k in ('mean', 'lower', 'upper')]
            np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-20)
            yield method, baseline, number, name, len(rows), *(np.array(expected)*1e9)


def signed(value):
    return f'{value:+.3f}'.replace('-', '−')


def notes(rows):
    lines = [
        '# 出力の引き下げ幅と独立追試', '',
        '[研究の概要](../README.md) ・ [実験一覧](experiments/README.md)', '',
        '一時的にキー相関が下がる合成系列で、高倍率側の出力をどの行でどれだけ弱めるかを比較しました。',
        '初回と別の8,192シードで同じ比較を行った5組です。**5組とも追試の95%区間がゼロを含みました。**',
        'これだけでは各方式が同等とも、差がないとも結論できません。', '',
        '![5組の初回と追試の平均差と95%区間。数値は次の表に掲載](replications.png)', '',
        '## 比較した条件', '',
        '- 上の3組は各シードの引き下げ幅の集合を保ち、行への割り当て方を変えました。無作為配分は全順列の期待値です。',
        '- 下の2組は[実験187](experiments/187.md)で予測費用が下がらない行への配分を見送った後、残った幅の総量を保って配り直しました。連続最適化では一部の行の幅がゼロになります。',
        '- 各シードでゲートの強い行と弱い行がともにある場合だけを使います。表の n はこの条件を満たすシード数です。',
        '- シード内では各行の誤差変化を高倍率側でクリップされていない部分の重みの和で割り、行ごとに等しく平均しました。区間はシード単位で20,000回復元抽出した平均の2.5・97.5百分位です。',
        '- †は初回の副次比較です。区間は各比較についてのもので、多重比較の調整はしていません。191の事前仮説は均等化による誤差の増加です。', '',
        '## 各実験の数値', '',
        '平均差は方式 − 比較先です。平均差と区間の単位はともに ×10⁻⁹ です。', '',
        '|方式|比較先|実験|n|平均差|95%区間|データ|',
        '|---|---|---|---:|---:|---:|---|',
    ]
    for i, (method, baseline, number, name, n, mean, lo, hi) in enumerate(rows):
        kind = '追試' if i % 2 else '初回'
        marker = '†' if number in SECONDARY else ''
        lines.append(f'|{method}|{baseline}|[{kind}{number}](experiments/{number}.md){marker}'
                     f'|{n}|{signed(mean)}|[{signed(lo)}, {signed(hi)}]'
                     f'|[集計](../{name}.csv) ・ [シード別](../{name}_pairs.csv)|')
    lines.extend(['', '## 値だけを引き直した2行での比較', '',
                  '別の標本数を使った[実験196](experiments/196.md)と[独立追試208](experiments/208.md)では、同じキー経路の2行だけで幅を交換しました。',
                  '初回に32,768シード、追試に65,536シードを使いました。上の5組とは交換の単位が異なります。',
                  '[主比較と4つの副次比較の図](width_selection.png) ・ [追試のシード別結果](../width_selection_pairs.csv)', '',
                  '[実験241](experiments/241.md)では、実験208の副次比較だった「片方だけに幅が残る場合」を主比較にして、別の65,536シードで追試しました。',
                  '[初回と追試の図](transfer_width.png) ・ [集計](../transfer_width.csv) ・ [シード別結果](../transfer_width_pairs.csv) ・ [部分移動の式](transfer_path.md)',
                  '', '## 検算と再生成', '',
                  '[描画スクリプト](../tools/plot_replications.py)はシード別の両方式の差から平均と区間を再計算し、集計表と照合してから図とこのページを生成します。',
                  '日本語フォント Noto Sans CJK JP を用意し、リポジトリのルートで実行します。', '',
                  '```sh', 'python -m pip install numpy matplotlib',
                  'python tools/plot_replications.py', '```', ''])
    return '\n'.join(lines)


def plot(rows, *, target=None):
    import matplotlib as mpl
    mpl.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import findfont

    font = 'Noto Sans CJK JP'
    findfont(font, fallback_to_default=False)
    mpl.rcParams.update({'font.family': [font, 'DejaVu Sans'], 'font.size': 12, 'text.color': '#102e42'})
    colors = ['#126482', '#b44512']
    muted = '#465f70'
    fig = plt.figure(figsize=(12.8, 7.4))
    ax = fig.add_axes([.375, .155, .405, .665])
    ax.set_xlim(-31, 12)
    ax.set_ylim(-.5, 4.5)
    ax.set_xticks(np.arange(-30, 11, 10))
    ax.set_yticks([])
    ax.tick_params(axis='x', labelsize=11, colors=muted, length=0, pad=9)
    ax.spines[:].set_visible(False)
    fig.text(.038, .928, '出力の引き下げ幅を変えた 5 つの比較', size=20, weight='bold')
    fig.text(.038, .868, '左ほど比較先より低誤差　｜　点は平均差、線は95%区間', size=13, color=muted)
    for k, label in enumerate(['初回', '独立追試']):
        x = .727+.113*k
        fig.add_artist(plt.Line2D([x], [.932], marker='oD'[k], color=colors[k],
                                  markersize=8, transform=fig.transFigure))
        fig.text(x+.014, .932, label, va='center', size=13, weight='bold', color=colors[k])
    for group in range(5):
        y = 4-group
        ax.plot([-.84, 1.46], [y+.5]*2, transform=ax.get_yaxis_transform(),
                color='#d9e2e8', clip_on=False, lw=1)
        method, base = rows[2*group][:2]
        def label(x, level, text, **style):
            ax.text(x, level, text, transform=ax.get_yaxis_transform(), va='center', **style)
        label(-.83, y+.14, method, size=13, weight='bold')
        label(-.83, y-.17, '比較先　'+base, color=muted, size=11)
        for k in range(2):
            _, _, number, _, n, mean, lo, hi = rows[2*group+k]
            level = y+.174-.348*k
            mark = '†' if number in SECONDARY else ''
            label(-.26, level, f'{number}{mark}', color=colors[k], size=12, weight='bold')
            label(-.012, level, f'n={n}', color=muted, size=10, ha='right')
            ax.plot([lo, hi], [level]*2, color=colors[k], lw=2.1, solid_capstyle='round')
            ax.scatter(mean, level, marker='oD'[k], s=72, c=colors[k], zorder=3,
                       linewidth=.8, edgecolors='white')
            label(1.14, level, signed(mean), size=11.5, color=colors[k], weight='bold', ha='right')
            label(1.165, level, f'[{signed(lo)}, {signed(hi)}]', color=muted, size=11)
    ax.grid(axis='x', color='#e1e9ed', linewidth=.8)
    ax.set_axisbelow(True)
    ax.axvline(0, color='#4d6674', lw=1.4, ls='--', zorder=1)
    ax.set_xlabel(r'方式 − 比較先  （$\times 10^{-9}$）', color=muted, size=12)
    fig.text(.038, .036, '† 初回の副次比較　　n は各8,192シードのうち強弱の両群を含むシード数。区間は比較ごとに算出。', size=11, color=muted)
    fig.savefig(target or DOCS / 'replications.png', dpi=155, facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    rows = list(estimates())
    plot(rows)
    (DOCS / 'replications.md').write_text(notes(rows))
