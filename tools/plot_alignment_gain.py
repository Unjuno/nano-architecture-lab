"""Contrast improvements to the cosine proxy with the two downstream readouts in 215."""
import csv

import numpy as np

if __package__:
    from .plot_readout import ROOT, render
else:
    from plot_readout import ROOT, render

LABELS = [(b, str(p)) for b in ('0.5', '1.0') for p in (4, 16, 64, 256)]


def values(source=None):
    with (source or ROOT / 'alignment_gain.csv').open() as handle:
        data = {(r['scope'], r['metric']): r for r in csv.DictReader(handle)}

    def item(prefix, field):
        group = prefix+(' writes' if field == 'M' else ' lag=all')
        r, k = [float(data[group, field+'_'+method]['mean']) for method in 'RK']
        row = data['primary', prefix+' '+field+'_R_minus_K']
        mean, low, high = [float(row[x]) for x in ('mean', 'joint_lower', 'joint_upper')]
        if not (low <= mean <= high and int(row['seeds']) == 8192):
            raise ValueError('invalid result')
        np.testing.assert_allclose(r-k, mean, rtol=0., atol=1e-14)
        return mean, low, high

    return 1000*np.array([[item(f'beta={b} p={p}', field) for b, p in LABELS] for field in 'MEZ'])


def plot(source=None, target=None):
    panels = [('内積の推定誤差　M', (-.27, 4.22), range(5)),
              ('補助方向をそのまま使う　E', (-2., 4.18), (-2, 0, 2, 4)),
              ('観測から方向も修正する　Z', (-1.35, 8.28), (-1, 0, 2, 4, 6, 8))]
    render(values(source), panels=panels, labels=LABELS, headings=('書込率', '値次元'),
           title='内積の推定誤差が減っても、読み出しの誤差が下がるとは限らなかった',
           subtitle='予測のずれを補正したときの二乗誤差の減少量。左は隣接する値の内積、中央と右は指定値を復元したときの誤差。',
           caption='実験215　8,192シード。補正前 R と補正後 K の差（千倍）。横線は96比較の95%同時区間。各列の横軸の範囲は異なる。',
           target=target or ROOT / 'docs' / 'alignment_gain.png')


if __name__ == '__main__':
    plot()
