"""Decompose the exchange of output norms and show a rule using separate reference data."""
if __package__:
    from .plot_readout import ROOT, values, render
else:
    from plot_readout import ROOT, values, render


def plot(source=None, target=None):
    data = values(source or ROOT / 'length_exchange.csv',
                  [('numerator', -1), ('denominator', -1), ('E_minus_F', 1)])
    panels = [('分子の交換による寄与', (-.4, .05), (-.4, -.3, -.2, -.1, 0)),
              ('分母の交換による寄与', (-.5, 8.5), (0, 2, 4, 6, 8)),
              ('分母を固定した効果　E − F', (-1., 18.), (0, 4, 8, 12, 16))]
    render(data, panels=panels,
           title='長さの計算で分母を別標本の値に固定すると、8条件すべてで誤差が下がった',
           subtitle='正の値が改善。左と中央は2組の長さを交換したときの誤差の減少分を分解した。右は別標本の二乗平均平方根を分母に使った。',
           caption='実験212　16,384シード、4時点平均の二乗誤差の差（千倍）。横線は56比較の95%同時区間。各列の横軸の範囲は異なる。',
           target=target or ROOT / 'docs' / 'length_exchange.png')


if __name__ == '__main__':
    plot()
