"""Compare three fixed-length controls with a single change of direction."""
if __package__:
    from .plot_readout import ROOT, values, render
else:
    from plot_readout import ROOT, values, render


def plot(source=None, target=None):
    data = values(source or ROOT / 'tilt_compare.csv',
                  [('E_minus_T', 1), ('X_minus_T', 1), ('V_minus_T', 1)])
    panels = [('修正なしと比較　E − T', (-2., 14.), (0, 4, 8, 12)),
              ('別の観測と比較　X − T', (-3.5, .6), (-3, -2, -1, 0)),
              ('条件付き平均と比較　V − T', (-11., 1.), (-10, -5, 0))]
    render(data, panels=panels,
           title='自分の観測で読み出し方向を修正すると、8条件中6条件で誤差が下がった',
           subtitle='正の値は自分の観測を使う T が有利。別の観測を使う X との比較では、6条件で T の誤差が大きく、2条件は差が未確定。',
           caption='実験211　16,384シード、4時点平均の二乗誤差の差（千倍）。横線は56比較の95%同時区間。各列の横軸の範囲は異なる。',
           target=target or ROOT / 'docs' / 'tilt_compare.png')


if __name__ == '__main__':
    plot()
