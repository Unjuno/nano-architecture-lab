"""Show whether the combined rule Q beats both single changes on independent test seeds."""
if __package__:
    from .plot_readout import ROOT, values, render
else:
    from plot_readout import ROOT, values, render


def plot(source=None, target=None):
    data = values(source or ROOT / 'timed_compare.csv',
                  [('E_minus_Q', 1), ('F_minus_Q', 1), ('S_minus_Q', 1)])
    panels = [('両方を加えた効果　E − Q', (-1., 21.), (0, 5, 10, 15, 20)),
              ('向きの修正を加えた効果　F − Q', (-1., 14.), (0, 4, 8, 12)),
              ('分母固定を加えた効果　S − Q', (-1., 19.), (0, 4, 8, 12, 16))]
    render(data, panels=panels,
           title='向きの修正と長さの補正を組み合わせると、8条件で各操作単独より誤差が下がった',
           subtitle='向きは読み出す時点を選んで修正し、出力長を決める分母は別の標本で固定した。各列で正の値が組み合わせ Q の改善幅。',
           caption='実験216　16,384シード、4時点平均の二乗誤差の差（千倍）。横線は88比較の95%同時区間。各列の横軸の範囲は異なる。',
           target=target or ROOT / 'docs' / 'timed_compare.png')


if __name__ == '__main__':
    plot()
