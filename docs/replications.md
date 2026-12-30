# 出力の引き下げ幅と独立追試

[研究の概要](../README.md) ・ [実験一覧](experiments/README.md)

一時的にキー相関が下がる合成系列で、高倍率側の出力をどの行でどれだけ弱めるかを比較しました。
初回と別の8,192シードで同じ比較を行った5組です。**5組とも追試の95%区間がゼロを含みました。**
これだけでは各方式が同等とも、差がないとも結論できません。

![5組の初回と追試の平均差と95%区間。数値は次の表に掲載](replications.png)

## 比較した条件

- 上の3組は各シードの引き下げ幅の集合を保ち、行への割り当て方を変えました。無作為配分は全順列の期待値です。
- 下の2組は[実験187](experiments/187.md)で予測費用が下がらない行への配分を見送った後、残った幅の総量を保って配り直しました。連続最適化では一部の行の幅がゼロになります。
- 各シードでゲートの強い行と弱い行がともにある場合だけを使います。表の n はこの条件を満たすシード数です。
- シード内では各行の誤差変化を高倍率側でクリップされていない部分の重みの和で割り、行ごとに等しく平均しました。区間はシード単位で20,000回復元抽出した平均の2.5・97.5百分位です。
- †は初回の副次比較です。区間は各比較についてのもので、多重比較の調整はしていません。191の事前仮説は均等化による誤差の増加です。

## 各実験の数値

平均差は方式 − 比較先です。平均差と区間の単位はともに ×10⁻⁹ です。

|方式|比較先|実験|n|平均差|95%区間|データ|
|---|---|---|---:|---:|---:|---|
|H側の勾配順|無作為配分|[初回180](experiments/180.md)|205|−12.167|[−24.662, +0.100]|[集計](../high_gradient_rank.csv) ・ [シード別](../high_gradient_rank_pairs.csv)|
|H側の勾配順|無作為配分|[追試181](experiments/181.md)|170|−9.286|[−21.777, +2.888]|[集計](../high_gradient_replication.csv) ・ [シード別](../high_gradient_replication_pairs.csv)|
|非クリップ部分の勾配順|無作為配分|[初回183](experiments/183.md)†|193|−15.538|[−26.346, −4.515]|[集計](../free_gradient_rank.csv) ・ [シード別](../free_gradient_rank_pairs.csv)|
|非クリップ部分の勾配順|無作為配分|[追試184](experiments/184.md)|196|−10.301|[−26.035, +3.660]|[集計](../free_gradient_replication.csv) ・ [シード別](../free_gradient_replication_pairs.csv)|
|予測費用による割当|無作為配分|[初回185](experiments/185.md)†|210|−11.545|[−22.259, −1.651]|[集計](../predicted_assignment.csv) ・ [シード別](../predicted_assignment_pairs.csv)|
|予測費用による割当|無作為配分|[追試186](experiments/186.md)|162|−4.371|[−17.484, +8.859]|[集計](../assignment_replication.csv) ・ [シード別](../assignment_replication_pairs.csv)|
|正の幅の均等化|見送り後の配分|[初回190](experiments/190.md)|197|+4.545|[+0.685, +9.438]|[集計](../equal_retained.csv) ・ [シード別](../equal_retained_pairs.csv)|
|正の幅の均等化|見送り後の配分|[追試191](experiments/191.md)|196|−1.333|[−4.353, +1.581]|[集計](../equal_retained_replication.csv) ・ [シード別](../equal_retained_replication_pairs.csv)|
|幅の連続最適化|見送り後の配分|[初回192](experiments/192.md)|192|−5.677|[−11.627, −0.366]|[集計](../continuous_width.csv) ・ [シード別](../continuous_width_pairs.csv)|
|幅の連続最適化|見送り後の配分|[追試193](experiments/193.md)|192|+0.573|[−4.916, +6.358]|[集計](../continuous_width_replication.csv) ・ [シード別](../continuous_width_replication_pairs.csv)|

## 値だけを引き直した2行での比較

別の標本数を使った[実験196](experiments/196.md)と[独立追試208](experiments/208.md)では、同じキー経路の2行だけで幅を交換しました。
初回に32,768シード、追試に65,536シードを使いました。上の5組とは交換の単位が異なります。
[主比較と4つの副次比較の図](width_selection.png) ・ [追試のシード別結果](../width_selection_pairs.csv)

[実験241](experiments/241.md)では、実験208の副次比較だった「片方だけに幅が残る場合」を主比較にして、別の65,536シードで追試しました。
[初回と追試の図](transfer_width.png) ・ [集計](../transfer_width.csv) ・ [シード別結果](../transfer_width_pairs.csv) ・ [部分移動の式](transfer_path.md)

## 検算と再生成

[描画スクリプト](../tools/plot_replications.py)はシード別の両方式の差から平均と区間を再計算し、集計表と照合してから図とこのページを生成します。
日本語フォント Noto Sans CJK JP を用意し、リポジトリのルートで実行します。

```sh
python -m pip install numpy matplotlib
python tools/plot_replications.py
```
