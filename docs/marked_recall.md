# 書き込み時に1件を指定して後で読み出す

[研究の概要](../README.md) ・ [実験のまとめ](marked_results.md) ・ [実装](../predicted_memory.py) ・ [実行例](../examples/predicted_recall.py) ・ [テスト](../test_predicted_memory.py)

`PredictedMemory` は[実験204](experiments/204.md)の R を1件ずつ実行する。
[実験207](experiments/207.md)の `CompactMemory` では、指定キーのコピーも省き、出力の長さも補正する。
入力は現在の単位キー、単位値、保持率と書き込み率。読みたい位置で一度だけ `mark=True` を渡す。
指定値を別の配列に保存せず、書き込み前の予測から値の相関を推定する。

## 最小の例

リポジトリのルートで Python と NumPy を使う。1系列に2次元のキーと3次元の値を2件書き込む。

```python
from predicted_memory import PredictedMemory

memory = PredictedMemory(batch=1, key_dim=2, value_dim=3)
memory.write([[1., 0.]], [[1., 0., 0.]], alpha=.995, beta=1., mark=True)
similarity = memory.write([[.8, .6]], [[-.6, .8, 0.]], alpha=.995, beta=.5)

result = memory.recall()
print(similarity)                # [-0.6]
print(result.ordinary)           # [[0.4366 0.32   0.    ]]
print(result.output.round(5))    # [[0.53823 0.05764 0.     ]]
print(memory.recall(gate=0.).output)  # [[0. 0. 0.]]
```

通常の読み出しは指定キーを使う。補正後の読み出しは出力の長さを保って向きを変える。
この例では元の値 [1, 0, 0] へ近づく。出力ゲートを閉じた後に `memory.recall()` を呼ぶと、再び同じ補正後の値を得る。

## どの情報を使うか

1. 保持率を掛けた主状態から、現在のキーで xₜ = (αₜ Sₜ₋₁)ᵀ kₜ を計算する。
2. [書き込み処理](../lab.py)が vₜ − xₜ を使って主状態を更新する際、同じ xₜ を返す。
3. 現在の単位値 vₜ と xₜ のコサインを、隣接する値の内積の代わりにする。xₜ がゼロなら0を使う。
4. その代用値で[1本の補助ベクトル](../single_trace.py)を更新する。指定後はこのベクトルを読み出しの方向にする。

実験204の一括評価コードは検算しやすいよう書き込み直前の予測を別に計算している。
この実装では同じ予測を再利用する。読み出す際に真の隣接内積や指定値を入力する必要はない。

### 配列の形と保持量

B は系列数、d はキー次元、p は値次元。各系列で同じ時点を指定する。
`alpha`、`beta`、`gate` には0から1のスカラーまたは形 (B,) の配列を渡せる。
`noise` は観測時に加える任意の行列で、主状態と同じ形を使う。書き込みには影響しない。

|保持する配列|形|d = p = 16 のとき1系列あたりの float64 要素数|
|---|---|---:|
|主状態|(B, d, p)|256|
|指定キー|(B, d)|16|
|補助ベクトル|(B, d)|16|
|指定後の相関の積|(B, 1)|1|

指定後の合計は289個、うち主状態と指定キーに加えて必要な数値は17個（136バイト）。
一時的な計算用配列と Python オブジェクトのサイズは含めない。
[実験201](experiments/201.md)の線形予測でいう289個は**補助記憶だけ**の個数で、主状態と指定キーを含めると561個になる。

### 読み出し時の確認

|返り値|意味|
|---|---|
|`ordinary`|指定キーで読み出した元の出力。出力ゲート適用前|
|`output`|方向を変え、出力ゲートを掛けた値|
|`direction_norm`|正規化前の補助ベクトルのノルム|
|`fallback`|補助ベクトルで読み出した値のノルムがゼロで、通常の向きに戻したか|

`fallback=False` でも、方向が極端に小さい場合は丸め誤差が拡大し得る。
[実験205](experiments/205.md)では同一キーで完全に上書きし続けると、元の書き込みの係数は既に消えていた。
一律のしきい値で通常の向きへ戻す方法にも逆効果があった。この実装は実験204と同じゼロ判定を使う。

## 実験と照合する

```sh
python -m examples.predicted_recall
OPENBLAS_NUM_THREADS=1 python tools/verify_predicted_memory.py
```

1行目は実験204の先頭128シードだけを実行する。全8,192シードの数値とは区別する。

|追加件数|通常の読み出しの平均二乗誤差|代用値で向きを変えた場合|
|---:|---:|---:|
|1|0.64668|0.41737|
|8|0.75834|0.51086|
|32|0.81768|0.61919|
|128|1.02096|0.82422|

2行目の[検証ツール](../tools/verify_predicted_memory.py)は全8,192シードの各4時点で一括評価コードと照合し、
相関を使わない方法との差を[公開したシード別の表](../innovation_trace_pairs.csv)とも比較する。
この環境で検証したところ、各時点の平均二乗誤差の差は最大4.45 × 10⁻¹⁶未満だった。

## 指定キーを別に保存せずに読み出す

[実験207](experiments/207.md)の E_R を使う場合は `CompactMemory` を使う。
書き込みは同じで、指定キーによる通常の読み出しを省き、長さも補助ベクトルから決める。

```python
from predicted_memory import CompactMemory

memory = CompactMemory(batch=1, key_dim=2, value_dim=3)
memory.write([[1., 0.]], [[1., 0., 0.]], alpha=.995, beta=1., mark=True)
memory.write([[.8, .6]], [[-.6, .8, 0.]], alpha=.995, beta=.5)

result = memory.recall()
print(result.output.round(5))  # [[0.98866 0.10589 0.     ]]
print(result.length.round(5))  # [0.99431]
```

[出力の計算](../energy_read.py)では、観測状態を Y、補助ベクトルを q とし、z = Yᵀ(q/‖q‖) の向きに
長さ min(1, ‖q‖/‖z‖) の値を返す。`unit_limit` は長さを1に切り詰めたかを示す。
q または z がゼロなら `absent=True` で出力はゼロになる。
この方式には `ordinary` はなく、`recall` の引数は任意の `noise` のみ。

指定後に保持する float64 配列の合計は、1系列あたり dp + d + 1 個。
d = p = 16 では主状態が256個、追加が17個の **計273個** になる。
指定キーのコピーを省けるのは、指定が1回で、読み出しの大きさを通常の読み出しに揃える必要がないからである。
補助ベクトル自体には指定した位置のキーの寄与が含まれる。

```sh
python -m examples.compact_recall
OPENBLAS_NUM_THREADS=1 python tools/verify_compact_memory.py
```

[実行例](../examples/compact_recall.py)は実験207の先頭128シード、指定後の保持率0.995、書き込み率0.5を使う。

|追加件数|平均二乗誤差|出力の平均の長さ|単位長で制限した割合|
|---:|---:|---:|---:|
|1|0.29873|0.85173|5.1%|
|8|0.33308|0.82961|4.7%|
|32|0.46411|0.73431|1.6%|
|128|0.81329|0.45445|0.4%|

[テスト](../test_compact_memory.py)にはゼロ信号、キーと値の次元が異なる例、同じ座標軸への128回の完全上書きを含めた。
[照合ツール](../tools/verify_compact_memory.py)は全16,384シードの4条件で、通常の長さによる制限を付けた G_R を外部で再計算し、
[公開した G_R − E_R](../energy_gate_pairs.csv)と、各時点での両方式の平均、標準誤差、上限制限の頻度などを検証する。
シードと条件の全65,536組で差を照合し、最大の絶対差は約4.44 × 10⁻¹⁶だった。

## 直後の1件だけ読み出し方向を変える

[実験213](experiments/213.md)の J を使うときは [RoutedMemory](../routed_memory.py) を選ぶ。
指定した次の書き込み時に、キーの内積と書き込み前の予測の符号から、今後どの方向を追うかを選ぶ。
指定時の書き込み率は1に限る。直後の書き込み率が1のとき、その時点の出力だけ特別な方向を使う。

```python
from routed_memory import RoutedMemory

memory = RoutedMemory(batch=1, key_dim=2, value_dim=3)
memory.step([[1., 0.]], [[1., 0., 0.]], alpha=.995, beta=1., mark=True)
now = memory.step([[.8, .6]], [[-.6, .8, 0.]], alpha=.995, beta=1., query=True)
later = memory.step([[0., 1.]], [[0., 0., 1.]], alpha=.995, beta=.5, query=True)
print(now.ordinary.round(5))  # [[-0.1218  0.64    0.    ]]
print(now.output.round(5))    # [[ 0.65149 -0.       0.     ]]
print(later.output.round(5))  # [[ 0.36793 -0.34517 -0.40704]]
```

- 指定後の書き込みと同じ `step` 呼び出しで `query=True` を渡す。出力の長さはその時点の通常の読み出しに揃える。提案する方向での読み出しが厳密にゼロなら、通常の出力を返す。
- 読まない時点では `None` を返す。直後に読まなかった場合も方向の選択は行われ、後の読み出しは変わらない。読み出しにのみ `noise` を指定できる。
- バッチ内で指定する時点は共通。保持率と書き込み率はスカラーか、系列ごとに1個の配列で渡せる。
- 指定後は主状態、指定キー、方向ベクトル1本、相関の積の計 dp + 2d + 1 個の float64 と、バッチ共通の真偽値1個を保持する。d = p = 16 なら289個と真偽値1個。直後に使う補助方向をその後まで保存しない。

[実行例](../examples/routed_recall.py)の最初の128シードと、[照合ツール](../tools/verify_routed_memory.py)による全32,768シードの確認は次のコマンドで実行できる。

```sh
python -m examples.routed_recall
OPENBLAS_NUM_THREADS=1 python tools/verify_routed_memory.py
```

[単体テスト](../test_routed_memory.py)では異なる書き込み率を同じバッチで扱う場合、直後に読まない場合、観測雑音と上書きがある場合を確認した。
全32,768シードと4条件の計131,072組で、F と J の誤差の差を照合した。シードごとの最大絶対差は約6.66 × 10⁻¹⁶だった。

[実験218](experiments/218.md)では、完全上書きが続くと、2〜5件後にも指定した書き込みの方向を使うと有利だった。
この実装は1件後のみ変更する実験213の J を再現しており、後の4回にも変更を続ける方式は含まない。

## 用途と範囲

[実験203](experiments/203.md)の1回指定の制約がある。途中で指定を変える場合に真の隣接内積を利用できるなら、
[実験201の2本のベクトル](../trace_read.py)で最新の値と指定した値の両方を追える。
これらは単一ヘッドの合成系列での検証であり、学習済みモデルでの精度、計算速度、低精度推論を保証するものではない。
