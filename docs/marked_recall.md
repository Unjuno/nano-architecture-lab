# 書き込み時に1件を指定して後で読み出す

[研究の概要](../README.md) ・ [実験のまとめ](marked_results.md) ・ [実装](../predicted_memory.py) ・ [実行例](../examples/predicted_recall.py) ・ [テスト](../test_predicted_memory.py)

`PredictedMemory` は[実験204](experiments/204.md)の R を1件ずつ実行する。
[実験207](experiments/207.md)の `CompactMemory` では、指定キーのコピーも省き、出力の長さも補正する。
入力は現在の単位キー、単位値、保持率と書き込み率。読みたい位置で一度だけ `mark=True` を渡す。
指定値を別の配列に保存せず、書き込み前の予測から値の相関を推定する。

実験ごとの使い分けは次のとおり。TimedMemory は64件目を自動で指定する。

|実験|実装|指定時点|出力の長さ|
|---|---|---|---|
|[204](experiments/204.md)|[PredictedMemory](../predicted_memory.py)|1回指定|通常の読み出しと同じ|
|[207](experiments/207.md)|[CompactMemory](../predicted_memory.py)|1回指定|補助方向と観測状態から求める|
|[213](experiments/213.md)|[RoutedMemory](../routed_memory.py)|書き込み率1で1回指定|通常の読み出しと同じ|
|[216](experiments/216.md)|[TimedMemory](../timed_memory.py)|64件目|補助方向と別標本の参照値から求める|
|[224](experiments/224.md)|[ProjectedMemory](../routed_memory.py)|書き込み率1で1回指定|通常の読み出しと同じ|
|[226](experiments/226.md)|[ProjectedEnergyMemory](../projected_energy.py)|書き込み率1で1回指定|選んだ読み出し方向と観測状態から求める|
|[230](experiments/230.md)|[BlendedMemory](../blended_read.py)|書き込み率1で1回指定|それぞれの出力を計算してから混ぜる|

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

## 参照値を使って向きと長さを組み合わせる

[TimedMemory](../timed_memory.py) は[実験216](experiments/216.md)の Q を逐次計算する。
補助ベクトルは CompactMemory と同じ。出力長を決める分母だけを[別標本の値](../length_reference.csv)で固定し、
1件後と、条件に応じて8、32件後に限って、観測した状態から読み出し方向を修正する。128件後には向きを変えない。

```python
from marked_gate import sample, schedules
from timed_memory import TimedMemory

key_rates, value_rates, _, _ = schedules()
keys, values, _ = sample([931500], key_rates, value_rates)
memory = TimedMemory(batch=1, retention=.995, writing=.5)
for t in range(keys.shape[1]):
    memory.write(keys[:, t], values[0, :, t])
    if memory.lag in (1, 8, 32, 128):
        result = memory.recall(sigma=.03)
        print(memory.lag, result.length.round(5))
```

- 1〜63件目は保持率0.995、書き込み率0.5。64件目を自動的に指定し、書き込み率1を使う。`retention` は0.995か0.980、`writing` は0.5か1で、65件目から使う。
- `lag` は64件目より前は `None`、指定時に0、以後は追加の書き込み件数。読み出せる時点と入力次元は実験216の条件に限る。
- `sigma` は0.03または0.30で、参照値と方向の修正規則を選ぶための値。雑音を自動生成しない。上は観測雑音を加えない例である。
  実験と同じ雑音を加える場合には `noise` に各成分の標準偏差が `sigma / 4` の加算行列を渡す。
- 1系列につき主状態256個と補助ベクトル・積の17個、計273個の float64 を使う。別に32個の参照値を全系列で共有し、
  バッチにつき書き込み件数と条件番号を保持する。指定キーや、読み出し方向修正用の二次モーメント行列を持ち越さない。

[実行例](../examples/timed_recall.py)と[照合ツール](../tools/verify_timed_memory.py)には同じキーで値と雑音を2回生成する採点も含めた。

```sh
python -m examples.timed_recall
OPENBLAS_NUM_THREADS=1 python tools/verify_timed_memory.py
```

[先頭128シードの例](../examples/timed_recall.py)での平均二乗誤差は次のとおり。全標本の結果は[実験216](experiments/216.md)にある。

|追加件数|雑音の尺度0.03|雑音の尺度0.30|
|---:|---:|---:|
|1|0.27512|0.46831|
|8|0.31935|0.54938|
|32|0.45587|0.67489|
|128|0.83841|0.90772|

[テスト](../test_timed_memory.py)では、主状態の更新と補助ベクトルが CompactMemory と同一であり、観測雑音が次の状態を変えないことを確認した。
全16,384シードと8条件の計131,072組で、E と Q の誤差の差を照合した。シードごとの最大絶対差は約4.44 × 10⁻¹⁶だった。

## 最新の書き込み率に応じて読み方を選ぶ

[実験224](experiments/224.md)の C は、現在の書き込み率が0.75以上なら、読み出す方向から最新キーに沿った成分を引く。
書き込みの後で方向を一時的に変えて読むので、次の更新には除く前の方向が残る。
`RoutedMemory` と同じく指定時の書き込み率は1で、その後に問い合わせる。読み飛ばしても以降の更新は変わらない。

```python
from routed_memory import ProjectedMemory

memory = ProjectedMemory(batch=3, key_dim=2, value_dim=3)
memory.step([[1., 0.]]*3, [[1., 0., 0.]]*3, alpha=.995, beta=1., mark=True)
out = memory.step([[.8, .6]]*3, [[-.6, .8, 0.]]*3, alpha=.995,
                  beta=[.5, .75, 1.], query=True)
print(out.output.round(5))
# [[0.53823 0.05764 0.     ]
#  [0.50515 0.      0.     ]
#  [0.65149 0.      0.     ]]
```

3行の違いは直後の書き込み率だけである。下の2行は向きが揃う。長さはそのときの通常の読み出しに揃えるので異なる。
主状態が16 × 16なら、主状態256個、指定キー16個、補助方向16個、積1個の数値と指定直後のフラグを保持する。
読み出し方向が正確にゼロなら通常の読み出しに戻る。ごく小さい信号を正規化する場合には[丸め誤差](experiments/205.md)に注意が必要である。

[逐次実装の照合](../tools/verify_projected_memory.py)は `OPENBLAS_NUM_THREADS=1 python tools/verify_projected_memory.py`。
[単体テスト](../test_variable_write.py)では、0.75の境界、読み飛ばし、完全上書きと部分上書きを検査している。

## 最新のキーに直交させた方向で長さも決める

[実験226](experiments/226.md)では、直前の例と同じ規則で方向を選び、[ProjectedEnergyMemory](../projected_energy.py) で出力長も決める。

```python
from projected_energy import ProjectedEnergyMemory

memory = ProjectedEnergyMemory(batch=3, key_dim=2, value_dim=3)
memory.step([[1., 0.]]*3, [[1., 0., 0.]]*3, alpha=.995, beta=1., mark=True)
out = memory.step([[.8, .6]]*3, [[-.6, .8, 0.]]*3, alpha=.995,
                  beta=[.5, .75, 1.], query=True)
print(out.output.round(5))
# [[0.98866 0.10589 0.     ]
#  [1.      0.      0.     ]
#  [1.      0.      0.     ]]
```

下2行では最新のキーに直交させた同じ方向から長さも決めるので、出力全体が一致する。
同じ履歴と観測雑音で、今回だけ書き込み率を変えた場合の性質である。次の更新に使う状態は異なる。
この2件の例は最初が空の状態である。過去の書き込みや雑音があるときに指定値を正確に復元できるとは限らない。

指定キーのコピーは指定直後の選択までしか使わない。後は主状態と補助ベクトルと積だけを保持する。
`query=False` で読み飛ばしても更新と選択は行う。方向かその読み出しが厳密にゼロなら `absent` を真にしてゼロを返す。
[逐次実装による照合](../tools/verify_projected_energy.py)は `OPENBLAS_NUM_THREADS=1 python tools/verify_projected_energy.py`。

### 2つの逐次実装を同じ系列で比較する

`python -m examples.projected_recall` で、[比較用のコード](../examples/projected_recall.py)が実験226の先頭128シードを読み出す。
実験224の C と226の B を書き込みごとに進める。主状態が一致し、10時点で向きが一致することを確認して、誤差を表示する。

|雑音の尺度|1〜8件後の C|1〜8件後の B|差 C − B|
|---:|---:|---:|---:|
|0.03|0.137516|0.090728|+0.046788|
|0.30|0.222204|0.203408|+0.018796|

ここで使う128シードは動作確認用である。たとえば雑音0.03で128件後の C − B はこの例では −0.012180、全8,192シードでは約 +0.000962 だった。
各時点の差は記述用であり、比較の判定には[実験226の時点集合と同時区間](experiments/226.md)を使う。

## 2つの出力を混ぜる

[実験230](experiments/230.md)では、元の出力に直交化した出力を混ぜる。例は[収録した表](../blend_reference.csv)から混合比を読み込む。

```python
from blended_read import BlendedMemory, load
from examples.blended_recall import run, TEST

table = load('blend_reference.csv')
memory = BlendedMemory(batch=1, key_dim=16, value_dim=16, table=table, sigma=.03)
print(round(table[.03, .5, '1'], 6))   # 0.449124
sample = run(TEST[:8], table)
print(sample.shape)                    # (8, 2, 10, 5)
```

`memory.step` の引数は直前の ProjectedEnergyMemory と共通。戻り値の `output` が混合後の出力で、`weight` が直交化した出力に掛けた比率。
`absent_original` と `absent_projected` はそれぞれの信号がゼロかを示す。ゼロなら該当する出力をゼロとし、混合比は変えない。
`sigma` は表の選択に使う値で、観測雑音を自動で生成しない。実際の摂動を加えるには `noise` を渡す。

収録表は16次元、保持率0.995、雑音の尺度0.03か0.30、書き込み率0.5、0.75、0.9、0.99、1で検証した。
初期設定は指定から1〜8、32、128件後に問い合わせる H。作成時に `timed=False` を指定すると経過件数を区別しない G になる。
表に存在しない条件で問い合わせると、書き込み前に例外を返す。指定条件以外での精度は確認していない。
全体の動かし方は[実行例](../examples/blended_recall.py)を参照。`python -m examples.blended_recall` は初めの128シードの平均を出す。

## 用途と範囲

[実験203](experiments/203.md)の1回指定の制約がある。途中で指定を変える場合に真の隣接内積を利用できるなら、
[実験201の2本のベクトル](../trace_read.py)で最新の値と指定した値の両方を追える。
これらは単一ヘッドの合成系列での検証であり、学習済みモデルでの精度、計算速度、低精度推論を保証するものではない。
