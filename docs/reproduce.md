# 実験を再現する

[研究の概要](../README.md) ・ [実験一覧](experiments/README.md) ・ [結果を検索](result_guide.md) ・ [再計算した表と照合範囲](replication_audit.md)

Python 3.12 と NumPy 2.3.5 で検証しました。標準の実行には NumPy を使います。
既存の図の再生成には Matplotlib、個別に記載した別解法での検算には SciPy を使います。
コマンドはリポジトリのルートから実行してください。

[公開履歴](publication.md)で、実験129〜256の結果ページとCSVを main に収録したコミットを確認できます。実験196〜256には結果より前の計画も掲載しています。

## 一件だけ試す

各実験のページ末尾に、実装・テスト・出力表とその実験のコマンドがあります。
入力の CSV はリポジトリに収録しているため、前の実験をすべて実行する必要はありません。
[実験番号で実行するツール](../tools/reproduce.py)は、その実験に必要な入力だけを一時ディレクトリにコピーし、その実験の出力を最初から生成します。収録CSVの各セルと文字列で照合し、不一致なら最初に異なる行・列と値を表示します。元のCSVには書き込みません。

```sh
python -m pip install -r requirements.txt
python -m unittest test_lab
python tools/reproduce.py 1
```

番号を置き換えると別の実験を選べます。複数の出力があればすべて比較します。既定では図を省き、CSVの改行コードと引用符の有無は区別しません。丸めによる差も報告します。終了コードは一致が0、不一致が1、実行エラーが2です。

再計算したファイルを手元に残す場合は `--keep` で新規ディレクトリを指定してください。例えば実験06で図も作るには次を実行します。図の内容は自動比較の対象外です。

```sh
python -m pip install matplotlib
python tools/reproduce.py 6 --keep run-06 --figures
```

実験ページに図がある場合、`--figures` は再計算した表から図を生成します。追試と初回を比較する実験198、208、241では、初回の収録表も読み込みます。
計算を省いて収録表から図だけを作る場合には `--figures-only` と `--keep` を組み合わせます。
次の例では実験207の図を `fig-207/energy_gate.png` に生成します。日本語の図には Noto Sans CJK JP が必要です。

```sh
python tools/reproduce.py 207 --figures-only --keep fig-207
```

いずれの方法でも元の PNG は上書きしません。生成ファイルの名前と PNG の識別子を確認します。
`--figures-only` は数値の再検証を行いません。図がない番号を指定したときは、計算を始める前にお知らせします。

### 収録した図と比較する

[図の照合ツール](../tools/verify_figures.py)は収録表を使い、一時ディレクトリに画像を生成して元の PNG とバイト単位で比較します。
指定した実験の図をすべて確認し、番号を省くと[追試の比較図](replications.md)も含めて照合します。収録表と画像は書き換えません。

```sh
python tools/verify_figures.py 216 230
python tools/verify_figures.py
```

作図には Matplotlib 3.10.8 と Noto Sans CJK JP を使いました。フォント、描画ライブラリや PNG の付加情報が違うと、同じ数値でもバイト列が変わることがあります。
その場合は `--figures-only` で出力して比較してください。実験の再実行と CSV の照合は上の手順で別に行います。

## 実験129〜256の収録時に確認したこと

[実験256までの結果が揃った版](https://github.com/Unjuno/nano-architecture-lab/tree/c9147c377e27e6bbe05851d745e884beb1a7175f)で次の検査を行いました。
Python 3.12.14、NumPy 2.3.5、SciPy 1.17.0、Matplotlib 3.10.8 を使用しました。

|範囲|確認した結果|リポジトリのルートで実行するコマンド|
|---|---|---|
|実験129〜160|32件の集計表1,431行の整合性を確認|`python tools/verify_output_summaries.py`|
|実験161〜196、208、241|38件のシード別の表から239区間が再現|`python tools/verify_legacy_pairs.py`|
|実験197〜256のうち208と241を除く|58件のシード別の表から5,876個の95%同時区間が再現|`python tools/verify_seed_report.py --marked`|
|結果検索|128件、7,631区間の一覧が収録版と一致|`python tools/result_browser.py`|
|図|収録表から作り直した59枚が一致|`python tools/verify_figures.py`|
|リポジトリ全体|1,178件のテストがすべて成功|`python -m unittest discover`|

計算時は `OPENBLAS_NUM_THREADS=1` を設定しました。ここでの検算には、すでに収録した表を使っています。
[元のシミュレーションからの再実行](replication_audit.md)では、別途、結果のCSVを置かずに計算して全セルを照合しています。

## 評価標本の重複と選択

[評価シードの照合記録](seed_audit.md)は、実験129以降の各評価範囲と比較表の行数を示します。
`python tools/seed_audit.py` でプログラムの定義と公開した表を再照合できます。実験結果を追加した後は `--write` で記録を更新できます。
データを最初から生成し直した実験については、[再計算の記録](replication_audit.md)を参照してください。

## 実験129〜160の集計表を検算する

[出力の混合比に関する結果](output_results.md)の初期32件は、集計表を保存しています。
`python tools/verify_output_summaries.py` は1,431行を読み、129〜148では持続変化と一時変化の差、
4分割と全体平均の関係、同時区間85個の対称性と実験内で共通の倍率を照合します。
149〜160ではゲートの強弱別の差や、一次項と二次項の和などを検算します。
分母が群や区分で変わる比率は4分割の単純平均と照合しません。
この処理ではシード別の値や復元抽出を再現できません。元の実験から再計算するには `python tools/reproduce.py 129` のように番号を指定します。

## 実験161〜196、208、241の比較表から区間を検算する

[共通シードの照合ツール](../tools/verify_legacy_pairs.py)は、実験161〜196、208、241の38件で収録した239区間を再計算します。
シミュレーションに戻らず、公開済みの比較表の各シードを同じ重みで抽出します。番号を省くと38件すべてが対象です。

```sh
OPENBLAS_NUM_THREADS=1 python tools/verify_legacy_pairs.py
OPENBLAS_NUM_THREADS=1 python tools/verify_legacy_pairs.py 196 208 241
```

- 復元抽出は各20,000回です。実験161と162は実験149、166は165、169は168と同じ抽出用シードを使い、ほかは実験番号を使います。
- 通常の区間は平均の2.5、97.5百分位です。実験167の条件付きの大きさは抽出ごとの平均改善量を平均改善頻度で割ります。
- 実験170の2比較は標準化せず、平均からのずれの絶対値の最大を使います。実験208と241の主比較は百分位を使います。208の副次4比較と241の副次8比較は、実験ごとに最大絶対標準化偏差を使います。
- シード番号と対象件数、掲載した平均または差、区間の両端を確認します。数値の相対許容差は10⁻¹⁰、絶対許容差は10⁻¹⁸です。記述用の行に区間がないことも確認します。

この照合でシードの選び方や元の行からの集計までは確かめられません。
実験[196](../tools/verify_paired_width.py)、[208](../tools/verify_width_selection.py)、[241](../tools/verify_transfer_width.py)では、行ごとの係数から配分と差も再計算できます。
[記録済みの再実行](replication_audit.md)では、元の入力表から各実験の出力を再生成して照合しています。

## 収録したシード別の差から同時区間を検算する

[同時区間の照合ツール](../tools/verify_seed_report.py)は、シミュレーションを再実行せず、
シードごとの主比較の差から平均、標準誤差、95%同時区間の両端、共通の係数を再計算します。以下は実験217だけ、複数の番号、指定値実験の全件の順です。

```sh
OPENBLAS_NUM_THREADS=1 python tools/verify_seed_report.py --experiment 217
OPENBLAS_NUM_THREADS=1 python tools/verify_seed_report.py --experiment 197 216 219
OPENBLAS_NUM_THREADS=1 python tools/verify_seed_report.py --marked
```

対象は結果を収録した実験197以降の指定値実験です。過去の割当方法を追試する実験208と241は別形式なので含めません。
番号から比較表と評価範囲を取得し、シードの順番を確認します。実験219は分母を共有した32系列を1組として再抽出します。
実験197では比較表に同居する各方式の誤差と差の列の整合性も確認します。

各実験で復元抽出を20,000回行い、数値は相対許容差10⁻⁹、絶対許容差10⁻¹⁴で照合します。
同時区間は実験ごとに作り、複数の実験の主比較を合わせて1つの区間群にすることはありません。
この方法ではシード別の値そのものや時点別の記述統計は再生成しません。元のシミュレーションから検証するには `tools/reproduce.py` を使ってください。

## 同時区間の計算

[同時区間の実装](../paired_intervals.py)は、1回の復元抽出で全比較に同じシードの並びを使います。
`count_repeats=True` の場合はシードごとの抽出回数を数え、各シードの寄与をその回数だけ加重します。
復元抽出の対象と乱数の並びは同じです。計算中に抽出数 × シード数 × 比較数の配列を作る必要がなくなります。
加算順序で下位桁が変わるので、従来の実験は元の計算順序のまま再現します。

実験207の40比較と実験209の80比較を、この方法でも20,000回ずつ復元抽出して比較しました。
平均、標準誤差、区間端点と共通の係数の最大絶対差は、それぞれ約2.31 × 10⁻¹⁴、約8.44 × 10⁻¹⁵でした。
[単体テスト](../test_paired_intervals.py)で定数列や異なる桁の値、抽出の分割数を変えた場合も照合しています。

## 全実験のコマンド

以下は収録済みの CSV や図を同名で再生成します。全件の実行には長時間を要します。
数値ライブラリと浮動小数点の丸めにより、環境間で下位桁が異なる場合があります。

```sh
python -m pip install -r requirements.txt
python -m unittest -v
python lab.py > results.csv
python shrink.py > shrink.csv
python sequence.py > sequence.csv
python capacity.py > capacity.csv
python online.py > online.csv
python online.py --holdout > online_holdout.csv
python order_bias.py > order_bias.csv
python order_bias.py --holdout > order_holdout.csv
python forced_tail.py > forced_tail.csv
python forced_tail.py --holdout > tail_holdout.csv
python attenuation.py > attenuation.csv
python attenuation.py --holdout > attenuation_holdout.csv
python confirm_output.py > confirm_output.csv
python direction.py > direction.csv
python direction.py --holdout > direction_holdout.csv
python isotropic.py > isotropic.csv
python beta_schedule.py > beta_schedule.csv
python beta_resolution.py > beta_resolution.csv
python age_gate.py > age_gate.csv
python age_adapt.py > age_adapt.csv
python key_pairs.py > key_pairs.csv
python key_pairs.py --holdout > key_pairs_holdout.csv
python key_chain.py > key_chain.csv
python key_chain.py --holdout > chain_holdout.csv
python key_switch.py > key_switch.csv
python key_switch.py --holdout > switch_holdout.csv
python switch_power.py > switch_power.csv
python compressed_power.py > compressed_power.csv
python compressed_power.py --holdout > compressed_holdout.csv
python moment_power.py > moment_power.csv
python blend_power.py > blend_weights.csv
python blend_power.py --weights blend_weights.csv > blend_holdout.csv
python blend_control.py > blend_control.csv
python reuse_gate.py > reuse_gate.csv
python reuse_gate.py --holdout > reuse_holdout.csv
python cross_readout.py > cross_readout.csv
python partition_gate.py > partition_gate.csv
python partition_gate.py --holdout > partition_holdout.csv
python prior_control.py > prior_control.csv
python cap_order.py > cap_order.csv
python cap_order.py --holdout > cap_holdout.csv
python cap_power.py > cap_power.csv
python gain_transfer.py > gain_transfer.csv
python gain_control.py > gain_control.csv
python adaptive_gain.py > adaptive_gain.csv
python adaptive_gain.py --holdout > adaptive_holdout.csv
python gain_allocation.py > gain_allocation.csv
python rank_gain.py > rank_gain.csv
python rank_gain.py --holdout > rank_holdout.csv
python rank_floor.py > rank_floor.csv
python rank_shift.py > rank_shift.csv
python rank_shift.py --holdout > shift_holdout.csv
python rank_window.py > rank_window.csv
python dual_rank.py > dual_rank.csv
python dual_rank.py --selection dual_rank.csv > dual_holdout.csv
python dual_rank.py --stress > dual_stress.csv
python gain_interval.py > gain_interval.csv
python gain_interval.py --holdout > interval_holdout.csv
python tier_gain.py > tier_gain.csv
python tier_gain.py --holdout > tier_holdout.csv
python timing_gate.py > timing_gate.csv
python timing_gate.py --holdout > timing_holdout.csv
python timing_mix.py > timing_mix.csv
python trend_gain.py > trend_gain.csv
python trend_gain.py --selection trend_gain.csv > trend_holdout.csv
python trend_gain.py --selection trend_gain.csv --confirm > trend_confirm.csv
python high_corr.py > high_corr.csv
python high_corr.py --holdout > high_holdout.csv
python high_bypass.py > high_bypass.csv
python high_bypass.py --low > high_low.csv
python corr_range.py > corr_range.csv
python corr_range.py --holdout > corr_holdout.csv
python corr_guard.py > corr_guard.csv
python hysteresis.py > hysteresis.csv
python hysteresis.py --holdout > hysteresis_holdout.csv
python hysteresis.py --guarded > hysteresis_guard.csv
python freeze_gate.py > freeze_gate.csv
python freeze_gate.py --holdout > freeze_holdout.csv
python replay_gate.py > replay_gate.csv
python dim_hysteresis.py > dim_hysteresis.csv
python dim_hysteresis.py --holdout > dim_holdout.csv
python dim_initial.py > dim_initial.csv
python dimension_shift.py > dimension_shift.csv
python dimension_shift.py --holdout > dimension_holdout.csv
python shift_targets.py > shift_targets.csv
python shift_union.py > shift_union.csv
python persistent_gain.py > persistent_gain.csv
python persistent_gain.py --holdout > persistent_holdout.csv
python partial_gain.py > partial_gain.csv
python disjoint_gain.py > disjoint_gain.csv
python disjoint_gain.py --holdout > disjoint_holdout.csv
python confirm_age.py > confirm_age.csv
python lag_gain.py > lag_gain.csv
python lag_gain.py --selection lag_gain.csv > lag_holdout.csv
python lag_assignment.py < lag_gain.csv > lag_assignment.csv
OPENBLAS_NUM_THREADS=1 python lag_trend.py > lag_trend.csv
OPENBLAS_NUM_THREADS=1 python lag_quota.py > lag_quota.csv
OPENBLAS_NUM_THREADS=1 python read_power.py > read_power.csv
OPENBLAS_NUM_THREADS=1 python power_threshold.py > power_threshold.csv
OPENBLAS_NUM_THREADS=1 python power_ablation.py > power_ablation.csv
OPENBLAS_NUM_THREADS=1 python power_precision.py > power_precision.csv
OPENBLAS_NUM_THREADS=1 python value_power.py > value_power.csv
OPENBLAS_NUM_THREADS=1 python correlated_power.py > correlated_power.csv
OPENBLAS_NUM_THREADS=1 python value_sign.py > value_sign.csv
OPENBLAS_NUM_THREADS=1 python value_switch.py > value_switch.csv
OPENBLAS_NUM_THREADS=1 python query_sign.py > query_sign.csv
OPENBLAS_NUM_THREADS=1 python sign_alignment.py > sign_alignment.csv
OPENBLAS_NUM_THREADS=1 python sign_memory.py > sign_memory.csv
OPENBLAS_NUM_THREADS=1 python sign_noise.py > sign_noise.csv
OPENBLAS_NUM_THREADS=1 python sign_mixture.py > sign_mixture.csv
OPENBLAS_NUM_THREADS=1 python sign_capacity.py > sign_capacity.csv
OPENBLAS_NUM_THREADS=1 python sign_buffer.py > sign_buffer.csv
OPENBLAS_NUM_THREADS=1 python sign_transfer.py > sign_transfer.csv
OPENBLAS_NUM_THREADS=1 python decay_buffer.py > decay_buffer.csv
OPENBLAS_NUM_THREADS=1 python tail_scale.py > tail_scale.csv
OPENBLAS_NUM_THREADS=1 python tail_scale.py --selection tail_scale.csv > tail_scale_holdout.csv
OPENBLAS_NUM_THREADS=1 python tail_switch.py < tail_scale.csv > tail_switch.csv
OPENBLAS_NUM_THREADS=1 python block_scale.py < tail_scale.csv > block_scale.csv
OPENBLAS_NUM_THREADS=1 python block_transfer.py < tail_scale.csv > block_transfer.csv
OPENBLAS_NUM_THREADS=1 python block_strength.py < tail_scale.csv > block_strength.csv
OPENBLAS_NUM_THREADS=1 python block_fallback.py < tail_scale.csv > block_fallback.csv
OPENBLAS_NUM_THREADS=1 python block_energy.py < tail_scale.csv > block_energy.csv
OPENBLAS_NUM_THREADS=1 python block_interpolate.py < tail_scale.csv > block_interpolate.csv
OPENBLAS_NUM_THREADS=1 python block_quantize.py < tail_scale.csv > block_quantize.csv
OPENBLAS_NUM_THREADS=1 python block_budget.py < tail_scale.csv > block_budget.csv
OPENBLAS_NUM_THREADS=1 python block_codebook.py < tail_scale.csv > block_codebook.csv
OPENBLAS_NUM_THREADS=1 python block_codebook.py --calibration block_codebook.csv < tail_scale.csv > block_codebook_holdout.csv
OPENBLAS_NUM_THREADS=1 python key_codebook.py < tail_scale.csv > key_codebook.csv
OPENBLAS_NUM_THREADS=1 python key_codebook.py --calibration key_codebook.csv < tail_scale.csv > key_codebook_holdout.csv
OPENBLAS_NUM_THREADS=1 python key_levels.py < tail_scale.csv > key_levels.csv
OPENBLAS_NUM_THREADS=1 python key_levels.py --calibration key_levels.csv < tail_scale.csv > key_levels_holdout.csv
OPENBLAS_NUM_THREADS=1 python key_refit.py < tail_scale.csv > key_refit.csv
OPENBLAS_NUM_THREADS=1 python minimax_levels.py < tail_scale.csv > minimax_levels.csv
OPENBLAS_NUM_THREADS=1 python minimax_levels.py --calibration minimax_levels.csv --split minimax_split.csv < tail_scale.csv > minimax_holdout.csv
OPENBLAS_NUM_THREADS=1 python minimax_levels.py --calibration minimax_levels.csv --recheck --split minimax_recheck_split.csv < tail_scale.csv > minimax_recheck.csv
OPENBLAS_NUM_THREADS=1 python phase_levels.py < tail_scale.csv > phase_levels.csv
OPENBLAS_NUM_THREADS=1 python phase_levels.py --calibration phase_levels.csv < tail_scale.csv > phase_holdout.csv
OPENBLAS_NUM_THREADS=1 python phase_alignment.py phase_levels.csv < tail_scale.csv > phase_alignment.csv
OPENBLAS_NUM_THREADS=1 python recent_levels.py recent_comparison.csv < tail_scale.csv > recent_levels.csv
OPENBLAS_NUM_THREADS=1 python neighbor_levels.py < tail_scale.csv > neighbor_levels.csv
OPENBLAS_NUM_THREADS=1 python neighbor_period.py < tail_scale.csv > neighbor_period.csv
OPENBLAS_NUM_THREADS=1 python neighbor_gate.py phase_levels.csv neighbor_gate_period.csv < tail_scale.csv > neighbor_gate.csv
OPENBLAS_NUM_THREADS=1 python gate_strength.py phase_levels.csv < tail_scale.csv > gate_strength.csv
OPENBLAS_NUM_THREADS=1 python alternating_gate.py phase_levels.csv < tail_scale.csv > alternating_gate.csv
OPENBLAS_NUM_THREADS=1 python parity_gate.py phase_levels.csv < tail_scale.csv > parity_gate.csv
OPENBLAS_NUM_THREADS=1 python gate_variance.py phase_levels.csv < tail_scale.csv > gate_variance.csv
OPENBLAS_NUM_THREADS=1 python conditional_gate.py phase_levels.csv < tail_scale.csv > conditional_gate.csv
OPENBLAS_NUM_THREADS=1 python conditional_gate.py phase_levels.csv --recheck < tail_scale.csv > conditional_gate_recheck.csv
OPENBLAS_NUM_THREADS=1 python parity_threshold.py phase_levels.csv parity_attribution.csv < tail_scale.csv > parity_threshold.csv
OPENBLAS_NUM_THREADS=1 python parity_votes.py phase_levels.csv < tail_scale.csv > parity_votes.csv
OPENBLAS_NUM_THREADS=1 python parity_shift.py phase_levels.csv < tail_scale.csv > parity_shift.csv
OPENBLAS_NUM_THREADS=1 python parity_trim.py phase_levels.csv < tail_scale.csv > parity_trim.csv
OPENBLAS_NUM_THREADS=1 python gate_reach.py phase_levels.csv gate_reach_age.csv < tail_scale.csv > gate_reach.csv
OPENBLAS_NUM_THREADS=1 python tail_intervention.py phase_levels.csv < tail_scale.csv > tail_intervention.csv
OPENBLAS_NUM_THREADS=1 python tail_intervention.py phase_levels.csv --recheck < tail_scale.csv > tail_recheck.csv
OPENBLAS_NUM_THREADS=1 python rank_intervention.py phase_levels.csv rank_direction.csv < tail_scale.csv > rank_intervention.csv
OPENBLAS_NUM_THREADS=1 python rank_limits.py phase_levels.csv gate_rank.csv > rank_limits.csv < tail_scale.csv
OPENBLAS_NUM_THREADS=1 python local_veto.py phase_levels.csv local_table.csv pooled_table.csv pooled_veto.csv < tail_scale.csv > local_veto.csv
OPENBLAS_NUM_THREADS=1 python position_veto.py phase_levels.csv position_table.csv position_reversal.csv < tail_scale.csv > position_veto.csv
OPENBLAS_NUM_THREADS=1 python correlation_veto.py phase_levels.csv correlation_limits.csv < tail_scale.csv > correlation_veto.csv
OPENBLAS_NUM_THREADS=1 python consensus_veto.py phase_levels.csv consensus_outcomes.csv < tail_scale.csv > consensus_veto.csv
OPENBLAS_NUM_THREADS=1 python margin_rank.py phase_levels.csv < tail_scale.csv > margin_rank.csv
OPENBLAS_NUM_THREADS=1 python shrink_rank.py phase_levels.csv < tail_scale.csv > shrink_rank.csv
OPENBLAS_NUM_THREADS=1 python confirm_rank.py phase_levels.csv < tail_scale.csv > confirm_rank.csv
OPENBLAS_NUM_THREADS=1 python gain_fraction.py phase_levels.csv < tail_scale.csv > gain_fraction.csv
OPENBLAS_NUM_THREADS=1 python switch_fraction.py phase_levels.csv < tail_scale.csv > switch_fraction.csv
OPENBLAS_NUM_THREADS=1 python route_shift.py > route_shift.csv
OPENBLAS_NUM_THREADS=1 python route_window.py > route_window.csv
OPENBLAS_NUM_THREADS=1 python route_duration.py > route_duration.csv
OPENBLAS_NUM_THREADS=1 python duration_boundary.py > duration_boundary.csv
OPENBLAS_NUM_THREADS=1 python route_exponent.py > route_exponent.csv
OPENBLAS_NUM_THREADS=1 python exponent_boundary.py > exponent_boundary.csv
OPENBLAS_NUM_THREADS=1 python routed_loss.py phase_levels.csv < tail_scale.csv > routed_loss.csv
OPENBLAS_NUM_THREADS=1 python route_polarity.py phase_levels.csv < tail_scale.csv > route_polarity.csv
OPENBLAS_NUM_THREADS=1 python correction_curve.py phase_levels.csv < tail_scale.csv > correction_curve.csv
OPENBLAS_NUM_THREADS=1 python recent_strength.py phase_levels.csv < tail_scale.csv > recent_strength.csv
OPENBLAS_NUM_THREADS=1 python history_conflict.py phase_levels.csv < tail_scale.csv > history_conflict.csv
OPENBLAS_NUM_THREADS=1 python readout_strength.py phase_levels.csv < tail_scale.csv > readout_strength.csv
OPENBLAS_NUM_THREADS=1 python neighbor_read.py phase_levels.csv < tail_scale.csv > neighbor_read.csv
OPENBLAS_NUM_THREADS=1 python fit_neighbor.py phase_levels.csv neighbor_coefficients.csv < tail_scale.csv > fit_neighbor.csv
OPENBLAS_NUM_THREADS=1 python cap_neighbor.py phase_levels.csv cap_stability.csv < tail_scale.csv > cap_neighbor.csv
OPENBLAS_NUM_THREADS=1 python redraw_neighbor.py phase_levels.csv redraw_slopes.csv < tail_scale.csv > redraw_neighbor.csv
OPENBLAS_NUM_THREADS=1 python centered_read.py phase_levels.csv redraw_slopes.csv < tail_scale.csv > centered_read.csv
OPENBLAS_NUM_THREADS=1 python replicate_read.py phase_levels.csv redraw_slopes.csv < tail_scale.csv > replicate_read.csv
OPENBLAS_NUM_THREADS=1 python shrink_read.py phase_levels.csv redraw_slopes.csv shrink_multiplier.csv half_read.csv < tail_scale.csv > shrink_read.csv
OPENBLAS_NUM_THREADS=1 python switch_fit.py phase_levels.csv redraw_slopes.csv switch_multiplier.csv switch_previous.csv < tail_scale.csv > switch_fit.csv
OPENBLAS_NUM_THREADS=1 python boundary_fit.py phase_levels.csv redraw_slopes.csv boundary_multiplier.csv < tail_scale.csv > boundary_fit.csv
OPENBLAS_NUM_THREADS=1 python linear_read.py phase_levels.csv redraw_slopes.csv < tail_scale.csv > linear_read.csv
OPENBLAS_NUM_THREADS=1 python replicate_linear.py phase_levels.csv redraw_slopes.csv linear_joint.csv < tail_scale.csv > replicate_linear.csv
OPENBLAS_NUM_THREADS=1 python mix_read.py phase_levels.csv redraw_slopes.csv mix_weight.csv < tail_scale.csv > mix_read.csv
OPENBLAS_NUM_THREADS=1 python cosine_window.py phase_levels.csv < tail_scale.csv > cosine_window.csv
OPENBLAS_NUM_THREADS=1 python split_moments.py phase_levels.csv < tail_scale.csv > split_moments.csv
OPENBLAS_NUM_THREADS=1 python quantized_history.py phase_levels.csv < tail_scale.csv > quantized_history.csv
OPENBLAS_NUM_THREADS=1 python sign_history.py phase_levels.csv sign_amplitude.csv < tail_scale.csv > sign_history.csv
OPENBLAS_NUM_THREADS=1 python block_amplitude.py phase_levels.csv block_levels.csv < tail_scale.csv > block_amplitude.csv
OPENBLAS_NUM_THREADS=1 python amplitude_layout.py phase_levels.csv block_levels.csv < tail_scale.csv > amplitude_layout.csv
OPENBLAS_NUM_THREADS=1 python layout_cost.py phase_levels.csv block_levels.csv layout_previous.csv layout_cost.csv < tail_scale.csv
OPENBLAS_NUM_THREADS=1 python layout_midpoint.py phase_levels.csv block_levels.csv < tail_scale.csv > layout_midpoint.csv
OPENBLAS_NUM_THREADS=1 python layout_weight.py phase_levels.csv block_levels.csv layout_coefficients.csv < tail_scale.csv > layout_weight.csv
OPENBLAS_NUM_THREADS=1 python route_headroom.py phase_levels.csv block_levels.csv redraw_slopes.csv route_overlap.csv < tail_scale.csv > route_headroom.csv
OPENBLAS_NUM_THREADS=1 python route_threshold.py phase_levels.csv block_levels.csv redraw_slopes.csv route_cut.csv route_capture.csv < tail_scale.csv > route_threshold.csv
OPENBLAS_NUM_THREADS=1 python direction_threshold.py phase_levels.csv block_levels.csv redraw_slopes.csv direction_cuts.csv < tail_scale.csv > direction_threshold.csv
OPENBLAS_NUM_THREADS=1 python clipped_threshold.py phase_levels.csv block_levels.csv redraw_slopes.csv clipped_cuts.csv < tail_scale.csv > clipped_threshold.csv
OPENBLAS_NUM_THREADS=1 python route_midpoint.py phase_levels.csv block_levels.csv redraw_slopes.csv direction_cuts.csv < tail_scale.csv > route_midpoint.csv
OPENBLAS_NUM_THREADS=1 python one_way_mix.py phase_levels.csv block_levels.csv redraw_slopes.csv < tail_scale.csv > one_way_mix.csv
OPENBLAS_NUM_THREADS=1 python weak_attenuation.py phase_levels.csv block_levels.csv redraw_slopes.csv < tail_scale.csv > weak_attenuation.csv
OPENBLAS_NUM_THREADS=1 python weak_zero.py phase_levels.csv block_levels.csv redraw_slopes.csv < tail_scale.csv > weak_zero.csv
OPENBLAS_NUM_THREADS=1 python strong_double.py phase_levels.csv block_levels.csv < tail_scale.csv > strong_double.csv
OPENBLAS_NUM_THREADS=1 python bounded_gain.py phase_levels.csv block_levels.csv < tail_scale.csv > bounded_gain.csv
OPENBLAS_NUM_THREADS=1 python fitted_gain.py phase_levels.csv block_levels.csv gain_fit.csv < tail_scale.csv > fitted_gain.csv
OPENBLAS_NUM_THREADS=1 python rescore_gain.py phase_levels.csv block_levels.csv gain_fit.csv < tail_scale.csv > rescore_gain.csv
OPENBLAS_NUM_THREADS=1 python gain_midpoint.py phase_levels.csv block_levels.csv gain_fit.csv < tail_scale.csv > gain_midpoint.csv
OPENBLAS_NUM_THREADS=1 python individual_gain.py phase_levels.csv block_levels.csv gain_fit.csv < tail_scale.csv > individual_gain.csv
OPENBLAS_NUM_THREADS=1 python retained_gain.py phase_levels.csv block_levels.csv gain_fit.csv < tail_scale.csv > retained_gain.csv
OPENBLAS_NUM_THREADS=1 python fixed_reduction.py phase_levels.csv block_levels.csv gain_fit.csv < tail_scale.csv > fixed_reduction.csv
OPENBLAS_NUM_THREADS=1 python replicate_gain.py phase_levels.csv block_levels.csv gain_fit.csv < tail_scale.csv > replicate_gain.csv
OPENBLAS_NUM_THREADS=1 python half_reduction.py phase_levels.csv block_levels.csv gain_fit.csv < tail_scale.csv > half_reduction.csv
OPENBLAS_NUM_THREADS=1 python midpoint_control.py phase_levels.csv block_levels.csv gain_fit.csv < tail_scale.csv > midpoint_control.csv
OPENBLAS_NUM_THREADS=1 python combined_gain.py phase_levels.csv block_levels.csv gain_fit.csv < tail_scale.csv > combined_gain.csv
OPENBLAS_NUM_THREADS=1 python three_levels.py phase_levels.csv block_levels.csv gain_fit.csv combined_gain.csv < tail_scale.csv > three_levels.csv
OPENBLAS_NUM_THREADS=1 python selective_boost.py phase_levels.csv block_levels.csv gain_fit.csv < tail_scale.csv > selective_boost.csv
OPENBLAS_NUM_THREADS=1 python fit_top_gain.py phase_levels.csv block_levels.csv gain_fit.csv top_fit.csv < tail_scale.csv > fit_top_gain.csv
OPENBLAS_NUM_THREADS=1 python saturated_midpoint.py phase_levels.csv block_levels.csv gain_fit.csv top_fit.csv < tail_scale.csv > saturated_midpoint.csv
OPENBLAS_NUM_THREADS=1 python output_mixture.py phase_levels.csv block_levels.csv gain_fit.csv top_fit.csv mixture_fit.csv mixture_sensitivity.csv < tail_scale.csv > output_mixture.csv
OPENBLAS_NUM_THREADS=1 python slope_mixture.py phase_levels.csv block_levels.csv gain_fit.csv top_fit.csv slope_fit.csv < tail_scale.csv > slope_mixture.csv
OPENBLAS_NUM_THREADS=1 python shrink_slope.py phase_levels.csv block_levels.csv gain_fit.csv top_fit.csv slope_fit.csv < tail_scale.csv > shrink_slope.csv
OPENBLAS_NUM_THREADS=1 python steep_only.py phase_levels.csv block_levels.csv gain_fit.csv top_fit.csv slope_fit.csv < tail_scale.csv > steep_only.csv
OPENBLAS_NUM_THREADS=1 python gate_shrink.py phase_levels.csv block_levels.csv gain_fit.csv top_fit.csv slope_fit.csv gate_threshold.csv < tail_scale.csv > gate_shrink.csv
OPENBLAS_NUM_THREADS=1 python prefix_gate.py phase_levels.csv block_levels.csv gain_fit.csv top_fit.csv slope_fit.csv prefix_threshold.csv < tail_scale.csv > prefix_gate.csv
OPENBLAS_NUM_THREADS=1 python low_prefix.py phase_levels.csv block_levels.csv gain_fit.csv top_fit.csv slope_fit.csv prefix_threshold.csv < tail_scale.csv > low_prefix.csv
OPENBLAS_NUM_THREADS=1 python gate_agreement.py phase_levels.csv block_levels.csv gain_fit.csv top_fit.csv slope_fit.csv prefix_threshold.csv < tail_scale.csv > gate_agreement.csv
OPENBLAS_NUM_THREADS=1 python gate_raise.py phase_levels.csv block_levels.csv gain_fit.csv top_fit.csv slope_fit.csv prefix_threshold.csv < tail_scale.csv > gate_raise.csv
OPENBLAS_NUM_THREADS=1 python replicate_two_way.py phase_levels.csv block_levels.csv gain_fit.csv top_fit.csv slope_fit.csv prefix_threshold.csv < tail_scale.csv > replicate_two_way.csv
OPENBLAS_NUM_THREADS=1 python full_gate_direction.py phase_levels.csv block_levels.csv gain_fit.csv top_fit.csv slope_fit.csv prefix_threshold.csv < tail_scale.csv > full_gate_direction.csv
OPENBLAS_NUM_THREADS=1 python weak_gate_raise.py phase_levels.csv block_levels.csv gain_fit.csv top_fit.csv slope_fit.csv prefix_threshold.csv < tail_scale.csv > weak_gate_raise.csv
OPENBLAS_NUM_THREADS=1 python gate_endpoint.py phase_levels.csv block_levels.csv gain_fit.csv top_fit.csv slope_fit.csv prefix_threshold.csv < tail_scale.csv > gate_endpoint.csv
OPENBLAS_NUM_THREADS=1 python replicate_endpoint.py phase_levels.csv block_levels.csv gain_fit.csv top_fit.csv slope_fit.csv prefix_threshold.csv < tail_scale.csv > replicate_endpoint.csv
OPENBLAS_NUM_THREADS=1 python direction_control.py phase_levels.csv block_levels.csv gain_fit.csv top_fit.csv slope_fit.csv prefix_threshold.csv < tail_scale.csv > direction_control.csv
OPENBLAS_NUM_THREADS=1 python key_direction.py phase_levels.csv block_levels.csv gain_fit.csv top_fit.csv slope_fit.csv prefix_threshold.csv < tail_scale.csv > key_direction.csv
OPENBLAS_NUM_THREADS=1 python rounded_keys.py phase_levels.csv block_levels.csv gain_fit.csv top_fit.csv slope_fit.csv prefix_threshold.csv < tail_scale.csv > rounded_keys.csv
OPENBLAS_NUM_THREADS=1 python shifted_keys.py phase_levels.csv block_levels.csv gain_fit.csv top_fit.csv slope_fit.csv prefix_threshold.csv < tail_scale.csv > shifted_keys.csv
OPENBLAS_NUM_THREADS=1 python paired_origins.py phase_levels.csv block_levels.csv gain_fit.csv top_fit.csv slope_fit.csv prefix_threshold.csv < tail_scale.csv > paired_origins.csv
OPENBLAS_NUM_THREADS=1 python tie_gate.py phase_levels.csv block_levels.csv gain_fit.csv top_fit.csv slope_fit.csv prefix_threshold.csv < tail_scale.csv > tie_gate.csv
OPENBLAS_NUM_THREADS=1 python strong_direction.py phase_levels.csv block_levels.csv gain_fit.csv top_fit.csv slope_fit.csv prefix_threshold.csv < tail_scale.csv > strong_direction.csv
OPENBLAS_NUM_THREADS=1 python pulse_groups.py phase_levels.csv block_levels.csv gain_fit.csv top_fit.csv slope_fit.csv prefix_threshold.csv < tail_scale.csv > pulse_groups.csv
OPENBLAS_NUM_THREADS=1 python pulse_curvature.py phase_levels.csv block_levels.csv gain_fit.csv top_fit.csv slope_fit.csv prefix_threshold.csv < tail_scale.csv > pulse_curvature.csv
OPENBLAS_NUM_THREADS=1 python curvature_replication.py phase_levels.csv block_levels.csv gain_fit.csv top_fit.csv slope_fit.csv prefix_threshold.csv < tail_scale.csv > curvature_replication.csv
OPENBLAS_NUM_THREADS=1 python curvature_clip.py phase_levels.csv block_levels.csv gain_fit.csv top_fit.csv slope_fit.csv prefix_threshold.csv < tail_scale.csv > curvature_clip.csv
OPENBLAS_NUM_THREADS=1 python free_displacement.py phase_levels.csv block_levels.csv gain_fit.csv top_fit.csv slope_fit.csv prefix_threshold.csv < tail_scale.csv > free_displacement.csv
OPENBLAS_NUM_THREADS=1 python free_mass.py phase_levels.csv block_levels.csv gain_fit.csv top_fit.csv slope_fit.csv prefix_threshold.csv < tail_scale.csv > free_mass.csv
OPENBLAS_NUM_THREADS=1 python positive_mass.py phase_levels.csv block_levels.csv gain_fit.csv top_fit.csv slope_fit.csv prefix_threshold.csv < tail_scale.csv > positive_mass.csv
OPENBLAS_NUM_THREADS=1 python free_coefficient.py phase_levels.csv block_levels.csv gain_fit.csv top_fit.csv slope_fit.csv prefix_threshold.csv < tail_scale.csv > free_coefficient.csv
OPENBLAS_NUM_THREADS=1 python equal_rows.py phase_levels.csv block_levels.csv gain_fit.csv top_fit.csv slope_fit.csv prefix_threshold.csv < tail_scale.csv > equal_rows.csv
OPENBLAS_NUM_THREADS=1 python equal_seeds.py phase_levels.csv block_levels.csv gain_fit.csv top_fit.csv slope_fit.csv prefix_threshold.csv < tail_scale.csv > equal_seeds.csv
OPENBLAS_NUM_THREADS=1 python common_seeds.py phase_levels.csv block_levels.csv gain_fit.csv top_fit.csv slope_fit.csv prefix_threshold.csv < tail_scale.csv > common_seeds.csv
OPENBLAS_NUM_THREADS=1 python seed_selection.py phase_levels.csv block_levels.csv gain_fit.csv top_fit.csv slope_fit.csv prefix_threshold.csv < tail_scale.csv > seed_selection.csv
OPENBLAS_NUM_THREADS=1 python common_replication.py phase_levels.csv block_levels.csv gain_fit.csv top_fit.csv slope_fit.csv prefix_threshold.csv common_pairs.csv < tail_scale.csv > common_replication.csv
OPENBLAS_NUM_THREADS=1 python paired_sign.py phase_levels.csv block_levels.csv gain_fit.csv top_fit.csv slope_fit.csv prefix_threshold.csv sign_pairs.csv < tail_scale.csv > paired_sign.csv
OPENBLAS_NUM_THREADS=1 python row_wins.py phase_levels.csv block_levels.csv gain_fit.csv top_fit.csv slope_fit.csv prefix_threshold.csv row_win_pairs.csv < tail_scale.csv > row_wins.csv
OPENBLAS_NUM_THREADS=1 python win_contrast.py phase_levels.csv block_levels.csv gain_fit.csv top_fit.csv slope_fit.csv prefix_threshold.csv win_contrast_pairs.csv < tail_scale.csv > win_contrast.csv
OPENBLAS_NUM_THREADS=1 python paired_output_loss.py phase_levels.csv block_levels.csv gain_fit.csv top_fit.csv slope_fit.csv prefix_threshold.csv output_loss_pairs.csv < tail_scale.csv > paired_output_loss.csv
OPENBLAS_NUM_THREADS=1 python absolute_output_loss.py phase_levels.csv block_levels.csv gain_fit.csv top_fit.csv slope_fit.csv prefix_threshold.csv absolute_loss_pairs.csv < tail_scale.csv > absolute_output_loss.csv
OPENBLAS_NUM_THREADS=1 python output_improvement.py phase_levels.csv block_levels.csv gain_fit.csv top_fit.csv slope_fit.csv prefix_threshold.csv improvement_pairs.csv < tail_scale.csv > output_improvement.csv
OPENBLAS_NUM_THREADS=1 python gate_budget.py phase_levels.csv block_levels.csv gain_fit.csv top_fit.csv slope_fit.csv prefix_threshold.csv gate_budget_pairs.csv < tail_scale.csv > gate_budget.csv
OPENBLAS_NUM_THREADS=1 python uniform_budget.py phase_levels.csv block_levels.csv gain_fit.csv top_fit.csv slope_fit.csv prefix_threshold.csv uniform_budget_pairs.csv < tail_scale.csv > uniform_budget.csv
OPENBLAS_NUM_THREADS=1 python midpoint_budget.py phase_levels.csv block_levels.csv gain_fit.csv top_fit.csv slope_fit.csv prefix_threshold.csv midpoint_budget_pairs.csv < tail_scale.csv > midpoint_budget.csv
OPENBLAS_NUM_THREADS=1 python rank_budget.py phase_levels.csv block_levels.csv gain_fit.csv top_fit.csv slope_fit.csv prefix_threshold.csv rank_budget_pairs.csv < tail_scale.csv > rank_budget.csv
OPENBLAS_NUM_THREADS=1 python rank_shuffle.py phase_levels.csv block_levels.csv gain_fit.csv top_fit.csv slope_fit.csv prefix_threshold.csv rank_shuffle_pairs.csv < tail_scale.csv > rank_shuffle.csv
OPENBLAS_NUM_THREADS=1 python reverse_rank.py phase_levels.csv block_levels.csv gain_fit.csv top_fit.csv slope_fit.csv prefix_threshold.csv reverse_rank_pairs.csv < tail_scale.csv > reverse_rank.csv
OPENBLAS_NUM_THREADS=1 python prefix_rank.py phase_levels.csv block_levels.csv gain_fit.csv top_fit.csv slope_fit.csv prefix_threshold.csv prefix_rank_pairs.csv < tail_scale.csv > prefix_rank.csv
OPENBLAS_NUM_THREADS=1 python key_rank.py phase_levels.csv block_levels.csv gain_fit.csv top_fit.csv slope_fit.csv prefix_threshold.csv key_rank_pairs.csv < tail_scale.csv > key_rank.csv
OPENBLAS_NUM_THREADS=1 python joint_rank.py phase_levels.csv block_levels.csv gain_fit.csv top_fit.csv slope_fit.csv prefix_threshold.csv joint_rank_pairs.csv < tail_scale.csv > joint_rank.csv
OPENBLAS_NUM_THREADS=1 python oracle_rank.py phase_levels.csv block_levels.csv gain_fit.csv top_fit.csv slope_fit.csv prefix_threshold.csv oracle_rank_pairs.csv < tail_scale.csv > oracle_rank.csv
OPENBLAS_NUM_THREADS=1 python distance_rank.py phase_levels.csv block_levels.csv gain_fit.csv top_fit.csv slope_fit.csv prefix_threshold.csv distance_rank_pairs.csv < tail_scale.csv > distance_rank.csv
OPENBLAS_NUM_THREADS=1 python gradient_rank.py phase_levels.csv block_levels.csv gain_fit.csv top_fit.csv slope_fit.csv prefix_threshold.csv gradient_rank_pairs.csv < tail_scale.csv > gradient_rank.csv
OPENBLAS_NUM_THREADS=1 python high_gradient_rank.py phase_levels.csv block_levels.csv gain_fit.csv top_fit.csv slope_fit.csv prefix_threshold.csv high_gradient_rank_pairs.csv < tail_scale.csv > high_gradient_rank.csv
OPENBLAS_NUM_THREADS=1 python high_gradient_replication.py phase_levels.csv block_levels.csv gain_fit.csv top_fit.csv slope_fit.csv prefix_threshold.csv high_gradient_replication_pairs.csv < tail_scale.csv > high_gradient_replication.csv
OPENBLAS_NUM_THREADS=1 python normalized_gradient_rank.py phase_levels.csv block_levels.csv gain_fit.csv top_fit.csv slope_fit.csv prefix_threshold.csv normalized_gradient_rank_pairs.csv < tail_scale.csv > normalized_gradient_rank.csv
OPENBLAS_NUM_THREADS=1 python free_gradient_rank.py phase_levels.csv block_levels.csv gain_fit.csv top_fit.csv slope_fit.csv prefix_threshold.csv free_gradient_rank_pairs.csv < tail_scale.csv > free_gradient_rank.csv
OPENBLAS_NUM_THREADS=1 python free_gradient_replication.py phase_levels.csv block_levels.csv gain_fit.csv top_fit.csv slope_fit.csv prefix_threshold.csv free_gradient_replication_pairs.csv < tail_scale.csv > free_gradient_replication.csv
OPENBLAS_NUM_THREADS=1 python predicted_assignment.py phase_levels.csv block_levels.csv gain_fit.csv top_fit.csv slope_fit.csv prefix_threshold.csv predicted_assignment_pairs.csv < tail_scale.csv > predicted_assignment.csv
OPENBLAS_NUM_THREADS=1 python assignment_replication.py phase_levels.csv block_levels.csv gain_fit.csv top_fit.csv slope_fit.csv prefix_threshold.csv assignment_replication_pairs.csv < tail_scale.csv > assignment_replication.csv
OPENBLAS_NUM_THREADS=1 python skip_assignment.py phase_levels.csv block_levels.csv gain_fit.csv top_fit.csv slope_fit.csv prefix_threshold.csv skip_assignment_pairs.csv < tail_scale.csv > skip_assignment.csv
OPENBLAS_NUM_THREADS=1 python skip_shuffle.py phase_levels.csv block_levels.csv gain_fit.csv top_fit.csv slope_fit.csv prefix_threshold.csv skip_shuffle_pairs.csv < tail_scale.csv > skip_shuffle.csv
OPENBLAS_NUM_THREADS=1 python positive_shuffle.py phase_levels.csv block_levels.csv gain_fit.csv top_fit.csv slope_fit.csv prefix_threshold.csv positive_shuffle_pairs.csv < tail_scale.csv > positive_shuffle.csv
OPENBLAS_NUM_THREADS=1 python equal_retained.py phase_levels.csv block_levels.csv gain_fit.csv top_fit.csv slope_fit.csv prefix_threshold.csv equal_retained_pairs.csv < tail_scale.csv > equal_retained.csv
OPENBLAS_NUM_THREADS=1 python equal_retained_replication.py phase_levels.csv block_levels.csv gain_fit.csv top_fit.csv slope_fit.csv prefix_threshold.csv equal_retained_replication_pairs.csv < tail_scale.csv > equal_retained_replication.csv
OPENBLAS_NUM_THREADS=1 python continuous_width.py phase_levels.csv block_levels.csv gain_fit.csv top_fit.csv slope_fit.csv prefix_threshold.csv continuous_width_pairs.csv < tail_scale.csv > continuous_width.csv
OPENBLAS_NUM_THREADS=1 python continuous_width_replication.py phase_levels.csv block_levels.csv gain_fit.csv top_fit.csv slope_fit.csv prefix_threshold.csv continuous_width_replication_pairs.csv < tail_scale.csv > continuous_width_replication.csv
OPENBLAS_NUM_THREADS=1 python midpoint_width.py phase_levels.csv block_levels.csv gain_fit.csv top_fit.csv slope_fit.csv prefix_threshold.csv midpoint_width_pairs.csv < tail_scale.csv > midpoint_width.csv
OPENBLAS_NUM_THREADS=1 python width_direction.py phase_levels.csv block_levels.csv gain_fit.csv top_fit.csv slope_fit.csv prefix_threshold.csv width_direction_pairs.csv < tail_scale.csv > width_direction.csv
OPENBLAS_NUM_THREADS=1 python paired_width.py phase_levels.csv block_levels.csv gain_fit.csv top_fit.csv slope_fit.csv prefix_threshold.csv paired_width_pairs.csv paired_width_inputs.csv < tail_scale.csv > paired_width.csv
OPENBLAS_NUM_THREADS=1 python marked_gate.py marked_gate_pairs.csv > marked_gate.csv
OPENBLAS_NUM_THREADS=1 python gate_guard.py gate_guard_pairs.csv > gate_guard.csv
OPENBLAS_NUM_THREADS=1 python crossed_gate.py crossed_gate_pairs.csv > crossed_gate.csv
OPENBLAS_NUM_THREADS=1 python read_direction.py read_direction_pairs.csv > read_direction.csv
OPENBLAS_NUM_THREADS=1 python trace_compare.py trace_compare_pairs.csv > trace_compare.csv
OPENBLAS_NUM_THREADS=1 python trace_gates.py trace_gates_pairs.csv > trace_gates.csv
OPENBLAS_NUM_THREADS=1 python trace_magnitudes.py > trace_magnitudes.csv
OPENBLAS_NUM_THREADS=1 python split_trace.py split_trace_pairs.csv > split_trace.csv
OPENBLAS_NUM_THREADS=1 python innovation_trace.py innovation_trace_pairs.csv > innovation_trace.csv
OPENBLAS_NUM_THREADS=1 python overwrite_stability.py overwrite_stability_pairs.csv > overwrite_stability.csv
OPENBLAS_NUM_THREADS=1 python transition_trace.py transition_trace_pairs.csv > transition_trace.csv
OPENBLAS_NUM_THREADS=1 python energy_gate.py energy_gate_pairs.csv > energy_gate.csv
OPENBLAS_NUM_THREADS=1 python width_selection.py phase_levels.csv block_levels.csv gain_fit.csv top_fit.csv slope_fit.csv prefix_threshold.csv width_selection_pairs.csv width_selection_inputs.csv < tail_scale.csv > width_selection.csv
OPENBLAS_NUM_THREADS=1 python projection_limit.py projection_limit_pairs.csv > projection_limit.csv
OPENBLAS_NUM_THREADS=1 python route_trace.py route_trace_pairs.csv route_trace_ranges.csv > route_trace.csv
OPENBLAS_NUM_THREADS=1 python tilt_compare.py --tune > tilt_tuning.csv
OPENBLAS_NUM_THREADS=1 python tilt_compare.py tilt_compare_pairs.csv < tilt_tuning.csv > tilt_compare.csv
OPENBLAS_NUM_THREADS=1 python length_exchange.py --calibrate > length_reference.csv
OPENBLAS_NUM_THREADS=1 python length_exchange.py length_exchange_pairs.csv < length_reference.csv > length_exchange.csv
OPENBLAS_NUM_THREADS=1 python route_timing.py route_timing_pairs.csv > route_timing.csv
OPENBLAS_NUM_THREADS=1 python value_dimension.py value_dimension_pairs.csv > value_dimension.csv
OPENBLAS_NUM_THREADS=1 python alignment_gain.py alignment_gain_pairs.csv > alignment_gain.csv
OPENBLAS_NUM_THREADS=1 python timed_compare.py length_exchange.csv timed_compare_pairs.csv < length_reference.csv > timed_compare.csv
OPENBLAS_NUM_THREADS=1 python row_transport.py row_transport_pairs.csv row_transport_checks.csv > row_transport.csv
OPENBLAS_NUM_THREADS=1 python first_components.py first_components_pairs.csv > first_components.csv
OPENBLAS_NUM_THREADS=1 python pooled_compare.py pooled_compare_pairs.csv < length_reference.csv > pooled_compare.csv
OPENBLAS_NUM_THREADS=1 python term_retention.py term_retention_pairs.csv > term_retention.csv
OPENBLAS_NUM_THREADS=1 python first_correlation.py first_correlation_pairs.csv > first_correlation.csv
OPENBLAS_NUM_THREADS=1 python alignment_parts.py alignment_parts_pairs.csv > alignment_parts.csv
OPENBLAS_NUM_THREADS=1 python weak_alignment.py weak_alignment_pairs.csv weak_alignment_limits.csv > weak_alignment.csv
OPENBLAS_NUM_THREADS=1 python variable_write.py variable_write_pairs.csv > variable_write.csv
OPENBLAS_NUM_THREADS=1 python probe_compare.py probe_compare_pairs.csv > probe_compare.csv
OPENBLAS_NUM_THREADS=1 python projection_energy.py projection_energy_pairs.csv > projection_energy.csv
OPENBLAS_NUM_THREADS=1 python row_turn.py row_turn_pairs.csv > row_turn.csv
OPENBLAS_NUM_THREADS=1 python dual_read.py dual_read_pairs.csv dual_read_checks.csv > dual_read.csv
OPENBLAS_NUM_THREADS=1 python conditional_write.py conditional_write_pairs.csv > conditional_write.csv
OPENBLAS_NUM_THREADS=1 python blend_energy.py blend_reference.csv blend_energy_pairs.csv > blend_energy.csv
OPENBLAS_NUM_THREADS=1 python guarded_tradeoff.py guarded_tradeoff_pairs.csv > guarded_tradeoff.csv
OPENBLAS_NUM_THREADS=1 python guarded_sequence.py guarded_sequence_pairs.csv > guarded_sequence.csv
OPENBLAS_NUM_THREADS=1 python turn_limit.py turn_limit_pairs.csv > turn_limit.csv
OPENBLAS_NUM_THREADS=1 python history_rank.py history_rank_pairs.csv > history_rank.csv
OPENBLAS_NUM_THREADS=1 python probe_phases.py probe_phases_pairs.csv > probe_phases.csv
OPENBLAS_NUM_THREADS=1 python measured_moments.py measured_moments_pairs.csv > measured_moments.csv
OPENBLAS_NUM_THREADS=1 python prefix_weight.py prefix_weight_pairs.csv > prefix_weight.csv
OPENBLAS_NUM_THREADS=1 python storage_precision.py storage_precision_pairs.csv > storage_precision.csv
OPENBLAS_NUM_THREADS=1 python repair_cross.py repair_cross_pairs.csv > repair_cross.csv
OPENBLAS_NUM_THREADS=1 python residual_rank.py residual_rank_pairs.csv > residual_rank.csv
OPENBLAS_NUM_THREADS=1 python transfer_width.py phase_levels.csv block_levels.csv gain_fit.csv top_fit.csv slope_fit.csv prefix_threshold.csv transfer_width_pairs.csv transfer_width_inputs.csv < tail_scale.csv > transfer_width.csv
OPENBLAS_NUM_THREADS=1 python dated_rank.py dated_rank_pairs.csv > dated_rank.csv
OPENBLAS_NUM_THREADS=1 python null_routes.py null_routes_pairs.csv > null_routes.csv
OPENBLAS_NUM_THREADS=1 python query_rounding.py query_rounding_pairs.csv > query_rounding.csv
OPENBLAS_NUM_THREADS=1 python support_limit.py support_limit_pairs.csv > support_limit.csv
OPENBLAS_NUM_THREADS=1 python augmented_read.py augmented_read_pairs.csv > augmented_read.csv
OPENBLAS_NUM_THREADS=1 python sign_recall.py sign_recall_pairs.csv > sign_recall.csv
OPENBLAS_NUM_THREADS=1 python compression_time.py compression_time_pairs.csv > compression_time.csv
OPENBLAS_NUM_THREADS=1 python pair_rounding.py pair_rounding_pairs.csv > pair_rounding.csv
OPENBLAS_NUM_THREADS=1 python joint_terminal.py joint_terminal_pairs.csv > joint_terminal.csv
OPENBLAS_NUM_THREADS=1 python noise_regret.py noise_regret_pairs.csv > noise_regret.csv
OPENBLAS_NUM_THREADS=1 python signed_calibration.py signed_calibration_pairs.csv > signed_calibration.csv
OPENBLAS_NUM_THREADS=1 python noise_partition.py noise_partition_pairs.csv > noise_partition.csv
OPENBLAS_NUM_THREADS=1 python probe_design.py probe_design_pairs.csv > probe_design.csv
OPENBLAS_NUM_THREADS=1 python read_schedule.py read_schedule_pairs.csv > read_schedule.csv
OPENBLAS_NUM_THREADS=1 python crossed_estimates.py crossed_estimates_pairs.csv > crossed_estimates.csv
# 図の再生成のみ Matplotlib が必要
python plot_order.py
python plot_partition.py
python plot_cap.py
```
