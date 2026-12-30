# 実験129以降の評価シードと比較対象

[研究の概要](../README.md) ・ [実験一覧](experiments/README.md) ・ [再現手順](reproduce.md)

結果を収録した **128件の実験**で、新規評価用のシード計 **1,126,400個**に範囲の重複はありませんでした。
別に定義した調整・参照用の計13,312個も含めて照合しました。事前計画のみの実験は集計に含めていません。

## 何を確認したか

1. 各実験の最初の実行ファイルから、評価用の `TEST` と新たに定義した調整・参照用の範囲を読みました。表示は両端を含みます。
2. 実験161以降の比較表96個、合計519,523行について、先頭のシードが範囲内で重複せず、昇順で、行数が集計値と一致することを確認しました。
3. 実験161〜196、208、241は比較条件を満たしたシードだけを載せるので、評価数と比較表の行数が異なります。選び方の妥当性はこの照合では判定しません。
4. 全シードを使う比較表では欠落も検査しました。実験219は32系列を1ブロックとし、先頭シードが32ずつ進むことと全ブロックの個数を検査します。

これはプログラムに明記した範囲と収録表の照合です。乱数列の統計的独立性を証明したり、検定の数や実験をまたいだ仮説の選び方を補正したりするものではありません。
比較対象の絞り込みや以前の結果の利用は、各ページの条件と併せて確認してください。

## 調整用の標本と以前の結果の利用

|実験|用途|新しい範囲|個数|
|---:|---|---:|---:|
|[132](experiments/132.md)|学習|153800〜154823|1,024|
|[211](experiments/211.md)|調整|839400〜843495|4,096|
|[212](experiments/212.md)|参照|860400〜864495|4,096|
|[230](experiments/230.md)|学習|1115200〜1119295|4,096|

既存の標本を再利用した例もあります。以下は新規の評価数には足していません。

- [129](experiments/129.md)は[128](experiments/128.md)の評価標本を学習に使いました。[133](experiments/133.md)は[132](experiments/132.md)の学習用範囲を引き継ぎました。
- [202](experiments/202.md)は独立の評価に加え、[201](experiments/201.md)と202の両方で読み出し前のベクトルの長さを[事後点検](../trace_magnitudes.py)しています。
- [216の計画](protocols/216.md)は[212](experiments/212.md)の参照標本と評価結果から長さに関する値を固定しています。[219の計画](protocols/219.md)も同じ参照表を使います。

## 実験ごとの照合範囲

実験番号から結果を、比較表の行数からその表を開けます。横線はシード別比較表の確認対象外を表します。

|実験|評価用の範囲|評価数|比較表の行数|実行ファイル|
|---:|---:|---:|---:|---|
|[129](experiments/129.md)|140900〜144995|4,096|—|[slope_mixture.py](../slope_mixture.py)|
|[130](experiments/130.md)|145200〜149295|4,096|—|[shrink_slope.py](../shrink_slope.py)|
|[131](experiments/131.md)|149500〜153595|4,096|—|[steep_only.py](../steep_only.py)|
|[132](experiments/132.md)|154824〜158919|4,096|—|[gate_shrink.py](../gate_shrink.py)|
|[133](experiments/133.md)|159100〜163195|4,096|—|[prefix_gate.py](../prefix_gate.py)|
|[134](experiments/134.md)|163400〜167495|4,096|—|[low_prefix.py](../low_prefix.py)|
|[135](experiments/135.md)|167700〜171795|4,096|—|[gate_agreement.py](../gate_agreement.py)|
|[136](experiments/136.md)|172000〜176095|4,096|—|[gate_raise.py](../gate_raise.py)|
|[137](experiments/137.md)|176300〜180395|4,096|—|[replicate_two_way.py](../replicate_two_way.py)|
|[138](experiments/138.md)|180600〜184695|4,096|—|[full_gate_direction.py](../full_gate_direction.py)|
|[139](experiments/139.md)|184900〜188995|4,096|—|[weak_gate_raise.py](../weak_gate_raise.py)|
|[140](experiments/140.md)|189200〜193295|4,096|—|[gate_endpoint.py](../gate_endpoint.py)|
|[141](experiments/141.md)|193500〜197595|4,096|—|[replicate_endpoint.py](../replicate_endpoint.py)|
|[142](experiments/142.md)|197800〜201895|4,096|—|[direction_control.py](../direction_control.py)|
|[143](experiments/143.md)|202100〜206195|4,096|—|[key_direction.py](../key_direction.py)|
|[144](experiments/144.md)|206400〜210495|4,096|—|[rounded_keys.py](../rounded_keys.py)|
|[145](experiments/145.md)|210700〜214795|4,096|—|[shifted_keys.py](../shifted_keys.py)|
|[146](experiments/146.md)|215000〜219095|4,096|—|[paired_origins.py](../paired_origins.py)|
|[147](experiments/147.md)|219300〜223395|4,096|—|[tie_gate.py](../tie_gate.py)|
|[148](experiments/148.md)|223600〜227695|4,096|—|[strong_direction.py](../strong_direction.py)|
|[149](experiments/149.md)|227900〜231995|4,096|—|[pulse_groups.py](../pulse_groups.py)|
|[150](experiments/150.md)|232200〜236295|4,096|—|[pulse_curvature.py](../pulse_curvature.py)|
|[151](experiments/151.md)|236500〜244691|8,192|—|[curvature_replication.py](../curvature_replication.py)|
|[152](experiments/152.md)|244900〜248995|4,096|—|[curvature_clip.py](../curvature_clip.py)|
|[153](experiments/153.md)|249200〜253295|4,096|—|[free_displacement.py](../free_displacement.py)|
|[154](experiments/154.md)|253500〜257595|4,096|—|[free_mass.py](../free_mass.py)|
|[155](experiments/155.md)|257800〜261895|4,096|—|[positive_mass.py](../positive_mass.py)|
|[156](experiments/156.md)|262100〜266195|4,096|—|[free_coefficient.py](../free_coefficient.py)|
|[157](experiments/157.md)|266400〜270495|4,096|—|[equal_rows.py](../equal_rows.py)|
|[158](experiments/158.md)|270700〜274795|4,096|—|[equal_seeds.py](../equal_seeds.py)|
|[159](experiments/159.md)|275000〜279095|4,096|—|[common_seeds.py](../common_seeds.py)|
|[160](experiments/160.md)|279300〜283395|4,096|—|[seed_selection.py](../seed_selection.py)|
|[161](experiments/161.md)|283600〜291791|8,192|[195](../common_pairs.csv)|[common_replication.py](../common_replication.py)|
|[162](experiments/162.md)|292000〜300191|8,192|[188](../sign_pairs.csv)|[paired_sign.py](../paired_sign.py)|
|[163](experiments/163.md)|300400〜308591|8,192|[199](../row_win_pairs.csv)|[row_wins.py](../row_wins.py)|
|[164](experiments/164.md)|308800〜316991|8,192|[205](../win_contrast_pairs.csv)|[win_contrast.py](../win_contrast.py)|
|[165](experiments/165.md)|317200〜325391|8,192|[177](../output_loss_pairs.csv)|[paired_output_loss.py](../paired_output_loss.py)|
|[166](experiments/166.md)|325600〜333791|8,192|[187](../absolute_loss_pairs.csv)|[absolute_output_loss.py](../absolute_output_loss.py)|
|[167](experiments/167.md)|334000〜342191|8,192|[189](../improvement_pairs.csv)|[output_improvement.py](../output_improvement.py)|
|[168](experiments/168.md)|342400〜350591|8,192|[188](../gate_budget_pairs.csv)|[gate_budget.py](../gate_budget.py)|
|[169](experiments/169.md)|350800〜358991|8,192|[192](../uniform_budget_pairs.csv)|[uniform_budget.py](../uniform_budget.py)|
|[170](experiments/170.md)|359200〜367391|8,192|[194](../midpoint_budget_pairs.csv)|[midpoint_budget.py](../midpoint_budget.py)|
|[171](experiments/171.md)|367600〜375791|8,192|[203](../rank_budget_pairs.csv)|[rank_budget.py](../rank_budget.py)|
|[172](experiments/172.md)|376000〜384191|8,192|[189](../rank_shuffle_pairs.csv)|[rank_shuffle.py](../rank_shuffle.py)|
|[173](experiments/173.md)|384400〜392591|8,192|[193](../reverse_rank_pairs.csv)|[reverse_rank.py](../reverse_rank.py)|
|[174](experiments/174.md)|392800〜400991|8,192|[200](../prefix_rank_pairs.csv)|[prefix_rank.py](../prefix_rank.py)|
|[175](experiments/175.md)|401200〜409391|8,192|[177](../key_rank_pairs.csv)|[key_rank.py](../key_rank.py)|
|[176](experiments/176.md)|409600〜417791|8,192|[193](../joint_rank_pairs.csv)|[joint_rank.py](../joint_rank.py)|
|[177](experiments/177.md)|418000〜426191|8,192|[155](../oracle_rank_pairs.csv)|[oracle_rank.py](../oracle_rank.py)|
|[178](experiments/178.md)|426400〜434591|8,192|[192](../distance_rank_pairs.csv)|[distance_rank.py](../distance_rank.py)|
|[179](experiments/179.md)|434800〜442991|8,192|[202](../gradient_rank_pairs.csv)|[gradient_rank.py](../gradient_rank.py)|
|[180](experiments/180.md)|443200〜451391|8,192|[205](../high_gradient_rank_pairs.csv)|[high_gradient_rank.py](../high_gradient_rank.py)|
|[181](experiments/181.md)|451600〜459791|8,192|[170](../high_gradient_replication_pairs.csv)|[high_gradient_replication.py](../high_gradient_replication.py)|
|[182](experiments/182.md)|460000〜468191|8,192|[192](../normalized_gradient_rank_pairs.csv)|[normalized_gradient_rank.py](../normalized_gradient_rank.py)|
|[183](experiments/183.md)|468400〜476591|8,192|[193](../free_gradient_rank_pairs.csv)|[free_gradient_rank.py](../free_gradient_rank.py)|
|[184](experiments/184.md)|476800〜484991|8,192|[196](../free_gradient_replication_pairs.csv)|[free_gradient_replication.py](../free_gradient_replication.py)|
|[185](experiments/185.md)|485200〜493391|8,192|[210](../predicted_assignment_pairs.csv)|[predicted_assignment.py](../predicted_assignment.py)|
|[186](experiments/186.md)|493600〜501791|8,192|[162](../assignment_replication_pairs.csv)|[assignment_replication.py](../assignment_replication.py)|
|[187](experiments/187.md)|502000〜510191|8,192|[200](../skip_assignment_pairs.csv)|[skip_assignment.py](../skip_assignment.py)|
|[188](experiments/188.md)|510400〜518591|8,192|[205](../skip_shuffle_pairs.csv)|[skip_shuffle.py](../skip_shuffle.py)|
|[189](experiments/189.md)|518800〜526991|8,192|[176](../positive_shuffle_pairs.csv)|[positive_shuffle.py](../positive_shuffle.py)|
|[190](experiments/190.md)|527200〜535391|8,192|[197](../equal_retained_pairs.csv)|[equal_retained.py](../equal_retained.py)|
|[191](experiments/191.md)|535600〜543791|8,192|[196](../equal_retained_replication_pairs.csv)|[equal_retained_replication.py](../equal_retained_replication.py)|
|[192](experiments/192.md)|544000〜552191|8,192|[192](../continuous_width_pairs.csv)|[continuous_width.py](../continuous_width.py)|
|[193](experiments/193.md)|552400〜560591|8,192|[192](../continuous_width_replication_pairs.csv)|[continuous_width_replication.py](../continuous_width_replication.py)|
|[194](experiments/194.md)|560800〜568991|8,192|[194](../midpoint_width_pairs.csv)|[midpoint_width.py](../midpoint_width.py)|
|[195](experiments/195.md)|569200〜577391|8,192|[195](../width_direction_pairs.csv)|[width_direction.py](../width_direction.py)|
|[196](experiments/196.md)|577600〜610367|32,768|[739](../paired_width_pairs.csv)|[paired_width.py](../paired_width.py)|
|[197](experiments/197.md)|611000〜619191|8,192|[8,192](../marked_gate_pairs.csv)|[marked_gate.py](../marked_gate.py)|
|[198](experiments/198.md)|619400〜627591|8,192|[8,192](../gate_guard_pairs.csv)|[gate_guard.py](../gate_guard.py)|
|[199](experiments/199.md)|627800〜635991|8,192|[8,192](../crossed_gate_pairs.csv)|[crossed_gate.py](../crossed_gate.py)|
|[200](experiments/200.md)|636200〜644391|8,192|[8,192](../read_direction_pairs.csv)|[read_direction.py](../read_direction.py)|
|[201](experiments/201.md)|644600〜660983|16,384|[16,384](../trace_compare_pairs.csv)|[trace_compare.py](../trace_compare.py)|
|[202](experiments/202.md)|661200〜669391|8,192|[8,192](../trace_gates_pairs.csv)|[trace_gates.py](../trace_gates.py)|
|[203](experiments/203.md)|669600〜677791|8,192|[8,192](../split_trace_pairs.csv)|[split_trace.py](../split_trace.py)|
|[204](experiments/204.md)|678000〜686191|8,192|[8,192](../innovation_trace_pairs.csv)|[innovation_trace.py](../innovation_trace.py)|
|[205](experiments/205.md)|686400〜690495|4,096|[4,096](../overwrite_stability_pairs.csv)|[overwrite_stability.py](../overwrite_stability.py)|
|[206](experiments/206.md)|690700〜707083|16,384|[16,384](../transition_trace_pairs.csv)|[transition_trace.py](../transition_trace.py)|
|[207](experiments/207.md)|707300〜723683|16,384|[16,384](../energy_gate_pairs.csv)|[energy_gate.py](../energy_gate.py)|
|[208](experiments/208.md)|724000〜789535|65,536|[1,571](../width_selection_pairs.csv)|[width_selection.py](../width_selection.py)|
|[209](experiments/209.md)|789800〜806183|16,384|[16,384](../projection_limit_pairs.csv)|[projection_limit.py](../projection_limit.py)|
|[210](experiments/210.md)|806400〜839167|32,768|[32,768](../route_trace_pairs.csv)|[route_trace.py](../route_trace.py)|
|[211](experiments/211.md)|843800〜860183|16,384|[16,384](../tilt_compare_pairs.csv)|[tilt_compare.py](../tilt_compare.py)|
|[212](experiments/212.md)|864800〜881183|16,384|[16,384](../length_exchange_pairs.csv)|[length_exchange.py](../length_exchange.py)|
|[213](experiments/213.md)|881500〜914267|32,768|[32,768](../route_timing_pairs.csv)|[route_timing.py](../route_timing.py)|
|[214](experiments/214.md)|914600〜922791|8,192|[8,192](../value_dimension_pairs.csv)|[value_dimension.py](../value_dimension.py)|
|[215](experiments/215.md)|923000〜931191|8,192|[8,192](../alignment_gain_pairs.csv)|[alignment_gain.py](../alignment_gain.py)|
|[216](experiments/216.md)|931500〜947883|16,384|[16,384](../timed_compare_pairs.csv)|[timed_compare.py](../timed_compare.py)|
|[217](experiments/217.md)|948200〜952295|4,096|[4,096](../row_transport_pairs.csv)|[row_transport.py](../row_transport.py)|
|[218](experiments/218.md)|952600〜968983|16,384|[16,384](../first_components_pairs.csv)|[first_components.py](../first_components.py)|
|[219](experiments/219.md)|969300〜1002067|32,768|[1,024](../pooled_compare_pairs.csv)|[pooled_compare.py](../pooled_compare.py)|
|[220](experiments/220.md)|1002500〜1035267|32,768|[32,768](../term_retention_pairs.csv)|[term_retention.py](../term_retention.py)|
|[221](experiments/221.md)|1035600〜1051983|16,384|[16,384](../first_correlation_pairs.csv)|[first_correlation.py](../first_correlation.py)|
|[222](experiments/222.md)|1052300〜1060491|8,192|[8,192](../alignment_parts_pairs.csv)|[alignment_parts.py](../alignment_parts.py)|
|[223](experiments/223.md)|1060800〜1068991|8,192|[8,192](../weak_alignment_pairs.csv)|[weak_alignment.py](../weak_alignment.py)|
|[224](experiments/224.md)|1069200〜1077391|8,192|[8,192](../variable_write_pairs.csv)|[variable_write.py](../variable_write.py)|
|[225](experiments/225.md)|1077600〜1085791|8,192|[8,192](../probe_compare_pairs.csv)|[probe_compare.py](../probe_compare.py)|
|[226](experiments/226.md)|1086000〜1094191|8,192|[8,192](../projection_energy_pairs.csv)|[projection_energy.py](../projection_energy.py)|
|[227](experiments/227.md)|1094300〜1102491|8,192|[8,192](../row_turn_pairs.csv)|[row_turn.py](../row_turn.py)|
|[228](experiments/228.md)|1102600〜1106695|4,096|[4,096](../dual_read_pairs.csv)|[dual_read.py](../dual_read.py)|
|[229](experiments/229.md)|1106900〜1115091|8,192|[8,192](../conditional_write_pairs.csv)|[conditional_write.py](../conditional_write.py)|
|[230](experiments/230.md)|1119500〜1127691|8,192|[8,192](../blend_energy_pairs.csv)|[blend_energy.py](../blend_energy.py)|
|[231](experiments/231.md)|1127800〜1135991|8,192|[8,192](../guarded_tradeoff_pairs.csv)|[guarded_tradeoff.py](../guarded_tradeoff.py)|
|[232](experiments/232.md)|1136100〜1140195|4,096|[4,096](../guarded_sequence_pairs.csv)|[guarded_sequence.py](../guarded_sequence.py)|
|[233](experiments/233.md)|1140300〜1144395|4,096|[4,096](../turn_limit_pairs.csv)|[turn_limit.py](../turn_limit.py)|
|[234](experiments/234.md)|1144500〜1148595|4,096|[4,096](../history_rank_pairs.csv)|[history_rank.py](../history_rank.py)|
|[235](experiments/235.md)|1148700〜1152795|4,096|[4,096](../probe_phases_pairs.csv)|[probe_phases.py](../probe_phases.py)|
|[236](experiments/236.md)|1152900〜1156995|4,096|[4,096](../measured_moments_pairs.csv)|[measured_moments.py](../measured_moments.py)|
|[237](experiments/237.md)|1157100〜1161195|4,096|[4,096](../prefix_weight_pairs.csv)|[prefix_weight.py](../prefix_weight.py)|
|[238](experiments/238.md)|1161300〜1165395|4,096|[4,096](../storage_precision_pairs.csv)|[storage_precision.py](../storage_precision.py)|
|[239](experiments/239.md)|1165500〜1169595|4,096|[4,096](../repair_cross_pairs.csv)|[repair_cross.py](../repair_cross.py)|
|[240](experiments/240.md)|1169700〜1173795|4,096|[4,096](../residual_rank_pairs.csv)|[residual_rank.py](../residual_rank.py)|
|[241](experiments/241.md)|1173900〜1239435|65,536|[1,592](../transfer_width_pairs.csv)|[transfer_width.py](../transfer_width.py)|
|[242](experiments/242.md)|1239600〜1243695|4,096|[4,096](../dated_rank_pairs.csv)|[dated_rank.py](../dated_rank.py)|
|[243](experiments/243.md)|1243800〜1247895|4,096|[4,096](../null_routes_pairs.csv)|[null_routes.py](../null_routes.py)|
|[244](experiments/244.md)|1248000〜1252095|4,096|[4,096](../query_rounding_pairs.csv)|[query_rounding.py](../query_rounding.py)|
|[245](experiments/245.md)|1252200〜1256295|4,096|[4,096](../support_limit_pairs.csv)|[support_limit.py](../support_limit.py)|
|[246](experiments/246.md)|1256400〜1260495|4,096|[4,096](../augmented_read_pairs.csv)|[augmented_read.py](../augmented_read.py)|
|[247](experiments/247.md)|1260600〜1264695|4,096|[4,096](../sign_recall_pairs.csv)|[sign_recall.py](../sign_recall.py)|
|[248](experiments/248.md)|1264800〜1268895|4,096|[4,096](../compression_time_pairs.csv)|[compression_time.py](../compression_time.py)|
|[249](experiments/249.md)|1269000〜1273095|4,096|[4,096](../pair_rounding_pairs.csv)|[pair_rounding.py](../pair_rounding.py)|
|[250](experiments/250.md)|1273200〜1277295|4,096|[4,096](../joint_terminal_pairs.csv)|[joint_terminal.py](../joint_terminal.py)|
|[251](experiments/251.md)|1277400〜1281495|4,096|[4,096](../noise_regret_pairs.csv)|[noise_regret.py](../noise_regret.py)|
|[252](experiments/252.md)|1281600〜1285695|4,096|[4,096](../signed_calibration_pairs.csv)|[signed_calibration.py](../signed_calibration.py)|
|[253](experiments/253.md)|1285800〜1289895|4,096|[4,096](../noise_partition_pairs.csv)|[noise_partition.py](../noise_partition.py)|
|[254](experiments/254.md)|1290000〜1294095|4,096|[4,096](../probe_design_pairs.csv)|[probe_design.py](../probe_design.py)|
|[255](experiments/255.md)|1294200〜1298295|4,096|[4,096](../read_schedule_pairs.csv)|[read_schedule.py](../read_schedule.py)|
|[256](experiments/256.md)|1298400〜1306591|8,192|[8,192](../crossed_estimates_pairs.csv)|[crossed_estimates.py](../crossed_estimates.py)|

## 照合をやり直す

リポジトリ直下で `python tools/seed_audit.py` を実行すると、このページの内容も含めて照合できます。
数値の再シミュレーションには[再現手順](reproduce.md)を使ってください。
