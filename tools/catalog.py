"""Render the experiment index from the numbered research notes."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NOTES = ROOT / 'docs' / 'experiments'
CHAPTERS = {
    1: '状態の保持、書き込みの選択、読み出しの干渉',
    16: '次元の推定、出力の増幅、雑音の影響',
    32: '相関の変化と判定の切り替え',
    47: '履歴の圧縮と出力倍率の選択',
    64: '補正の採否と時間変化',
    80: '再帰状態からの予測と出力補正',
    96: '古い履歴の量子化と読み出し経路',
    112: '補正の強さと出力の混合',
    129: '傾き、ゲート、キーの変化と混合比',
    149: '誤差の曲率とシード内比較',
    171: '引き下げ幅の順位と割当',
    187: '見送り、均等化、連続最適化',
    197: '指定した値の保持と出力ゲート',
    201: '指定した書き込みを追うベクトルと相関',
    207: '出力の大きさ、配分の追試、方向の選択',
    211: '観測した状態による方向の修正と出力長の推定',
    214: '値の次元、観測状態と線形予測の関係',
    216: '方向の修正と出力長の組み合わせ',
    217: '主状態の行空間と補助記憶の切り分け',
    218: '指定直後の書き込みと読み出しのタイミング',
    219: '相関や書き込み率が変わる場合の読み出し',
    222: '相関補正の影響と値次元による変化',
    224: '時点ごとに変わる書き込み率と読み出し',
    225: '直前のキーを使う相関推定',
    226: '読み出しの方向と長さに残る最新の書き込みの影響',
    227: '書き込みで動く行空間と復元誤差の下限',
    228: '読み出し時の雑音と係数を決める時点',
    229: '値と書き込み率の結びつきと、過去の更新の影響',
    230: '元の読み出しと直交化した読み出しの混合',
    231: '指定値を守りながら新しい値を書く費用',
    232: '複数回の書き込みと過去のキーの集計',
    233: '状態が増え続ける例と書き込み方向の制限',
    234: '過去のキーの圧縮と二乗誤差の条件付き平均',
    235: '内積推定を変える時点と指定時に測る補助方向',
    236: '指定時の状態で補助方向と二次モーメントを初期化',
    237: '問い合わせの時期と指定前のキーの重み付け',
    238: '主状態と読み出し係数の保存精度',
    239: '指定値との内積の補正と出力長の制限',
    240: '指定値と最新値の情報を保つ圧縮と補正',
    241: '片方だけに幅を配分した場合の追試と部分移動',
    242: '指定前の重み付けと列の圧縮を一緒に使う',
    243: '弱い書き込み、零空間と出力の向き・長さ',
    244: '読み出しと次の書き込みを考慮した係数の丸め方',
    245: '見送りの右極限と読み出しの空間制約',
    246: '主状態の行空間と直前の値への射影',
    247: '隣接内積の大きさと符号、残差方向の条件付き平均',
    248: '圧縮する時期と最後の書き込み誤差',
    249: '係数を2成分まで選び直すときの利得と見落とし',
    250: '書き込み方向と出力ゲートを同時に決める条件',
    251: '雑音分散の推定と想定範囲内での最悪の誤差',
    252: '読み出し方向の反転と校正で観測できる共通の雑音',
    253: '雑音が書き込みと読み出しに分かれるときの応答の境目',
    254: '4回の読み出し方向と二つの雑音分散の識別',
    255: '4回の読み出しを2つの書き込みに分ける割合',
    256: '出力側の推定値だけを交換すると優劣は変わるか',
}


def pages():
    return sorted(NOTES.glob('[0-9][0-9][0-9].md'))


def render():
    lines = ['# Gated DeltaNet 実験一覧', '',
             '[研究の概要](../../README.md) ・ [5つの問いと結果](../findings.md) ・ [結果を検索](../result_guide.md) ・ [指定した値の読み出し](../marked_results.md) ・ [再現環境と全コマンド](../reproduce.md)', '',
             '各ページ末尾から実装、テスト、出力表を開けます。番号は実験順です。', '']
    plans = {int(p.stem): p for p in (NOTES.parent / 'protocols').glob('[0-9][0-9][0-9].md')}
    results = {int(p.stem): p for p in pages()}
    for number in range(1, max(plans.keys() | results.keys())+1):
        if number not in plans and number not in results:
            raise ValueError(f'missing experiment {number}')
        if number in CHAPTERS:
            lines.extend([f'## {CHAPTERS[number]}', ''])
        complete = number in results
        path = results[number] if complete else plans[number]
        heading = path.read_text().splitlines()[0]
        prefix = f'# {number:02}　' if complete else f'# 実験{number}の事前計画　'
        if not heading.startswith(prefix):
            raise ValueError(f'unexpected heading in {path.name}')
        title = heading[len(prefix):]
        link = path.name if complete else '../protocols/'+path.name
        status = '' if complete else '（事前計画）'
        lines.append(f'- [{number:02}　{title}]({link}){status}')
        next_number = number+1
        if next_number in CHAPTERS:
            lines.append('')
    return '\n'.join(lines).rstrip()+'\n'


if __name__ == '__main__':
    (NOTES / 'README.md').write_text(render())
