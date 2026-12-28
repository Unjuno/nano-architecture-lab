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
}


def pages():
    return sorted(NOTES.glob('[0-9][0-9][0-9].md'))


def render():
    lines = ['# Gated DeltaNet 実験一覧', '',
             '[研究の概要](../../README.md) ・ [再現環境と全コマンド](../reproduce.md)', '',
             '各ページ末尾から実装、テスト、出力表を開けます。番号は実験順です。', '']
    for number, path in enumerate(pages(), 1):
        if path.stem != f'{number:03}':
            raise ValueError(f'expected experiment {number} before {path.name}')
        if number in CHAPTERS:
            lines.extend([f'## {CHAPTERS[number]}', ''])
        heading = path.read_text().splitlines()[0]
        if not heading.startswith(f'# {number:02}　'):
            raise ValueError(f'unexpected heading in {path.name}')
        title = heading.split('　', 1)[1]
        lines.append(f'- [{number:02}　{title}]({path.name})')
        next_number = number+1
        if next_number in CHAPTERS:
            lines.append('')
    return '\n'.join(lines).rstrip()+'\n'


if __name__ == '__main__':
    (NOTES / 'README.md').write_text(render())
