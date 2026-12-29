"""Regenerate published figures from archived tables and compare the exact PNGs."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

if __package__:
    from .catalog import ROOT, pages
    from .reproduce import figure_recipe, reproduce
else:
    from catalog import ROOT, pages
    from reproduce import figure_recipe, reproduce


def plots():
    return {int(page.stem): names for page in pages()
            if (names := figure_recipe(int(page.stem))[1])}


def published(name):
    paths = [base/name for base in (ROOT, ROOT/'docs') if (base/name).is_file()]
    if len(paths) != 1:
        raise ValueError(f'収録図を一意に特定できません。{name}')
    return paths[0]


def compare(path):
    if published(path.name).read_bytes() != path.read_bytes():
        raise ValueError(f'{path.name} のバイト列が収録図と異なります。作図環境も確認してください。')
    print(f'{path.name}　収録図と一致', flush=True)


def verify(numbers=()):
    table = plots()
    for n in numbers:
        if n not in table:
            raise ValueError(f'実験{n}には再生成する図がありません')
    count = 0
    with TemporaryDirectory(prefix='nano-figures-') as folder:
        for n in dict.fromkeys(numbers or table):
            work = Path(folder)/str(n)
            reproduce(n, work, figures_only=True)
            for name in table[n]:
                compare(work/name)
                count += 1
        if not numbers:
            if __package__:
                from . import plot_replications
            else:
                import plot_replications
            extra = Path(folder)/'replications.png'
            plot_replications.plot(list(plot_replications.estimates()), target=extra)
            compare(extra)
            count += 1
    return count


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='収録表から図を再生成し、PNGをバイト単位で照合します。')
    parser.add_argument('numbers', type=int, nargs='*', help='実験番号。指定しないと追試の比較図を含む全図')
    args = parser.parse_args()
    print(f'{verify(args.numbers)}枚の図が一致しました。')
