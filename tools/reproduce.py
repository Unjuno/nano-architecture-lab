"""Run one numbered experiment in a clean directory and compare its archived CSVs."""
import argparse
from contextlib import ExitStack
import csv
from dataclasses import dataclass
from itertools import zip_longest
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

if __package__:
    from .catalog import NOTES, ROOT
else:
    from catalog import NOTES, ROOT


@dataclass(frozen=True)
class Command:
    script: str
    args: tuple
    source: str | None
    target: str | None
    single_thread: bool


def parse(line):
    """Translate the small command format used by the notes without invoking a shell."""
    tokens = shlex.split(line)
    single = tokens[:1] == ['OPENBLAS_NUM_THREADS=1']
    if single:
        tokens.pop(0)
    if (len(tokens) < 2 or tokens[0] != 'python'
            or not re.fullmatch(r'[a-z0-9_]+\.py', tokens[1])):
        raise ValueError(f'未対応のコマンド　{line}')
    args, files = [], {}
    rest = iter(tokens[2:])
    for token in rest:
        if token in ('<', '>'):
            name = next(rest, '')
            if token in files or not re.fullmatch(r'[a-z0-9_]+\.csv', name):
                raise ValueError(f'入出力の指定を確認してください　{line}')
            files[token] = name
        elif re.fullmatch(r'--[a-z-]+|[a-z0-9_]+\.csv', token):
            args.append(token)
        else:
            raise ValueError(f'未対応の引数　{token}')
    return Command(tokens[1], tuple(args), files.get('<'), files.get('>'), single)


def recipe(number):
    page = NOTES / f'{number:03}.md'
    if not page.is_file():
        raise ValueError(f'実験{number}の記録が見つかりません')
    section = page.read_text().split('\n## 再現\n')[1]
    commands = [parse(line) for line in section.split('```sh\n')[1].split('\n```')[0].splitlines()]
    outputs = set(re.findall(r'\]\(\.\./\.\./([a-z0-9_]+\.csv)\)', section))
    scripts = set(re.findall(r'\]\(\.\./\.\./([a-z0-9_]+\.py)\)', section))
    if not outputs:
        raise ValueError(f'実験{number}の出力ファイルが未登録です')
    for cmd in commands:
        if cmd.script not in scripts or not (ROOT / cmd.script).is_file():
            raise ValueError(f'実装が未登録です　{cmd.script}')
        if cmd.target and cmd.target not in outputs:
            raise ValueError(f'出力が未登録です　{cmd.target}')
    return commands, outputs


def execute(cmd, work):
    environment = dict(os.environ, MPLBACKEND='Agg')
    if cmd.single_thread:
        environment['OPENBLAS_NUM_THREADS'] = '1'
    with ExitStack() as stack:
        source = stack.enter_context((work / cmd.source).open('rb')) if cmd.source else None
        target = stack.enter_context((work / cmd.target).open('wb')) if cmd.target else None
        subprocess.run([sys.executable, '-B', str(ROOT / cmd.script), *cmd.args],
                       cwd=work, stdin=source, stdout=target, env=environment, check=True)


def first_difference(reference, result):
    """Report the first differing CSV cell, allowing platform-specific line endings."""
    if not result.is_file():
        return '出力なし'
    with reference.open(newline='') as a, result.open(newline='') as b:
        for i, (left, right) in enumerate(zip_longest(csv.reader(a), csv.reader(b)), 1):
            if left is None or right is None:
                return f'{i}行目で行数が異なります'
            for j, (x, y) in enumerate(zip_longest(left, right), 1):
                if x != y:
                    return f'{i}行{j}列　収録値 {x!r}　再計算値 {y!r}'
    return None


def external_inputs(commands, outputs):
    """Only stage the declared dependencies, never the tables under test."""
    dependencies = {f for cmd in commands for f in (*cmd.args, cmd.source)
                    if f and f.endswith('.csv')}
    # Three early programs open the weights directly, without a CLI argument.
    if any(cmd.script in ('blend_control.py', 'reuse_gate.py', 'cross_readout.py')
           for cmd in commands):
        dependencies.add('blend_weights.csv')
    return dependencies - outputs


def figure_recipe(number):
    page = (NOTES / f'{number:03}.md').read_text()
    section = page.split('\n## 再現\n')[1]
    scripts = re.findall(r'\]\(\.\./\.\./tools/(plot_[a-z0-9_]+\.py)\)', section)
    pictures = re.findall(r'!\[[^\n]*?\]\((?:\.\./){1,2}([a-z0-9_]+\.png)\)', page)
    return scripts, pictures


def draw(number, commands, work):
    scripts, expected = figure_recipe(number)
    for cmd in commands:
        if cmd.script.startswith('plot_'):
            print(f'作図　{cmd.script}', flush=True)
            execute(cmd, work)
    if scripts:
        # These scripts locate CSVs and docs/ relative to their own source.
        # Resolve both in staging, including when the regenerated CSV differs.
        (work / 'tools').mkdir()
        (work / 'docs').mkdir()
        for path in (ROOT / 'tools').glob('plot_*.py'):
            shutil.copyfile(path, work / 'tools' / path.name)
        # The paired-repeat figures include the first experiment for context.
        earlier = {'plot_marked_gate.py': 'marked_gate.csv',
                   'plot_width_selection.py': 'paired_width.csv',
                   'plot_transfer_width.py': 'width_selection.csv'}
        for script in scripts:
            if script in earlier:
                name = earlier[script]
                shutil.copyfile(ROOT / name, work / name)
        for script in scripts:
            print(f'作図　tools/{script}', flush=True)
            subprocess.run([sys.executable, '-B', str(work / 'tools' / script)], cwd=work,
                           env=dict(os.environ, MPLBACKEND='Agg'), check=True)
    paths = [*work.glob('*.png'), *(work / 'docs').glob('*.png')]
    if sorted(p.name for p in paths) != sorted(expected):
        raise ValueError(f'実験{number}の図と生成されたPNGのファイル名が一致しません')
    for path in paths:
        with path.open('rb') as stream:
            if stream.read(8) != b'\x89PNG\r\n\x1a\n':
                raise ValueError(f'PNG形式を確認してください　{path.name}')
        print(f'{path.name}　生成')
    return paths


def reproduce(number, keep=None, figures=False, *, figures_only=False):
    commands, outputs = recipe(number)
    if keep is not None and keep.exists():
        raise FileExistsError(f'保存先が既にあります　{keep}')
    with TemporaryDirectory(prefix=f'nano-{number:03}-') as temp:
        work = Path(temp)
        if figures_only and keep is None:
            raise ValueError('--figures-only では --keep に新規ディレクトリを指定してください')
        if (figures or figures_only) and not figure_recipe(number)[1]:
            raise ValueError(f'実験{number}には再生成する図がありません')
        if figures_only:
            for name in outputs:
                shutil.copyfile(ROOT / name, work / name)
        else:
            for name in external_inputs(commands, outputs):
                shutil.copyfile(ROOT / name, work / name)
            for cmd in commands:
                if not cmd.script.startswith('plot_'):
                    print(f'実行　{cmd.script}', flush=True)
                    execute(cmd, work)
        pictures = draw(number, commands, work) if figures or figures_only else []
        ok = True
        if keep is not None:
            keep.mkdir()
            for picture in pictures:
                shutil.copyfile(picture, keep / picture.name)
        if figures_only:
            return True
        for name in sorted(outputs):
            path = work / name
            difference = first_difference(ROOT / name, path)
            print(f'{name}　{difference or "一致"}')
            ok &= difference is None
            if keep is not None and path.is_file():
                shutil.copyfile(path, keep / name)
        return ok


def main():
    parser = argparse.ArgumentParser(description='1件の実験を一時ディレクトリで実行し、収録CSVと比較します。')
    parser.add_argument('number', type=int, help='実験番号')
    parser.add_argument('--keep', type=Path, help='出力の保存先となる新規ディレクトリ')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--figures', action='store_true', help='再計算したCSVから図も生成します（要 Matplotlib）')
    mode.add_argument('--figures-only', action='store_true', help='収録CSVから図だけ生成します（要 --keep）')
    args = parser.parse_args()
    try:
        ok = reproduce(args.number, args.keep, args.figures, figures_only=args.figures_only)
        return 0 if ok else 1
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    sys.exit(main())
