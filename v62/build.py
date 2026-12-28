"""Rebuild the private offline notebook using only the standalone V62 sources."""
import json
from pathlib import Path

SOURCE = Path(__file__).resolve().parent
UPLOAD = SOURCE.parent / 'kaggle' / 'v62'
BOOK = 'novartis_v62.ipynb'
META = 'kernel-metadata.json'


def notebook():
    title = ('# Novartis V62 | Day-99 survival ranking\n\n'
             'One regularized model combines risk-set likelihood and comparable-pair '
             'ranking. Study 1 uses shared features. Study 2 also uses registry context. '
             'Higher within-study ranks indicate earlier predicted progression.\n\n'
             'Offline CPU run. Only the competition data are required.')
    cells = [dict(cell_type='markdown', id='overview', metadata={}, source=title.splitlines(True))]
    for name in ('panel', 'model', 'inference', 'run'):
        if name == 'run':
            code = 'predictions = submit(find_root())\n'
        else:
            lines = (SOURCE / (name + '.py')).read_text().splitlines(True)
            code = ''.join(line for line in lines if not line.startswith('from .'))
        compile(code, name + '.py', 'exec')
        cells.append(dict(cell_type='code', id=name, execution_count=None, metadata={},
                          outputs=[], source=code.splitlines(True)))
    return dict(nbformat=4, nbformat_minor=5, cells=cells,
                metadata=dict(kernelspec=dict(name='python3', display_name='Python 3', language='python'),
                              language_info=dict(name='python')))


def metadata():
    return dict(id='simonkosgei/novartis-v62', title='Novartis V62', code_file=BOOK,
                language='python', kernel_type='notebook', is_private='true',
                enable_gpu='false', enable_internet='false',
                competition_sources=['novartis-breastcancer'], dataset_sources=[],
                kernel_sources=[], model_sources=[])


def verify():
    if {p.name for p in UPLOAD.iterdir()} != {BOOK, META}:
        raise ValueError('Unexpected upload folder contents')
    for name, expected in ((BOOK, notebook()), (META, metadata())):
        path = UPLOAD / name
        if path.is_symlink() or json.loads(path.read_text()) != expected:
            raise ValueError('Notebook and local implementation differ. Run python -m v62.build')


if __name__ == '__main__':
    UPLOAD.mkdir(exist_ok=True, parents=True)
    for name, value in ((BOOK, notebook()), (META, metadata())):
        (UPLOAD / name).write_text(json.dumps(value, indent=1) + '\n')
    verify()
    print(UPLOAD)
