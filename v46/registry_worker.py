"""Run the fixed V18A correction inside a private source/query directory."""
from pathlib import Path
import sys

if __name__=='__main__':
    sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
    import peak_reference
    from v46.registry import fit_registry
    from threadpoolctl import threadpool_limits
    peak_reference.SOURCE=Path('pinned_reference.py')
    with threadpool_limits(limits=1):
        result=fit_registry(Path.cwd(),peak_reference.load_probit(),int(sys.argv[1]))
    result.to_csv('registry.csv',header=['registry'],index_label='USUBJID')
