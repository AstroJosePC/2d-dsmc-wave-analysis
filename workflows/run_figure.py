"""Execute a plotting script and export a vector PDF alongside every PNG."""
import runpy,sys
from pathlib import Path
from matplotlib.figure import Figure
original=Figure.savefig
def save(self,fname,*args,**kwargs):
    result=original(self,fname,*args,**kwargs)
    if isinstance(fname,(str,Path)) and Path(fname).suffix.lower()=='.png':
        pdf_kwargs={k:v for k,v in kwargs.items() if k!='format'}
        original(self,Path(fname).with_suffix('.pdf'),*args,**pdf_kwargs)
    return result
Figure.savefig=save
target=sys.argv[1];sys.argv=[target,*sys.argv[2:]]
runpy.run_path(target,run_name='__main__')
