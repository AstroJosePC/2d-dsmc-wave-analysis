"""Compatibility wrapper for supplied QA scripts; no scientific policy change."""
import runpy,sys,numpy as np
if not hasattr(np,'trapz'):np.trapz=np.trapezoid
target=sys.argv[1];sys.argv=[target,*sys.argv[2:]]
runpy.run_path(target,run_name='__main__')
