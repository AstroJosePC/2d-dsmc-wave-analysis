from pathlib import Path
import fitz,os
root=Path(__file__).resolve().parents[1];work=Path(os.environ['DSMC_OUTPUT_PATH']);source=work/'figures';out=work/'publication_figures'
layouts={
 'Figure_4':(1008,800,[(fitz.Rect(8,28,500,450),source/'figure4a_space_time_S6.pdf','a'),(fitz.Rect(508,28,1000,450),source/'figure4b_snapshot_S6.pdf','b'),(fitz.Rect(8,480,1000,792),out/'Figure4c_layout.pdf','c')]),
 'Figure_5':(1008,720,[(fitz.Rect(8,28,688,712),out/'Figure5ab_layout.pdf',None),(fitz.Rect(696,28,1000,712),source/'figure5c_vertical_phase_lag_mad_column0.pdf','c')])}
for name,(w,h,panels) in layouts.items():
 d=fitz.open();p=d.new_page(width=w,height=h)
 for rect,path,label in panels:
  src=fitz.open(path);p.show_pdf_page(rect,src,0,keep_proportion=True);src.close()
  if label:p.insert_text((rect.x0+4,rect.y0-7),f'({label})',fontsize=22,fontname='hebo')
 if name=='Figure_5':
  p.insert_text((12,20),'(a) 1D radial (P26)',fontsize=22,fontname='hebo');p.insert_text((355,20),'(b) 2D center (S6)',fontsize=22,fontname='hebo')
 d.save(out/(name+'.pdf'));p.get_pixmap(matrix=fitz.Matrix(300/72,300/72),alpha=False).save(out/(name+'.png'));d.close()
print('Publication figure layouts exported')

# Single-figure exports and Figure6 panel composition.
import shutil
singles={'Figure_2':'figure2_centre_edge_timeseries_S6','Figure_3':'Figure_3_combined','Figure_7':'figure7_growth_resolution','Figure_S2':'figureS2_growth_profiles_verified','Figure_S4':'figureS4_wavelength_fit_window_relabel','Figure_S5':'figure_s5_two_branch_azimean_preforcing','Figure_S6':'figure_s6_time_windows_azimean_preforcing'}
for name,stem in singles.items():
 for ext in ['pdf','png']:shutil.copy2(source/(stem+'.'+ext),out/(name+'.'+ext))
d=fitz.open();page=d.new_page(width=1296,height=540)
for x0,x1,stem,label in [(0,.53,'figure6a_horizontal_waveforms_S6','a'),(.53,1,'figure6b_horizontal_phase_lag_runs','b')]:
 src=fitz.open(source/(stem+'.pdf'));page.show_pdf_page(fitz.Rect(x0*1296+8,24,x1*1296-8,532),src,0,keep_proportion=True);src.close();page.insert_text((x0*1296+12,20),f'({label})',fontsize=16,fontname='hebo')
d.save(out/'Figure_6.pdf');page.get_pixmap(matrix=fitz.Matrix(300/72,300/72),alpha=False).save(out/'Figure_6.png');d.close()
for p in (root/'assets').iterdir():shutil.copy2(p,out/p.name)
