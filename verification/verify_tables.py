"""Compare retained numeric tables; plot byte hashes are not numerical evidence."""
from pathlib import Path
import argparse,json
import pandas as pd
p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--mode',choices=['imposed','fft'],default='imposed');a=p.parse_args()
expected=Path(__file__).with_name('expected_tables');rows=[]
for name in ['table1_s1_s5_run_configuration.csv','table2_growth_and_heating_S6.csv','table3_lateral_structure_S6.csv','table4_resolution.csv','table_s3_lockin_attenuation_azimean_preforcing.csv']:
 if a.mode=='fft' and name not in ['table1_s1_s5_run_configuration.csv','table2_growth_and_heating_S6.csv']:continue
 actual=pd.read_csv(a.output/'tables'/name);ref=pd.read_csv(expected/name)
 pd.testing.assert_frame_equal(actual,ref,check_exact=True)
 rows.append({'file':name,'exact_dataframe_match':True})
(a.output/'table_verification.json').write_text(json.dumps({'mode':a.mode,'tables':rows,'formal_errors_are_not_calibrated_confidence_intervals':True},indent=2),encoding='utf-8')
print(json.dumps(rows,indent=2))
