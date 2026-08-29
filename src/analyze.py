import os, pandas as pd, numpy as np

def per_video_summary(events_csv, out_csv):
    if not os.path.exists(events_csv):
        return None
    df = pd.read_csv(events_csv)
    leave_ts = df.loc[df['event']=='BECOME_DIRTY', ['table_id','ts_sec']].rename(columns={'ts_sec':'dirty_ts'})
    clean_start = df.loc[df['event']=='CLEANING_START', ['table_id','ts_sec']].rename(columns={'ts_sec':'clean_start_ts'})
    clean_done  = df.loc[df['event']=='CLEANING_DONE',  ['table_id','ts_sec']].rename(columns={'ts_sec':'clean_done_ts'})
    sat_dirty   = df.loc[df['event']=='SAT_ON_DIRTY',  ['table_id','ts_sec']]

    merged = leave_ts.merge(clean_start, on='table_id', how='left').merge(clean_done, on='table_id', how='left')
    merged['leave_to_clean_start'] = merged['clean_start_ts'] - merged['dirty_ts']
    merged['leave_to_clean_done']  = merged['clean_done_ts'] - merged['dirty_ts']

    row = {
        'n_dirty': int(len(leave_ts)),
        'n_clean_start': int(len(clean_start)),
        'n_clean_done': int(len(clean_done)),
        'sat_on_dirty_count': int(len(sat_dirty)),
        'avg_leave_to_clean_start': float(np.nanmean(merged['leave_to_clean_start'])) if len(merged)>0 else np.nan,
        'avg_leave_to_clean_done': float(np.nanmean(merged['leave_to_clean_done'])) if len(merged)>0 else np.nan,
    }
    pd.DataFrame([row]).to_csv(out_csv, index=False, encoding='utf-8')
    return row
