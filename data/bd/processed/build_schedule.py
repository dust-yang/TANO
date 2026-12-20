"""Build the Batch Distillation semi-synthetic delay data."""
import argparse
import csv
import hashlib
import io
import json
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 20261123
DT_S = 1
WINDOW = 240
CANDIDATE_MAX = 90
HISTORY = 320
FIRST_WINDOW = HISTORY + CANDIDATE_MAX
STAGES = 11
MEAN_BASE_S = 30.42 * 1.5
TAU_MIN_S, TAU_MAX_S = 30.0, 90.0
MAX_STEP_S = 6.0
GUARD_POINTS = 80
GUARD_FACTOR = 1.0
TEMP_GAIN_S, TEMP_SCALE = 15.0, 12.0
FLOW_GAIN_S, MIN_FLOW, ACTIVE_LIMIT = 4.0, 0.05, 0.8
EXCITATION_GAIN = 0.14
EXCITATION_DWELL = (130, 260)


def digest_seed(key):
    data = f'{SEED}|excitation|{key}'.encode()
    return int.from_bytes(hashlib.sha256(data).digest()[:8], 'little') % 2**32


def ema(v, time_constant=8.0):
    alpha = 1.0 - np.exp(-1.0/time_constant)
    out = np.empty(len(v), dtype=float)
    out[0] = v[0]
    for i in range(1,len(v)):
        out[i] = out[i-1] + alpha*(v[i]-out[i-1])
    return out


def synth_input(pump, key):
    p = np.maximum(np.asarray(pump,dtype=float), 0.0)
    low, high = np.percentile(p, [5,95])
    observed = np.clip((p-low)/(high-low),0,1) if high-low > 0.5 else np.full(len(p),0.5)
    observed = ema(observed)
    rng = np.random.default_rng(digest_seed(key))
    levels = np.empty(len(p),dtype=float)
    position, sign = 0, 1
    while position < len(p):
        width = int(rng.integers(EXCITATION_DWELL[0], EXCITATION_DWELL[1]+1))
        sign = -sign
        levels[position:position+width] = sign
        position += width
    pulse = 2*ema((levels+1)/2)-1
    return np.clip(0.5 + 0.55*(observed-0.5) + EXCITATION_GAIN*pulse,0.03,0.97).astype(np.float32)


def kernel(mode):
    """Discrete 11-stage Erlang kernel, with unique peak at integer `mode`."""
    T = (int(mode) + 0.5) / (STAGES - 1)
    a = T / (1.0 + T)
    b = 1.0 / (1.0 + T)
    q = np.empty(HISTORY + 1, dtype=np.float64)
    q[0] = b**STAGES
    for lag in range(1, HISTORY + 1):
        q[lag] = q[lag - 1] * a * (lag + STAGES - 1) / lag
    q /= q.sum()
    assert int(np.argmax(q)) == int(mode)
    assert q[mode] > max(q[:mode].max(initial=0), q[mode+1:].max(initial=0))
    return q


def response_for_mode(x, mode):
    """Causal convolution; initial input is held at its first value."""
    q = kernel(mode)
    padded = np.pad(np.asarray(x, dtype=np.float64), (HISTORY, 0), mode='edge')
    return np.convolve(padded, q, mode='valid')


def process_targets(nwin, temp, flow):
    if nwin==0:
        empty=np.array([],dtype=float)
        return empty,empty,empty,empty
    starts = FIRST_WINDOW + np.arange(nwin)*WINDOW
    tk = np.array([np.median(temp[s:s+WINDOW]) for s in starts],dtype=float)
    fk = np.array([np.median(flow[s:s+WINDOW]) for s in starts],dtype=float)
    active = np.array([np.mean(flow[s:s+WINDOW] >= MIN_FLOW) for s in starts],dtype=float)
    ref_valid = fk[fk>=MIN_FLOW]
    fref = float(np.median(ref_valid)) if len(ref_valid) else 0.1
    target = MEAN_BASE_S + TEMP_GAIN_S*np.tanh((tk-tk[0])/TEMP_SCALE)
    adjustment = FLOW_GAIN_S * np.tanh(np.log(fref/np.maximum(fk,MIN_FLOW)))
    target += np.where(active>=ACTIVE_LIMIT,adjustment,0.0)
    return np.clip(target,TAU_MIN_S,TAU_MAX_S),tk,fk,active


def lag_path(target_mean, x):
    """Map mean-response targets to integer kernel modes, then guard switches."""
    chosen = np.empty(len(target_mean), dtype=np.int16)
    if not len(chosen):
        return chosen, 0, 0
    cache = {}
    def resp(d):
        d = int(d)
        if d not in cache:
            cache[d] = response_for_mode(x, d)
        return cache[d]
    # 11 equal stages: baseline mean 45.63 s gives modal lag 41 s.
    mode_target = np.floor((STAGES-1)*target_mean/STAGES).astype(np.int16)
    mode_target = np.clip(mode_target, int(TAU_MIN_S), int(TAU_MAX_S))
    chosen[0] = int(mode_target[0])
    capped = guarded = 0
    for k in range(1, len(chosen)):
        s = FIRST_WINDOW + k * WINDOW
        prev = int(chosen[k-1]); aim = int(mode_target[k])
        capped += abs(aim-prev) > int(MAX_STEP_S)
        lower=max(int(TAU_MIN_S), prev-int(MAX_STEP_S))
        upper=min(int(TAU_MAX_S), prev+int(MAX_STEP_S))
        options=sorted(range(lower,upper+1), key=lambda d:(abs(d-aim),abs(d-prev)))
        old_response=resp(prev)
        natural=np.quantile(np.abs(np.diff(old_response[s-GUARD_POINTS:s])), 0.90)
        permitted=GUARD_FACTOR*max(float(natural),1e-5)
        chosen[k]=next((d for d in options
                        if abs(resp(d)[s]-old_response[s]) <= permitted),prev)
        guarded += int(chosen[k]) != int(options[0])
    return chosen,capped,guarded


def output_signal(x, modes, n):
    """Each output window uses a single causal, mode-indexed Erlang kernel."""
    if not len(modes):
        return response_for_mode(x, int(np.floor((STAGES-1)*MEAN_BASE_S/STAGES))).astype(np.float32)
    y = response_for_mode(x,int(modes[0])).copy()
    for k, mode in enumerate(modes):
        s = FIRST_WINDOW+k*WINDOW
        y[s:s+WINDOW] = response_for_mode(x,int(mode))[s:s+WINDOW]
    y[FIRST_WINDOW+len(modes)*WINDOW:] = response_for_mode(x,int(modes[-1]))[FIRST_WINDOW+len(modes)*WINDOW:]
    return y.astype(np.float32)


def choose_subset(groups,target,rng):
    indexes=np.arange(len(groups));rng.shuffle(indexes)
    sums={0:()}
    for i in indexes:
        size=len(groups[i][1])
        for total,subset in list(sums.items())[::-1]:
            j=total+size
            if j<=target and j not in sums:sums[j]=subset+(i,)
        if target in sums:break
    if target not in sums:raise ValueError(f'No group subset reaches {target}')
    return {groups[i][0] for i in sums[target]}


def assign_splits(keys):
    groups=defaultdict(list)
    for key in keys:groups['/'.join(key.split('/')[:2])].append(key)
    mixes=defaultdict(list)
    for group,items in sorted(groups.items()):mixes[group.split('/')[0]].append((group,items))
    rng=np.random.default_rng(SEED)
    allocation={}
    # Exact 20/75/24 run split; complete operating points stay together.
    sizes={'binary':(0,2),'acetone':(5,4),'butan':(15,18)}
    for mix,items in sorted(mixes.items()):
        category=next(t for t in sizes if t in mix)
        n_dl,n_test=sizes[category]
        selected_dl=choose_subset(items,n_dl,rng)
        remaining=[x for x in items if x[0] not in selected_dl]
        selected_test=choose_subset(remaining,n_test,rng)
        for group,_ in items:
            allocation[group]='DL' if group in selected_dl else ('UL_test' if group in selected_test else 'UL_train')
    roles={k:allocation['/'.join(k.split('/')[:2])] for k in keys}
    assert Counter(roles.values())=={'DL':20,'UL_train':75,'UL_test':24}
    return roles,allocation


def save_npz(path,**arrays):
    path.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(path,**arrays)


def dump_csv(path,rows):
    if not rows:return
    with path.open('w',newline='',encoding='utf-8') as fh:
        writer=csv.DictWriter(fh,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def build(raw,out):
    paths={}
    for prefix in ('01_Batch_','02_Batch_','14_Batch_'):
        found=list(raw.glob(prefix+'*.zip'))
        if len(found)!=1:raise FileNotFoundError(f'Expected one {prefix}*.zip in {raw}')
        paths[prefix]=found[0]
    sensors_zip,actuators_zip=(zipfile.ZipFile(paths[k]) for k in ('01_Batch_','02_Batch_'))
    def lookup(archive):
        return {'/'.join(n.split('/')[-3:]):n for n in archive.namelist()
                if '/Operation/' in n and n.endswith('.csv')}
    sen,act=lookup(sensors_zip),lookup(actuators_zip)
    keys=sorted(set(sen)&set(act))
    if len(keys)!=119:raise ValueError(f'Expected 119 experiments, got {len(keys)}')
    roles,groups=assign_splits(keys)
    parameters={
        'sampling_interval_s':DT_S, 'output_window_s':WINDOW, 'window_stride_s':WINDOW,
        'candidate_delay_min_s':0, 'candidate_delay_max_s':CANDIDATE_MAX,
        'candidate_step_s':1, 'kernel_history_s':HISTORY,
        'synthetic_mode_delay_range_s':[int(TAU_MIN_S),int(TAU_MAX_S)],
        'n_equilibrium_stages':12, 'n_equivalent_liquid_sections':STAGES,
        'stage_height_m':1.5, 'c_holdup':30.42,
        'baseline_mean_lag_s':MEAN_BASE_S,
        'temperature_gain_s':TEMP_GAIN_S, 'temperature_scale':TEMP_SCALE,
        'flow_gain_s':FLOW_GAIN_S,'min_reflux_kg_h':MIN_FLOW,
        'reflux_active_fraction':ACTIVE_LIMIT,
        'flow_reference':'median valid window reflux within each run',
        'temperature_reference':'first complete output window in each run',
        'max_adjacent_delay_change_s':MAX_STEP_S,
        'boundary_check_previous_s':GUARD_POINTS,'boundary_switch_factor':GUARD_FACTOR,
        'excitation_gain':EXCITATION_GAIN,'excitation_dwell_s':list(EXCITATION_DWELL),
        'candidate_input_history_s':CANDIDATE_MAX,
        'full_response_history_s':HISTORY,
        'first_window_start_idx':FIRST_WINDOW,'seed':SEED,
        'output_noise_sd':0.0,
        'truth_definition':'unique integer mode of the complete causal 11-stage Erlang response kernel',
        'response_model':'per-window causal 11-stage discrete Erlang convolution, no independent input shift',
        'baseline_kernel_mode_s':int(np.floor((STAGES-1)*MEAN_BASE_S/STAGES)),
        'mode_scale_rule':'T_k=(d_k+0.5)/(stages-1); discrete kernel has unique mode d_k',
        'synthetic_drivers':'T703/FT704 mappings and numerical sensitivities are synthetic settings'
    }
    out.mkdir(parents=True,exist_ok=True)
    (out/'results').mkdir(exist_ok=True)
    (out/'raw').mkdir(exist_ok=True)
    (out/'results'/'parameters.json').write_text(json.dumps(parameters,indent=2,ensure_ascii=False),encoding='utf-8')
    (out/'results'/'group_split.json').write_text(json.dumps(groups,indent=2,ensure_ascii=False),encoding='utf-8')
    (out/'results'/'source_sha256.json').write_text(json.dumps({p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths.values()},indent=2),encoding='utf-8')
    manifest={'label_unit':'seconds','window_s':WINDOW,'candidate_delay_s':[0,CANDIDATE_MAX],
              'synthetic_mode_delay_bounds_s':[int(TAU_MIN_S),int(TAU_MAX_S)],
              'splits':{'DL':{'runs':20},'UL_train':{'runs':75},'UL_test':{'runs':24}},
              'reference_count':0}
    segments=[];windows=[];reference_count=0; counters=Counter()
    dl_rank={key:j for j,key in enumerate(k for k in keys if roles[k]=='DL')}
    for i,key in enumerate(keys):
        role=roles[key];run=f'Run{i+1:03d}';mix,point,file=key.split('/')
        sa=pd.read_csv(io.BytesIO(sensors_zip.read(sen[key])),usecols=['Time','T703','FT704'])
        aa=pd.read_csv(io.BytesIO(actuators_zip.read(act[key])),usecols=['Time','P701'])
        n=len(sa)
        if n!=len(aa):raise ValueError(f'Unequal lengths: {key}')
        if sa.Time.iloc[0]!=aa.Time.iloc[0] or sa.Time.iloc[-1]!=aa.Time.iloc[-1]:
            raise ValueError(f'Timestamps mismatch: {key}')
        flow=sa.FT704.to_numpy(dtype=float)
        temp=sa.T703.to_numpy(dtype=float)
        pump=aa.P701.to_numpy(dtype=float)
        if not (np.isfinite(flow).all() and np.isfinite(temp).all() and np.isfinite(pump).all()):
            raise ValueError(f'Nonfinite measurements: {key}')
        nwin=max(0,(n-FIRST_WINDOW)//WINDOW)
        x=synth_input(pump,key)
        target,tk,fk,af=process_targets(nwin,temp,flow)
        lag,capped,guarded = lag_path(target, x)
        q64 = np.stack([kernel(d) for d in lag]) if nwin else np.empty((0,HISTORY+1))
        y=output_signal(x,lag,n)
        starts=FIRST_WINDOW+np.arange(nwin)*WINDOW
        out_role=out/'semi-synthetic'/role
        save_npz(out_role/f'{run}.npz', x=x, y=y, time_s=np.arange(n,dtype=np.int32),
                 valid_history=np.arange(n)>=FIRST_WINDOW)
        gt_role=out/'GT'/role
        save_npz(gt_role/f'{run}.npz', window_start_idx=starts.astype(np.int32),
                 window_end_idx_exclusive=(starts+WINDOW).astype(np.int32),
                 window_tau_seconds=lag.astype(np.int16), q_kernel=q64.astype(np.float32),
                 process_target_seconds=target.astype(np.float32),
                 T703_window=tk.astype(np.float32), FT704_window_kgh=fk.astype(np.float32),
                 flow_active_fraction=af.astype(np.float32))
        # Reference indices are selected from the observed excitation. GT is used only to attach labels.
        if role=='DL':
            energy=np.asarray([float(np.std(np.diff(x[s:s+WINDOW].astype(float)))) for s in starts])
            count=1 if dl_rank[key]<3 or nwin<2 else 2
            chosen=np.sort(np.argsort(-energy,kind='stable')[:count]).astype(np.int32)
            reference_count+=len(chosen)
            extra={'reference_window_index':chosen,'reference_tau_seconds':lag[chosen].astype(np.int16)}
        else:
            extra={}
        save_npz(out/'labels'/role/f'{run}.npz',window_start_idx=starts.astype(np.int32),
                 window_end_idx_exclusive=(starts+WINDOW).astype(np.int32),**extra)
        segments.append({'segment_id':run,'role':role,'source_key':key,'mixture':mix,
                         'operating_point':point,'source_file':file,'n_samples':n,'n_windows':nwin,
                         'n_references':len(extra.get('reference_window_index',[])),
                         'boundary_capped':capped,'boundary_guarded':guarded})
        for j,s in enumerate(starts):
            windows.append({'segment_id':run,'role':role,'window_index':j,
                            'start_idx':int(s),'end_idx_exclusive':int(s+WINDOW)})
        counters[role]+=nwin
        if (i+1)%20==0:print(f'{i+1}/{len(keys)} experiments processed',flush=True)
    dump_csv(out/'results'/'segments.csv',segments)
    dump_csv(out/'results'/'windows.csv',windows)
    manifest['reference_count']=reference_count
    for role in ('DL','UL_train','UL_test'):
        manifest['splits'][role]['windows']=counters[role]
    (out/'labels'/'manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps(manifest,indent=2),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--raw',type=Path,default=Path('raw'))
    parser.add_argument('--out',type=Path,default=Path('.'))
    args=parser.parse_args()
    build(args.raw,args.out)
