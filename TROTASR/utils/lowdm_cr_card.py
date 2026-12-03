"""Prepare the six-era CR-only card from the fixed-population low-dM replay."""
import os
import re
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from TROTASR.utils.paths import ERAS, ROOT
from TROTASR.utils.io import read_json, write_json
from TROTASR.utils.statistics_inputs import FAMILIES, UT_GROUPS, _gamma
from TROTASR.utils.statistical_templates import ALIASES
from TROTASR.utils.statistics_model import combine_name, nps_nuisance_name
from TROTASR.workflows.cr_linked_workspace import CSEV, GAMMA
from TROTASR.workflows.diagnostic_common import cr_channels
from TROTASR.workflows.lowdm_links import DIRECTORY, finished

BASE = ROOT / 'stats/run3/top_pt'
PHASES = ('nominal', 'jme', 'nonjme')
REGIONS = ('LLCR', 'QCDCR', 'GCR')


def component(tree, var, absolute, region, proc, field, gamma, era, rz=None):
    """Native ten-bin component, including the real GNN x recoil slice for photons."""
    family, *parts = proc.split('_')
    samples = FAMILIES[next(raw for raw, alias in ALIASES.items() if alias == family)]
    if region == 'SR':
        from TROTASR.gnn4lowdm.configuration import configuration
        cats=[(cat.split('_')[0],cat) for cat in configuration(era)['sr_binning']['category_labels']]
    else:
        cats=[('Nb1','Nb1'),('Nb2plus','Nb2')]
    result = np.zeros(5*len(cats))
    for i, (nb, category) in enumerate(cats):
        if parts and parts[0] != nb:
            continue
        if parts and parts[0] not in ('Nb1','Nb2plus'):
            raise ValueError(proc)
        nominal = tree['nominal'].get(region, {}).get(category, {})
        varied = tree[var].get(region, {}).get(category, {})
        for sample in samples:
            rec = varied.get(sample) if absolute else varied.get(sample, nominal.get(sample))
            if rec is None:
                continue
            if len(parts) == 2:
                if (region,family) not in (('GCR','PhotonJet'),('SR','ZJet')) or not re.fullmatch(r'u[0-4]',parts[1]):
                    raise ValueError(proc)
                u = int(parts[1][1:])
                q, s = _gamma(gamma,'lowdm',nb,u)
                if var in gamma.get('inclusive_ttbar_endpoints',{}):
                    qv, sv = _gamma(gamma['inclusive_ttbar_endpoints'][var],'lowdm',nb,u)
                    q = qv * sv / s
                if region=='SR':
                    q=rz.get(var,rz['nominal'])[nb]
                    if var in gamma.get('inclusive_ttbar_endpoints',{}):
                        q *= sv/s
                values = np.asarray(rec['gnn_recoil'][field])[:, UT_GROUPS[u]].sum(axis=1)
                values = values * (q*q if field == 'sumw2' else q)
            else:
                values = np.asarray(rec['gnn_score'][field])
            if values.shape != (5,) or not np.isfinite(values).all():
                raise ValueError((era,region,proc,var,field))
            result[5*i:5*i+5] += values
    return result if field == 'sumw2' else np.maximum(result, 0.)  # native prepare_bin convention


def normalize_source_rows(rows, base):
    """Map legacy declarations and the files supplying their ROOT keys together."""
    from TROTASR.utils.statistics_model import review_nuisance_names
    aliases = review_nuisance_names()
    shape_names = set()
    # Normalize the baseline BEFORE matching replay rows. Otherwise one physical
    # source becomes two nuisance parameters with overlapping low-dM endpoints.
    for row in rows:
        if row[0] in aliases:
            row[0] = aliases[row[0]]
        if len(row)>1 and row[1] in ('shape', 'shapeN2', 'lnN', 'param', 'flatParam'):
            if row[0] in shape_names:
                raise ValueError('Duplicate baseline declaration after NPS mapping: '+row[0])
            shape_names.add(row[0])
        if row[0] == 'shapes' and row[1] != 'data_obs':
            old = Path(row[3])
            if old.parent != base/'grid/templates':
                raise ValueError('Unexpected CR template source: '+str(old))
            row[3] = str(base/'review/templates'/old.name)
    return aliases


def impact_rows(root, out):
    """The real benchmark signal and the already accepted six CRs, joined by channel/process."""
    from TROTASR.workflows.cr_linked_workspace import prepare_card
    from TROTASR.utils.lowdm_control_links import REVISION
    src=BASE/'grid/datacards/datacard_T2tt_mStop1200_mLSP500.txt'
    cr=DIRECTORY/'cronly_systematic_test'
    state=read_json(cr/'state.json')
    if not state['complete'] or state['model_revision']!=REVISION or state['fitted_relative_shapes']!=24:
        raise ValueError('Current observed CR model required')
    with TemporaryDirectory(dir=out) as tmp:
        tmp=Path(tmp)
        # Start from the accepted pre-link card; never build a second set
        # of corrections on top of a previously delivered score card.
        native=[l.split() for l in src.read_text().splitlines() if l.strip()]
        for r in native:
            if r[0]=='shapes':r[3]=str((src.parent/r[3]).resolve())
        normalize_source_rows(native,BASE)
        baseline=tmp/'input.txt';baseline.write_text('\n'.join(' '.join(r) for r in native)+'\n')
        prepare_card(root,baseline,tmp/'card.txt',tmp/'signal.root',nominal_only_input=True)
        rows=[l.split() for l in (tmp/'card.txt').read_text().splitlines() if l.strip()]
        for r in rows:
            if r[0]=='shapes' and r[3]==str(tmp/'signal.root'): r[3]=str(out/'signal.root')
        os.replace(tmp/'signal.root',out/'signal.root')
    crrows=[l.split() for l in (cr/'card.txt').read_text().splitlines() if l.strip()]
    def columns(raw):
        p=next(r[1:] for r in raw if r[0]=='process')
        ch=next(r[1:] for r in raw if r[0]=='bin' and len(r)==len(p)+1)
        return list(zip(ch,p))
    dest=columns(rows);source=columns(crrows)
    cridx={pair:i for i,pair in enumerate(source)}
    if set(source)!={k for k in dest if not k[0].startswith('SR_')}: raise ValueError('CR columns differ')
    crsh={(r[2],r[1]):r for r in crrows if r[0]=='shapes'}
    for i,r in enumerate(rows):
        if r[0]=='shapes' and not r[2].startswith('SR_'): rows[i]=crsh[r[2],r[1]].copy()
    kinds={'shape','shapeN2','lnN'}
    new={r[0]:r for r in crrows if len(r)>1 and r[1] in kinds}
    old={r[0]:r for r in rows if len(r)>1 and r[1] in kinds}
    for name,r in new.items():
        if name not in old:
            nr=[name,r[1]]+['-']*len(dest)
            rows.insert(next(i for i,t in enumerate(rows) if t[1:2]==['rateParam']),nr);old[name]=nr
        if old[name][1]!=r[1]: raise ValueError('CR nuisance type changed: '+name)
    for name,r in old.items():
        for i,k in enumerate(dest):
            if k in cridx:r[i+2]=new[name][cridx[k]+2] if name in new else '-'
    # Shape-card observations can be explicit totals, not necessarily "-1".
    def obs(raw):
        head=next(r[1:] for r in raw if r[0]=='bin')
        line=next(r for r in raw if r[0]=='observation')
        return head,line
    a,v=obs(crrows); b,w=obs(rows)
    for i,k in enumerate(b):
        if k in a:w[i+1]=v[a.index(k)+1]
    return rows


def make_card(root, out, *, benchmark=False):
    import yaml
    src = BASE/'cronly/linked_card.txt'
    if benchmark:
        from TROTASR.utils.statistics_model import review_nuisance_names,build_rz_covariance,rz_value
        rows=impact_rows(root,out);aliases=review_nuisance_names()
    else:
        rows = [l.split() for l in src.read_text().splitlines() if l.strip()]
        aliases = normalize_source_rows(rows, BASE)
    target_regions=('SR',) if benchmark else REGIONS
    dictionary = tuple(map(re.compile, yaml.safe_load((ROOT/'input/systematics.yml').read_text())))
    cr_channels(src.read_text(), ERAS)
    procs = next(r[1:] for r in rows if r[0]=='process')
    channels = next(r[1:] for r in rows if r[0]=='bin' and len(r)==len(procs)+1)
    col = {p:i for i,p in enumerate(zip(channels,procs))}
    shape_rows = {r[0]:r for r in rows if len(r)>1 and r[1]=='shape'}
    old_names = set(shape_rows)
    report = dict(eras={}, excluded=['new background PDF/muR/muF','SR','new signal','VR'],
                  retained='native high-dM CR, observed CR data, background measurement, luminosity, eraScale, autoMCStats',
                  fixed_population=True, convention='absolute object endpoints; missing weight sample uses nominal')
    if benchmark:
        report.update(excluded=['new background PDF/muR/muF','signal systematics','VR'],
                      cr_card=str(DIRECTORY/'cronly_systematic_test/card.txt'),sr_observed_data_used=False)
    for phase in PHASES:
        inv = DIRECTORY/(phase+'.json')
        if not finished(inv,read_json(inv)):
            raise ValueError('Incomplete phase '+phase)
    with TemporaryDirectory(dir=out) as tmp, ExitStack() as stack:
        tmp=Path(tmp)
        sources={}
        for era in ERAS:
            gamma=read_json(BASE/'inputs'/era/'sgamma.json.gz')
            rz=None
            if benchmark:
                hi,lo=[read_json(BASE/'inputs'/era/(s+'.json.gz')) for s in ('rz_high','rz_low')]
                rz={}
                for v in ('nominal',*gamma.get('inclusive_ttbar_endpoints',{})):
                    rv=build_rz_covariance(hi if v=='nominal' else hi['inclusive_ttbar_endpoints'][v],
                                           lo if v=='nominal' else lo['inclusive_ttbar_endpoints'][v],era)
                    rz[v]={nb:rz_value(rv,'lowdm_'+nb) for nb in ('Nb1','Nb2plus')}
            payload={}
            for phase in PHASES:
                d=DIRECTORY/'merged'/phase/era
                p=read_json(d/'histograms.json.gz')
                cv=p['coverage']; c=p['contract']
                if (read_json(d/'histograms.summary.json')['status']!='complete' or p['status']!='complete'
                        or str(c['year'])!=era or c['event_population']!='fixed_nominal_lowdm_control_links_v1'
                        or cv['failed_files'] or cv['completed_files']!=cv['expected_files'] or not cv['full_input_inventory']):
                    raise ValueError('Incomplete low-dM input '+phase+'/'+era)
                payload[phase]={v:{r:t.get(r,{}) for r in target_regions} for v,t in p['histograms']['lowdm'].items()}
            pairs={}
            for ph in ('jme','nonjme'):
                tree=payload[ph]
                for name in sorted({v[:-2] for v in tree if v.endswith('Up')}):
                    public=combine_name(nps_nuisance_name(name,era))
                    if name+'Down' not in tree or public in pairs:
                        raise ValueError((era,ph,name))
                    pairs[public]=(ph,name,ph=='nonjme' or name in ('jer','jesTotal'))
                if set(tree)!={'nominal'}|{n+d for phase,n,_ in pairs.values() if phase==ph for d in ('Up','Down')}:
                    raise ValueError('Unmapped endpoint in '+ph+'/'+era)
            audit=report['eras'][era]=dict(inputs={ph:str(DIRECTORY/'merged'/ph/era/'histograms.json.gz') for ph in PHASES},
                produced=list(pairs),active={},flat=[],preserved=[],templates=0)
            counts=defaultdict(int); inherited=set()
            filename=('templates_lowdm_sr_' if benchmark else 'templates_lowdm_cr_')+era+'.root'
            with root.TFile.Open(str(tmp/filename),'RECREATE') as dst:
                for r in rows:
                    if (r[0]!='shapes' or r[1]=='data_obs' or r[1].startswith('signal_') or
                            not r[1].endswith('_'+era) or r[2] not in [reg+'_lowdm_c1' for reg in target_regions]):
                        continue
                    proc=r[1].rsplit('_',1)[0];region=r[2].split('_')[0];idx=col[r[2],r[1]]+2
                    if r[3] not in sources:
                        sources[r[3]]=stack.enter_context(root.TFile.Open(r[3],'READ'))
                    origin=sources[r[3]];native=origin.Get(r[4])
                    name=r[2]+'__'+r[1]; old_pattern=r[5]
                    bins=30 if benchmark else 10
                    if not native or native.GetNbinsX()!=bins:raise ValueError(r)
                    cent=component(payload['nominal'],'nominal',False,region,proc,'sumw',gamma,era,rz)
                    var2=component(payload['nominal'],'nominal',False,region,proc,'sumw2',gamma,era,rz)
                    y=[native.GetBinContent(i) for i in range(1,bins+1)]
                    v=[native.GetBinError(i)**2 for i in range(1,bins+1)]
                    if not np.allclose(cent,y,rtol=2e-6,atol=1e-7) or not np.allclose(var2,v,rtol=2e-6,atol=1e-7):
                        raise ValueError(f'CR central/MC variance mismatch: {era} {region}/{proc}: {cent-y}, {var2-v}')
                    def put(key, values):
                        h=native.Clone(key);h.SetDirectory(0)
                        for ib,(a,b) in enumerate(zip(values,var2),1):
                            h.SetBinContent(ib,float(a));h.SetBinError(ib,float(np.sqrt(b)))
                        dst.WriteObject(h,key)
                    put(name,cent); audit['templates']+=1
                    for public,(ph,raw,absolute) in pairs.items():
                        if public==combine_name(CSEV) and region=='GCR' and GAMMA.fullmatch(r[1]):
                            continue  # the native linked-card prescription excludes these PhotonJet columns
                        ends=[component(payload[ph],raw+d,absolute,region,proc,'sumw',gamma,era,rz) for d in ('Up','Down')]
                        active=any(not np.allclose(a,cent,rtol=1e-12,atol=1e-15) for a in ends)
                        if public not in shape_rows:
                            if not active:continue
                            if any(x[0]==public for x in rows):raise ValueError('Non-shape collision: '+public)
                            rr=[public,'shape']+['-']*len(procs);rows.insert(next(i for i,x in enumerate(rows) if len(x)>1 and x[1]=='rateParam'),rr);shape_rows[public]=rr
                        shape_rows[public][idx]='1' if active else '-'
                        if active:
                            if any(a.sum()<=0 for a in ends) or cent.sum()<=0:raise ValueError(f'Unsupported endpoint: {era} {region} {proc} {raw}')
                            for suffix,a in zip(('Up','Down'),ends):put(name+'_'+public+suffix,a)
                            counts[public]+=1
                    for public in old_names-set(pairs):
                        if shape_rows[public][idx]=='-':continue
                        for direction in ('Up','Down'):
                            hist=origin.Get(old_pattern.replace('$SYSTEMATIC',public+direction))
                            if not hist:raise ValueError((era,proc,public,direction))
                            dst.WriteObject(hist,name+'_'+public+direction)
                        inherited.add(public)
                    r[3:]=[str(out/filename),name,name+'_$SYSTEMATIC']
            audit.update(active=dict(counts),flat=sorted(set(pairs)-set(counts)),preserved=sorted(inherited))
            print('prepared',era,audit['templates'],'CR templates;',len(counts),'active replay nuisances',flush=True)
        rows=[r for r in rows if not (len(r)>1 and r[1]=='shape' and all(x=='-' for x in r[2:]))]
        for r in rows:
            if r[0]=='kmax':r[1]='*'
        declared={r[0] for r in rows if len(r)>1 and r[1] in ('shape','shapeN2','lnN','param','flatParam','rateParam')}
        if declared.intersection(aliases) or any(sum(bool(p.fullmatch(k)) for p in dictionary)!=1 for k in declared):
            raise ValueError('Not all CR parameters map to exactly one current NPS dictionary entry')
        report['nps_names']=dict(dictionary='input/systematics.yml',declarations=len(declared),legacy=0,
                                  shape_rows=sum(len(r)>1 and r[1]=='shape' for r in rows))
        card='\n'.join(' '.join(r) for r in rows)+'\n'
        if not benchmark: cr_channels(card,ERAS)
        for file in tmp.glob('*.root'):os.replace(file,out/file.name)
        (out/'card.txt').write_text(card)
        write_json(out/'systematic_inputs.json',report)
    return out/'card.txt'

