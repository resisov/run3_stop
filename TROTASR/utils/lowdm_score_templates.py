"""Write low-dM score contributions as TH1s, without building a likelihood."""
from collections import Counter, defaultdict
from fnmatch import fnmatchcase
from os.path import relpath
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import numpy as np

from TROTASR.utils.io import read_json, write_json
from TROTASR.utils.lowdm_control_links import CR_PROCESSES, SR_PROCESSES
from TROTASR.utils.paths import ROOT, ERAS
from TROTASR.gnn4lowdm.configuration import configuration

BASE = ROOT/'stats/run3/lowdm_control_links'
FAMILIES = set(sum(SR_PROCESSES.values(), ()))


def weights(region, process, era, overlaps, categories):
    """Five fixed score contributions and one undeformed native remainder.

    Sumw may be signed. Sumw2 is apportioned using measured second moments,
    never the square of a signed yield fraction. Do not clip individual slices.
    """
    name = process.removesuffix('_'+era)
    parts = name.split('_')
    family = parts[0]
    if family not in (FAMILIES if region=='SR' else CR_PROCESSES[region]):
        return None
    nb = parts[1]
    if region!='SR':
        y = np.zeros((10,5))
        for j in range(5):
            y[(0 if nb=='Nb1' else 5)+j,j]=1.
        return y,y,False,0
    mom = {key: np.zeros((len(categories)*5,5)) for key in ('sumw','sumw2')}
    for ci,cat in enumerate(categories):
        if cat.split('_')[0]!=nb:continue
        for key,arr in mom.items():
            cube=np.asarray(overlaps[cat][family][key],dtype=float)
            if len(parts)==2:
                block=cube.sum(axis=2)
            else:
                u=int(parts[2][1:])
                block=cube[:,:,u] if u<4 else cube[:,:,4:].sum(axis=2)
            arr[ci*5:ci*5+5]=block
    w,v=mom['sumw'],mom['sumw2']
    total=w.sum(axis=1);var=v.sum(axis=1);use=total>0
    y=np.zeros((len(total),6));e=y.copy()
    np.divide(w,total[:,None],where=use[:,None],out=y[:,:5])
    np.divide(v,var[:,None],where=(use & (var>0))[:,None],out=e[:,:5])
    y[~use,5]=1.;e[~use | (var<=0),5]=1.
    return y,e,True,int(np.count_nonzero(use & (w.min(axis=1)<0)))


def _era(job):
    era,folder=job
    import ROOT as rt
    rt.gROOT.SetBatch(True);rt.TH1.AddDirectory(False)
    merged=BASE/'merged/nominal'/era/'control_links.json.gz'
    overlaps=read_json(merged)['overlaps']
    cats=configuration(era)['sr_binning']['category_labels']
    srcdir={'sr':BASE/'impacts/benchmark','cr':BASE/'cronly_systematic_test'}
    files=[srcdir[k]/f'templates_lowdm_{k}_{era}.root' for k in ('sr','cr')]
    count=Counter();fout=Path(folder)/f'templates_lowdm_{era}.root'
    with rt.TFile.Open(str(fout),'RECREATE') as out:
        natives=out.mkdir('native');slices=out.mkdir('score')
        for path in files:
            with rt.TFile.Open(str(path),'READ') as source:
                cache={}
                for key in source.GetListOfKeys():
                    name=key.GetName()
                    # These two MC template files contain no observations.
                    if not key.GetClassName().startswith('TH1') or '__' not in name:continue
                    region,part=name.split('__',1)
                    if region not in tuple(r+'_lowdm_c1' for r in ('SR',*CR_PROCESSES)):continue
                    if part.startswith(('data_obs','signal_')):continue
                    match=re.match(r'(.+?_'+re.escape(era)+r')(_.*)?$',part)
                    if not match:raise ValueError('Unknown era/process key '+name)
                    proc,syst=match.group(1),match.group(2) or ''
                    h=key.ReadObj()
                    if natives.WriteTObject(h,name)<=0:raise OSError(name)
                    count['native_endpoints' if syst else 'native_nominals']+=1
                    pair=(region,proc)
                    if pair not in cache:
                        cache[pair]=weights(region.split('_')[0],proc,era,overlaps,cats)
                        if cache[pair] is not None:count['signed_positive_rows']+=cache[pair][3]
                    spec=cache[pair]
                    if spec is None:continue
                    wy,wv,has_fixed,_=spec
                    # Wholly inactive columns outside Nb/recoil are zero in the source.
                    for s in range(wy.shape[1]):
                        label='scoreFixed' if has_fixed and s==5 else f'score{s}'
                        hn=f'{region}__{proc}_{label}{syst}'
                        new=h.Clone(hn);new.SetDirectory(0);new.Reset('ICES')
                        for i in np.flatnonzero((wy[:,s]!=0)|(wv[:,s]!=0)):
                            b=int(i)+1
                            new.SetBinContent(b,h.GetBinContent(b)*wy[i,s])
                            new.SetBinError(b,h.GetBinError(b)*float(np.sqrt(wv[i,s])))
                        if slices.WriteTObject(new,hn)<=0:raise OSError(hn)
                        count['score_endpoints' if syst else 'score_nominals']+=1
    print('wrote',era,fout.name,fout.stat().st_size,flush=True)
    return era,dict(file=fout.name,bytes=fout.stat().st_size,**count,
                    inputs=[str(p.relative_to(ROOT)) for p in [*files,merged]])


def card_layout(out,record):
    """One ordinary TH1 file for Combine's channel/process wildcard lookup.

    The process table, not the presence of a histogram, selects a contribution.
    These directives route shapes only; they do not define or simplify a fit.
    """
    from os import replace
    import ROOT as rt
    rt.gROOT.SetBatch(True);rt.TH1.AddDirectory(False)
    filename='templates_lowdm.root'
    if record.get('card_input',{}).get('file')==filename and (out/filename).is_file():
        return record
    counts=Counter()
    with TemporaryDirectory(dir=out,prefix='.layout-') as td:
        tmp=Path(td)
        with rt.TFile.Open(str(tmp/filename),'RECREATE') as f:
            dirs={r+'_lowdm_c1':f.mkdir(r+'_lowdm_c1') for r in (*CR_PROCESSES,'SR')}
            for era in ERAS:
                with rt.TFile.Open(str(out/record['eras'][era]['file']),'READ') as src:
                    for source in ('native','score'):
                        for key in src.GetDirectory(source).GetListOfKeys():
                            channel,process_key=key.GetName().split('__',1)
                            h=key.ReadObj()
                            if not h.InheritsFrom('TH1') or h.GetDimension()!=1:
                                raise ValueError('Expected a TH1: '+key.GetName())
                            h.SetDirectory(0);rt.SetOwnership(h,True)
                            h.SetName(process_key)
                            if dirs[channel].WriteTObject(h,process_key)<=0:raise OSError(process_key)
                            counts[channel]+=1
        includes={}
        for key,regions in [('cronly',tuple(CR_PROCESSES)),('sr_cr',(*CR_PROCESSES,'SR'))]:
            name='shapes_lowdm_'+key+'.inc'
            lines=['# Background shape routes only; insert in a card in this directory.',
                   '# Keep exact data_obs and signal shape rows; select backgrounds in the process table.',
                   '# Native parents and their score slices are alternatives, never additive inputs.']
            lines.extend(f'shapes * {reg}_lowdm_c1 {filename} $CHANNEL/$PROCESS $CHANNEL/$PROCESS_$SYSTEMATIC'
                         for reg in regions)
            (tmp/name).write_text('\n'.join(lines)+'\n')
            includes[key]=name
        for n in [filename,*includes.values()]:replace(tmp/n,out/n)
    record['card_input']=dict(file=filename,shape_rows=includes,histograms=dict(counts),
        format='ordinary TH1 only; channel/process[_systematicUp/Down]',
        scope='low-dM background template routing; not a fitted card',bytes=(out/filename).stat().st_size)
    write_json(out/'templates.json',record)
    return record


def _compact_era_rates(rows,columns):
    """Compress only identical native rateParams covering exactly the declared era columns."""
    groups=defaultdict(list)
    for j,r in enumerate(rows):
        if len(r)<5 or r[1]!='rateParam' or not r[2].endswith('_lowdm_c1'):continue
        m=re.fullmatch(r'(.+)_(2022EE|2023BPix|2022|2023|2024|2025)',r[3])
        if m:groups[(r[0],r[2],m[1],*r[4:])].append(j)
    skip=set();updates={}
    for (_,ch,base,*_),idx in groups.items():
        if len(idx)<2:continue
        pat=base+'_20*'
        wanted={rows[j][3] for j in idx}
        if len(wanted)!=len(idx) or wanted!={p for c,p in columns if c==ch and fnmatchcase(p,pat)}:continue
        updates[idx[0]]=[*rows[idx[0]][:3],pat,*rows[idx[0]][4:]]
        skip.update(idx[1:])
    return [updates.get(j,r) for j,r in enumerate(rows) if j not in skip]


def photon_card_projection():
    """Original six-era prefit photon projection; emit stock card rows, not RooFit objects."""
    import ROOT as rt
    from TROTASR.workflows.combine_limits import fit_stack_limit
    from TROTASR.workflows.cr_linked_workspace import (
        _weights, _projection_formula, donor_workspace, GNN, GNN_BY_GROUP, RECOIL_BY_GROUP)
    from TROTASR.utils.statistics_model import combine_name
    fit_stack_limit()
    rt.gSystem.Load('libHiggsAnalysisCombinedLimit')
    native=BASE/'impacts/benchmark/native_workspace.root'
    with rt.TFile.Open(str(native),'READ') as source, rt.TFile.Open(
            str(donor_workspace(ROOT/'stats/run3')),'READ') as bounds:
        w=source.Get('w'); ref=bounds.Get('w')
        pars=[];sr=[];frozen=[]
        for nb,public in GNN_BY_GROUP.items():
            ys=_weights(w,nb)
            names=[combine_name(s) for s in public]
            for n,source_name in zip(names,GNN):
                v=ref.var(combine_name(source_name)) or ref.var(source_name)
                pars.extend([[n,'extArg','0',f'[{v.getMin():.17g},{v.getMax():.17g}]'],[n,'flatParam']])
            for era in ERAS:
                for u in range(5):
                    p=f'ZJet_{nb}_u{u}_{era}'
                    sr.append([f'photonScoreTo_{p}','rateParam','SR_lowdm_c1',p,
                               _projection_formula(ys[era],u),','.join(names)])
            frozen.extend([['nuisance','edit','freeze',n] for n in RECOIL_BY_GROUP[nb]])
    return pars,sr,frozen


def native_card_sources(out):
    """Complete native benchmark inputs; the missing score operator is explicit, never a runnable surrogate."""
    from os import replace
    files={'T2tt_mStop1200_mLSP500':BASE/'impacts/benchmark/card.txt',
           'cronly':BASE/'cronly_systematic_test/card.txt'}
    photon_params,photon_sr,photon_freezes=photon_card_projection()
    with TemporaryDirectory(dir=out,prefix='.card-source-') as td:
        temp=Path(td)
        for tag,src in files.items():
            rows=[l.split() for l in src.read_text().splitlines() if l.strip() and not l.lstrip().startswith('#')]
            ps=next(r[1:] for r in rows if r[0]=='process')
            cs=next(r[1:] for r in rows if r[0]=='bin' and len(r)==len(ps)+1)
            cols=set(zip(cs,ps))
            rewritten=[];seen=set();covered=set()
            for r in rows:
                if r[0]!='shapes':
                    rewritten.append(r);continue
                _,p,ch=r[:3]
                if ch.endswith('_lowdm_c1') and p!='data_obs' and not p.startswith('signal_'):
                    if (ch,p) not in cols or not Path(r[3]).name.startswith(('templates_lowdm_cr_','templates_lowdm_sr_')):
                        raise ValueError('Unexpected low-dM input '+str(r[:4]))
                    covered.add((ch,p))
                    if ch not in seen:
                        rewritten.append(['shapes','*',ch,'templates_lowdm.root','$CHANNEL/$PROCESS','$CHANNEL/$PROCESS_$SYSTEMATIC'])
                        seen.add(ch)
                    continue
                if r[3]!='FAKE':r[3]=relpath((src.parent/r[3]).resolve(),out)
                rewritten.append(r)
            if covered!={(c,p) for c,p in cols if c.endswith('_lowdm_c1') and p!='data_obs' and not p.startswith('signal_')}:
                raise ValueError('Unrouted native low-dM background')
            if any('score_response.root' in x or 'score_delta_bins.root' in x for r in rewritten for x in r):
                raise ValueError('Workspace-derived helper input in native binding')
            rewritten=_compact_era_rates(rewritten,cols)
            if any(r[2:4] and (r[2],r[3]) not in cols for r in photon_sr) and tag!='cronly':
                raise ValueError('Missing ZJet target for the original photon projection')
            rewritten.extend(photon_params)
            if tag!='cronly':rewritten.extend(photon_sr)
            rewritten.extend(photon_freezes)
            dst='datacard_'+tag+'.txt.in'
            # Deliberately not a Combine input until the exact missing binding exists.
            # All eight/six channels and the native nuisance and rate rows stay visible.
            lines=['# Source for the standard card. Not a fitted model.',
                   '# Keep native MC statistics and the per-era, per-Nb conditional normalization.',
                   '# LLCR Top/WJet -> SR Top/WJet; QCDCR QCD -> SR QCD; GCR PhotonJet -> SR ZJet.',
                   '# No score scan, external response workspace, or frozen-denominator substitution.']
            lines.extend(' '.join(r) for r in rewritten)
            lines.append('@LOWDM_CONDITIONAL_SCORE_LINKS@')
            (temp/dst).write_text('\n'.join(lines)+'\n')
            print(tag,'native input:',len(covered),'explicit low-dM histogram routes ->',len(seen),
                  'wildcard routes;',len(rows),'->',len(rewritten),'native rows',flush=True)
        for p in temp.iterdir():replace(p,out/p.name)


def build():
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context
    out=BASE/'templates'
    if (out/'templates.json').is_file():
        result=card_layout(out,read_json(out/'templates.json'));native_card_sources(out)
        return result
    with TemporaryDirectory(dir=BASE,prefix='.templates-') as staging:
        folder=Path(staging)/'templates';folder.mkdir()
        with ProcessPoolExecutor(max_workers=len(ERAS),mp_context=get_context('fork')) as pool:
            eras=dict(pool.map(_era,[(e,str(folder)) for e in ERAS]))
        record=dict(eras=eras,era_order=list(ERAS),status='complete',format='TH1',scope='low-dM MC backgrounds only',
                    native='native/<channel>__<process>[_<systematic>Up/Down]: complete native template, not an additional process',
                    components='score/<channel>__<process>_score0..4[_<systematic>Up/Down]; SR scoreFixed is not reweighted',
                    yields='fixed nominal score partition of each native central and systematic endpoint; signed cells retained',
                    variances='measured nominal second-moment fractions applied to native bin variances',
                    signed_rule='apply positivity only to the weighted physical total; signed slices are not independent nonnegative Combine processes',
                    normalization='era and Nb shape normalization is a card parameterization, not baked into independent rates',
                    model_built=False,fit_run=False,sr_observations_used=False)
        write_json(folder/'templates.json',record)
        folder.rename(out)
    result=card_layout(out,record);native_card_sources(out)
    return result
