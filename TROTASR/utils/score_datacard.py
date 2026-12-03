"""Declarative low-dM score transfers for standard Combine text datacards.

Keep original histogram processes and their autoMCStats intact. An additional
zero-error unit histogram in a single bin carries exactly the *change* of its
named process yield, zero at the central score. Its rateParam is in the card.
The extArg input supplies conditional native bin yields (not fitted values)
and the per-era normalization. It contains no data or ModelConfig.
"""
from collections import defaultdict
from pathlib import Path
import math
import re
import numpy as np

from TROTASR.utils.paths import ERAS
from TROTASR.utils.io import read_json
from TROTASR.utils.statistics_model import combine_name
from TROTASR.utils.lowdm_control_links import CR_PROCESSES, SR_PROCESSES, GROUPS, era_projection
from TROTASR.gnn4lowdm.configuration import configuration


def parameters(region, nb):
    return [combine_name(f'ldlink_{region.lower()}_{nb.lower()}_logshape{i}') for i in range(1,5)]


def score_expr(row, theta):
    """Return the signed nominal mixture, flooring only its varied total."""
    a=np.asarray(row,dtype=float)
    if a.shape!=(5,) or not np.isfinite(a).all(): raise ValueError('Invalid score row')
    if a.sum()<=0: return None
    f=a/a.sum()
    vals=['1']+['exp('+t+')' for t in theta]
    expr='('+'+'.join(f'({v:.17g})*{t}' for v,t in zip(f,vals) if v)+')'
    return 'TMath::Max(0.,'+expr+')' if np.any(a<0) else expr


def used_args(expr, args):
    # ROOT 6.30 snapshots do not reliably recycle unused positional servers.
    used=sorted({int(n) for n in re.findall(r'@(\d+)',expr)})
    return re.sub(r'@(\d+)',lambda m:'@'+str(used.index(int(m[1]))),expr),[args[i] for i in used]


def score_inputs(rt, native, reference, merged, dest):
    """Export pre-score conditional responses; never open a RooAbsData or change a ModelConfig."""
    from TROTASR.workflows.cr_linked_workspace import GNN, RECOIL_BY_GROUP
    dest=Path(dest)
    out=rt.RooWorkspace('response')
    adopt=getattr(out,'import')
    nodes={}
    def put(v):
        if v.GetName() in nodes:raise ValueError('Duplicate '+v.GetName())
        nodes[v.GetName()]=v
        return v
    def args(xs):
        a=rt.RooArgList()
        for v in xs:a.add(v)
        return a
    def formula(name,expr,xs):
        expr,xs=used_args(expr,xs)
        return put(rt.RooFormulaVar(name,name,expr,args(xs)))
    def add(name,xs):return put(rt.RooAddition(name,name,args(xs)))
    def product(name,xs):return put(rt.RooProduct(name,name,args(xs)))
    terms=[]; norm_rows={}; samples={}; signed=[0,0]; checks={}
    with rt.TFile.Open(str(native)) as base, rt.TFile.Open(str(reference)) as ref:
        w=base.Get('w'); prev=ref.Get('w'); lim=prev.var(combine_name(GNN[0])) or prev.var(GNN[0])
        bounds=[lim.getMin(),lim.getMax()]
        # Share original fit variables by name. All other objects and
        # coordinates are private, so an extArg cannot shadow a native PDF.
        floating={v.GetName() for v in w.allVars() if not v.isConstant()}-{'CMS_th1x','r'}
        shared=','.join(sorted(floating))
        def fixed(name,value):
            v=rt.RooRealVar(name,name,value);v.setConstant(True);return put(v)
        centers=[fixed(f'ldcenter{i}',i+.5) for i in range(30)]
        frozen=[n for nb in GROUPS for n in RECOIL_BY_GROUP[nb]]
        for ch in ['SR',*CR_PROCESSES]:
            prop=w.function('prop_bin'+ch+'_lowdm_c1')
            if not prop: raise ValueError(ch)
            suffix='ldinput_'+ch
            if adopt(prop,rt.RooFit.RenameAllNodes(suffix),rt.RooFit.RenameAllVariablesExcept(suffix,shared),
                     rt.RooFit.Silence()):raise ValueError('Could not copy '+ch)
            pp=out.function(prop.GetName()+'_'+suffix)
            samples[ch]={}
            for ix,(f,c) in enumerate(zip(pp.funcList(),pp.coefList())):
                proc=f.getStringAttribute('combine.process')
                samples[ch][proc]=(ix,f,c,pp)
            for n in ('CMS_th1x','r'):
                v=out.var(n+'_'+suffix)
                if v:
                    if n=='r':v.setVal(0.)
                    v.setConstant(True)
        def raw(ch,p,k):
            ix,f,c,pp=samples[ch][p];name=f'ldraw_{ch}_{p}_s{k}'
            val=nodes.get(name)
            if val:return val
            wrap=put(rt.CMSHistFuncWrapper(name+'_shape','',centers[k],f,pp,ix))
            return product(name,[wrap,c])
        for era in ERAS:
            cfg=configuration(era);cats=cfg['sr_binning']['category_labels']
            mat=era_projection(read_json(Path(merged)/era/'histograms.json.gz'),cfg,era)
            for g,nb in enumerate(GROUPS):
                for reg,families in CR_PROCESSES.items():
                    labels=parameters(reg,nb)
                    theta=[nodes.get(n) or put(rt.RooRealVar(n,n,0.,*bounds)) for n in labels]
                    def selected(ch,family):
                        pat=family+'_'+nb+(r'_u[0-4]' if family in ('ZJet','PhotonJet') else '')+'_'+era
                        names=[p for p in samples[ch] if re.fullmatch(pat,p)]
                        if not names:raise ValueError((ch,pat))
                        return names
                    def denom(ch,items):
                        pre=f'ldref_{ch}_{reg}_{nb}_{era}'
                        y=[nodes[u] for u,_ in items]
                        terms_=[formula(pre+'_term'+str(i),'@0*('+score_expr(a,['@1','@2','@3','@4'])+')',
                                        [val,*theta]) for i,(val,(_,a)) in enumerate(zip(y,items))]
                        den=formula(pre,'@0/@1',[add(pre+'_weighted',terms_),add(pre+'_total',y)])
                        if not math.isclose(den.getVal(),1.,rel_tol=1e-8):raise ValueError(pre)
                        norm_rows[pre]=items
                        return pre
                    ci=[]
                    for fam in families:
                        for p in selected(reg,fam):
                            for j in range(5):
                                k=g*5+j;row=[float(i==j) for i in range(5)]
                                y=raw(reg,p,k);ci.append((y.GetName(),row))
                                terms.append(dict(channel=reg,era=era,proc=p,group=nb,bin=k,
                                                  raw=y.GetName(),row=row,pars=labels,ref=f'ldref_{reg}_{reg}_{nb}_{era}'))
                    crnorm=denom(reg,ci)
                    si=[]
                    for fam in SR_PROCESSES[reg]:
                        for p in selected('SR',fam):
                            u=re.search(r'_u([0-4])_',p)
                            u=int(u[1]) if u else None
                            for catidx,cat in enumerate(cats):
                                if cat.split('_')[0]!=nb:continue
                                tab=mat[cat,fam]['sumw']
                                cells=tab.sum(2) if u is None else tab[:,:,u] if u<4 else tab[:,:,4:].sum(2)
                                for j,a in enumerate(cells):
                                    k=catidx*5+j;y=raw('SR',p,k);v=y.getVal()
                                    if not math.isfinite(v) or v<0:raise ValueError((p,k,v))
                                    if a.sum()<=0:
                                        if abs(v)>1e-8:raise ValueError((p,k,'nonzero native yield without support',v))
                                        signed[1]+=bool(np.any(a<0));continue
                                    signed[0]+=bool(np.any(a<0))
                                    row=a.tolist();si.append((y.GetName(),row))
                                    terms.append(dict(channel='SR',era=era,proc=p,group=nb,bin=k,raw=y.GetName(),
                                          row=row,pars=labels,ref=f'ldref_SR_{reg}_{nb}_{era}' if reg=='GCR' else crnorm))
                    if reg=='GCR':denom('SR',si)
            print('score card input:',era,flush=True)
        if signed!=[50,22]:raise ValueError(('signed overlap coverage',signed))
        # One import per channel transfers its shared DAG; the rateParam rows
        # below explicitly refer to individual named terms in that DAG.
        bundles={}; saved=rt.RooWorkspace('response')
        for ch in ('SR',*CR_PROCESSES):
            names=sorted({t['raw'] for t in terms if t['channel']==ch} |
                         {k for k in norm_rows if k.startswith('ldref_'+ch+'_')})
            n='ldinputs_'+ch; term=add(n,[nodes[v] for v in names]);bundles[ch]=n
            if getattr(saved,'import')(term,rt.RooFit.RecycleConflictNodes(),rt.RooFit.Silence()):raise ValueError(n)
        if len(saved.allData()) or saved.obj('ModelConfig'):raise ValueError('Not a response-only input')
        if saved.writeToFile(str(dest),False):raise OSError(dest)
        return dict(terms=terms,norms=norm_rows,bundles=bundles,bounds=bounds,frozen=frozen,signed=signed)


def attach(card, spec, response_path, bins_path):
    """Write executable rateParams, not comments or workspace edits."""
    rows=[r.split() for r in card.splitlines() if r.strip() and not r.lstrip().startswith('#')]
    chans=next(r[1:] for r in rows if r[0]=='bin')
    proc,ids=[r for r in rows if r[0]=='process']; n=len(ids)-1
    cb=next(r for r in rows if r[0]=='bin' and len(r)==n+1)
    rate=next(r for r in rows if r[0]=='rate')
    idx=next(i for i,r in enumerate(rows) if r[0]=='shapes')
    shapes=[]; ex=[]; rp=[]; extras=[]; pm={}; nex=max(map(int,ids[1:]))+1
    for reg in CR_PROCESSES:
        for nb in GROUPS:
            for name in parameters(reg,nb):
                limits=','.join(repr(float(x)) for x in spec['bounds'])
                ex.extend([[name,'extArg','0',f'[{limits}]'],[name,'flatParam']])
    for ch,name in spec['bundles'].items():
        if ch+'_lowdm_c1' in chans:ex.append([name,'extArg',response_path+':response:RecycleConflictNodes'])
    grouped=defaultdict(list)
    for t in spec['terms']:
        ch=t['channel']+'_lowdm_c1'
        if ch in chans:grouped[ch,t['proc'].split('_')[0],t['bin']].append(t)
    for (ch,p,k),tt in grouped.items():
        # One zero-error unit basis per physical process/bin, not per era
        # or recoil slice. Sum the *same* explicit era-dependent corrections.
        key=p+f'_scoreDelta{k}'
        shapes.append(['shapes',key,ch,bins_path,f'{ch}_s{k}'])
        if key not in pm:pm[key]=str(nex);nex+=1
        extras.append((ch,key,pm[key]))
        variables=[];pieces=[]
        def ref(name):
            if name not in variables:variables.append(name)
            return '@'+str(variables.index(name))
        for t in tt:
            raw,den=ref(t['raw']),ref(t['ref'])
            mix=score_expr(t['row'],[ref(n) for n in t['pars']])
            pieces.append(raw+'*(('+mix+')/'+den+'-1)')
        expr,variables=used_args('+'.join(pieces),variables)
        rp.append([f'lddelta_{ch}_{p}_s{k}','rateParam',ch,key,expr,','.join(variables)])
    for r in rows:
        if len(r)>1 and r[1] in ('shape','shapeN2','lnN','lnU','shapeN','gmN'):
            if len(r)!=n+(3 if r[1]=='gmN' else 2):raise ValueError(r[:2])
            r.extend(['-']*len(extras))
        if r[0] in ('kmax','jmax'):r[1]='*'
    for ch,key,num in extras:cb.append(ch);proc.append(key);ids.append(num);rate.append('-1')
    rows[idx:idx]=shapes
    rows.extend(ex+rp+[['nuisance','edit','freeze',n] for n in spec['frozen']])
    return '\n'.join(' '.join(r) for r in rows)+'\n'


def bin_templates(rt,dest):
    with rt.TFile.Open(str(dest),'RECREATE') as f:
        for reg in ('SR',*CR_PROCESSES):
            ch=reg+'_lowdm_c1';n=30 if reg=='SR' else 10
            for i in range(n):
                h=rt.TH1D(f'{ch}_s{i}','',n,0.,float(n));h.SetDirectory(0);h.Sumw2()
                h.SetBinContent(i+1,1.);h.SetBinError(i+1,0.);f.WriteObject(h,h.GetName())


def prepare_review(review,stage):
    """Stage the real CR and benchmark cards before changing any current card."""
    import os, shutil
    import ROOT as rt
    from TROTASR.utils.paths import ROOT
    from TROTASR.utils.io import write_json
    from TROTASR.workflows.combine_limits import fit_stack_limit
    fit_stack_limit();rt.gROOT.SetBatch(True)
    if rt.gSystem.Load('libHiggsAnalysisCombinedLimit')<0:raise RuntimeError('Combine library not found')
    rt.RooMsgService.instance().setGlobalKillBelow(rt.RooFit.ERROR)
    r=ROOT/'stats/run3/lowdm_control_links'
    bench=r/'impacts/benchmark'; cr=r/'cronly_systematic_test'
    stage=Path(stage);review=Path(review)
    cards=stage/'datacards';templates=stage/'templates'
    for d in [stage,cards,templates]:d.mkdir(exist_ok=True)
    for f in (review/'templates').glob('*.root'):
        if not (templates/f.name).exists():(templates/f.name).symlink_to(f)
    for f in (review/'datacards').glob('*.root'):
        if not (cards/f.name).exists():(cards/f.name).symlink_to(f)
    # A pre-score benchmark workspace can be reconstructed from the accepted
    # common histograms; it is a build input, never a required reviewer input.
    if not (bench/'native_workspace.root').is_file() or not (bench/'systematic_inputs.json').is_file():
        import subprocess
        from TROTASR.utils.lowdm_cr_card import make_card
        from TROTASR.workflows.combine_limits import runtime
        bench=stage/'native_inputs';bench.mkdir(exist_ok=True)
        make_card(rt,bench,benchmark=True)
        with (bench/'conversion.log').open('w') as log:
            subprocess.run(['text2workspace.py','card.txt','-m','120','-o','native_workspace.root'],
                    cwd=bench,env=runtime(stage/'runtime'),stdout=log,stderr=subprocess.STDOUT,check=True)
    for f in bench.glob('templates_lowdm_sr_*.root'):
        if not (templates/f.name).exists():shutil.copyfile(f,templates/f.name)
    specpath=stage/'score_model.json'
    spec=score_inputs(rt,bench/'native_workspace.root',ROOT/'stats/run3/top_pt/cronly/workspace.root',
                      r/'merged/nominal',templates/'score_response.root')
    write_json(specpath,spec)
    bin_templates(rt,templates/'score_delta_bins.root')
    # The generated text refers only to portable paths in the review package.
    def portable(text,benchmark):
        rows=[]
        for line in text.splitlines():
            a=line.split()
            if not a:continue
            if a[0]=='shapes':
                f=Path(a[3]);dst=(cards if a[1]=='data_obs' else templates)/f.name
                if a[1].startswith('signal_'):
                    dst=templates/'score_nominal_signals.root'
                    a[4]+='_T2tt_mStop1200_mLSP500'
                elif not dst.is_file():
                    raise ValueError('Missing portable input '+str(dst))
                a[3]=os.path.relpath(dst,cards)
            rows.append(' '.join(a))
        return attach('\n'.join(rows),spec,'../templates/score_response.root','../templates/score_delta_bins.root')
    benchname='datacard_T2tt_mStop1200_mLSP500.txt'
    for name,src in [(benchname,bench/'card.txt'),('datacard_cronly.txt',cr/'card.txt')]:
        (cards/name).write_text(portable(src.read_text(),name==benchname))
    with rt.TFile.Open(str(bench/'signal.root')) as f, rt.TFile.Open(str(templates/'score_nominal_signals.root'),'RECREATE') as out:
        for era in ERAS:
            for mode in ('highdm','lowdm'):
                k=f'SR_{mode}_c1_signal_{era}'
                h=f.Get(k)
                if not h:raise ValueError(k)
                out.WriteObject(h,k+'_T2tt_mStop1200_mLSP500')
    write_json(stage/'inputs.json',dict(native=str(bench/'native_workspace.root')))
    print('Staged current benchmark and CR card',flush=True)


def verify_stock(rt, spec, original, converted, *, sr):
    """Compare actual stock Combine bin predictions to independent signed-score arithmetic."""
    from TROTASR.workflows.cr_linked_workspace import _processes,_yield_vector
    rt.gROOT.SetBatch(True);rt.gSystem.Load('libHiggsAnalysisCombinedLimit')
    channels=['LLCR','QCDCR','GCR']+(['SR'] if sr else [])
    terms=[t for t in spec['terms'] if t['channel'] in channels]
    coeffs=sorted({n for t in terms for n in t['pars']})
    if len(coeffs)!=24:raise ValueError('Incomplete coefficients')
    worst=0.;trials=0
    with rt.TFile.Open(str(original)) as inp,rt.TFile.Open(str(converted)) as out:
        a,b=inp.Get('w'),out.Get('w')
        if not a or not b:raise ValueError('Two readable workspaces required')
        for n in coeffs:
            t=b.var(n)
            # The adopted card was printed with %g. Either representation is
            # the same approved log-weight domain; do not round or change the fit.
            accepted=[spec['bounds'],[float('%g'%x) for x in spec['bounds']]]
            if not t or t.isConstant() or [t.getMin(),t.getMax()] not in accepted:raise ValueError(n)
            for cfg in ('ModelConfig','ModelConfig_bonly'):
                if not b.obj(cfg).GetPdf().dependsOn(t):raise ValueError((cfg,n))
        for n in spec['frozen']:
            if not b.var(n).isConstant():raise ValueError('Double counted '+n)
        def vec(w,ch):
            x=w.var('CMS_th1x');old=x.getVal();p=w.function('prop_bin'+ch)
            n=118 if ch=='SR_highdm_c1' else 30 if ch=='SR_lowdm_c1' else 10
            try:
                vals=[]
                for j in range(n):x.setVal(j+.5);vals.append(p.getVal())
                return np.array(vals)
            finally:x.setVal(old)
        def probes(w):
            raw={};native={};pairs={}
            for reg in channels:
                ch=reg+'_lowdm_c1';native[reg]=vec(w,ch);pairs[reg]=_processes(w,ch)
            for reg in channels:
                for p in {t['proc'] for t in terms if t['channel']==reg}:
                    yy=_yield_vector(w,*pairs[reg][p],30 if reg=='SR' else 10)
                    raw.update({f'ldraw_{reg}_{p}_s{k}':v for k,v in enumerate(yy)})
            return raw,native
        def one(values,raw,native):
            nonlocal worst,trials
            for n in coeffs:b.var(n).setVal(values.get(n,0.))
            pred={ch:v.copy() for ch,v in native.items()}
            def weight(row,names):
                rv=np.array(row); mixed=float(rv @ np.exp([0.,*[values.get(k,0.) for k in names]])/rv.sum())
                return max(0.,mixed) if (rv<0).any() else mixed
            norms={}
            for t in terms:
                n=t['ref']
                if n not in norms:
                    rows=spec['norms'][n]
                    norms[n]=sum(raw[y]*weight(v,t['pars']) for y,v in rows)/sum(raw[y] for y,v in rows)
                pred[t['channel']][t['bin']]+=raw[t['raw']]*(weight(t['row'],t['pars'])/norms[n]-1.)
            for reg in channels:
                calc=vec(b,reg+'_lowdm_c1');err=np.max(np.abs(calc-pred[reg]));worst=max(worst,float(err))
                if not np.allclose(calc,pred[reg],rtol=5e-6,atol=3e-6):
                    k=int(np.argmax(np.abs(calc-pred[reg])))
                    raise ValueError(('stock response mismatch',reg,k,calc[k],pred[reg][k],values))
                if not np.allclose(vec(a,reg+'_highdm_c1'),vec(b,reg+'_highdm_c1'),rtol=2e-7,atol=1e-8):
                    raise ValueError('Changed high-dM '+reg)
            trials+=1
        raw,native=probes(a)
        one({},raw,native)
        for name in coeffs:
            for shift in (-.15,.15):one({name:shift},raw,native)
        mixed={n:(.15 if i%2 else -.15) for i,n in enumerate(coeffs)}
        # Check a real correlated experimental shape and the native per-bin
        # MC-stat response with score and ordinary nuisances nonzero together.
        mod=[]
        for n in ['CMS_NPS26012_scale_j_Total_2024','prop_binLLCR_lowdm_c1_bin0']:
            if not a.var(n) or not b.var(n):raise ValueError('Required test parameter absent: '+n)
            mod.append((n,a.var(n).getVal()));a.var(n).setVal(.35);b.var(n).setVal(.35)
        raw,native=probes(a);one(mixed,raw,native)
        for n,v in mod:a.var(n).setVal(v);b.var(n).setVal(v)
    return dict(trials=trials,coefficients=24,max_absolute_bin_difference=worst,sr_included=sr)


def publish_benchmark(review):
    """Release the actual converted impact point without waiting on 894 unrelated cards."""
    import os, shutil, fcntl
    import ROOT as rt
    from TROTASR.utils.io import write_json
    from TROTASR.workflows.combine_limits import fit_stack_limit
    fit_stack_limit()
    review=Path(review);stage=review/'.score-card-build';key='T2tt_mStop1200_mLSP500'
    receipt=review/'score_benchmark.json'
    with (review/'.cronly.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if receipt.is_file():return read_json(receipt)
        if (review/'score_cards.json').is_file():return read_json(review/'score_cards.json')
        if read_json(stage/'stock_conversions.json').get(key)!=0:raise ValueError('Benchmark conversion did not exit 0')
        src=stage/'datacards'/f'datacard_{key}.txt'
        structural=benchmark_structure(rt,stage/f'datacard_{key}.root',src)
        def install(src,dst):
            tmp=dst.with_name(dst.name+'.pending.'+str(os.getpid()))
            shutil.copyfile(src,tmp);os.replace(tmp,dst)
        for f in (stage/'templates').iterdir():
            if f.is_file() and not f.is_symlink():install(f,review/'templates'/f.name)
        install(stage/'score_model.json',review/'input/score_model.json')
        install(src,review/'datacards'/src.name)
        ws=review/'workspaces'/f'{key}.root'
        install(stage/f'datacard_{key}.root',ws)
        rec=dict(stock_conversion_verified=True,benchmark=key,relative_coefficients=24,
                 card='datacards/'+src.name,workspace='workspaces/'+ws.name,
                 score_scan_performed=False,stock_conversion_exit_code=0,
                 structural_checks=structural,scope='requested impact point only',observed_sr_used=False)
        write_json(receipt,rec)
        return rec


def benchmark_structure(rt,workspace,card):
    """Check identities only. No score values are varied and no PDF is evaluated."""
    rt.gSystem.Load('libHiggsAnalysisCombinedLimit')
    names={line.split()[0] for line in card.read_text().splitlines()
           if 'gnn_logshape_bin' in line and line.split()[1:2]==['flatParam']}
    if len(names)!=24:raise ValueError('Missing linked score declaration')
    with rt.TFile.Open(str(workspace)) as f:
        w=f.Get('w')
        if not w or not w.obj('ModelConfig') or not w.obj('ModelConfig_bonly'):
            raise ValueError('Missing stock likelihood')
        if not all(w.var(n) and not w.var(n).isConstant() for n in names):
            raise ValueError('Missing free score coefficient')
        if not w.cat('CMS_channel') or w.cat('CMS_channel').numTypes()!=8:
            raise ValueError('Expected the full eight-channel benchmark')
    return dict(model_configs=2,channels=8,card_score_parameters=len(names))


def complete_review(review,stage):
    """Install all points only after the stock conversions and response tests pass. No fits."""
    import fcntl,os,shutil
    from contextlib import ExitStack
    import ROOT as rt
    from TROTASR.utils.paths import ROOT
    from TROTASR.utils.io import write_json
    from TROTASR.workflows.combine_limits import fit_stack_limit
    fit_stack_limit()
    review=Path(review);stage=Path(stage);cards=stage/'datacards';tpl=stage/'templates'
    bench='T2tt_mStop1200_mLSP500'
    base=ROOT/'stats/run3/top_pt';low=ROOT/'stats/run3/lowdm_control_links'
    native=Path(read_json(stage/'inputs.json')['native'])
    spec=read_json(stage/'score_model.json')
    ready=read_json(stage/'stock_conversions.json')
    if ready!={k:0 for k in ('cronly',bench)}:raise ValueError('Both stock conversions must exit successfully')
    tests={k:verify_stock(rt,spec,native,stage/f'datacard_{k}.root',sr=k!='cronly') for k in ('cronly',bench)}
    write_json(stage/'score_response_checks.json',tests)
    grid=read_json(base/'grid/manifest.json')
    pts=[p for p in grid['points'] if p['fit_ready']]
    if len(pts)!=895 or len({(p['model'],p['mass']) for p in pts})!=895:raise ValueError('Expected accepted grid')
    # This is the merged topology: background, binning and all 24 links are
    # shared. The 12 signal shapes and their nominal yields follow EACH point.
    template=(cards/f'datacard_{bench}.txt').read_text()
    input_cols=None; invariant=None
    with ExitStack() as stack:
        files={}
        with rt.TFile.Open(str(tpl/'score_nominal_signals.root'),'UPDATE') as sig:
            for point in pts:
                model,mass=point['model'],point['mass'];key=f'{model}_{mass}'
                src=ROOT/point['card']
                raw=[r.split() for r in src.read_text().splitlines() if r.strip() and not r.lstrip().startswith('#')]
                cs=[r for r in raw if r[0] in ('process','bin','rate')]
                if input_cols is None:input_cols=cs
                elif cs!=input_cols:raise ValueError('Point-dependent background/process table: '+key)
                sigs=[r for r in raw if r[0]=='shapes' and r[1].startswith('signal_')]
                procs=next(r[1:] for r in cs if r[0]=='process')
                keep=[i for i,p in enumerate(procs) if not p.startswith('signal_')]
                common=[]
                for rr in raw:
                    if rr in sigs:continue
                    if rr[1:2] in (['shape'],['shapeN2'],['lnN']):
                        rr=rr[:2]+[rr[i+2] for i in keep]
                        if all(v=='-' for v in rr[2:]):continue
                    common.append(rr)
                if invariant is None:invariant=common
                elif common!=invariant:raise ValueError('Non-signal model differs for '+key)
                if len(sigs)!=12:raise ValueError('Twelve signal shapes required: '+key)
                for _,p,ch,fn,hname,*_ in sigs:
                    if not p.startswith('signal_') or not ch.startswith('SR_') or key not in hname:
                        raise ValueError((key,p,ch,hname))
                    name=ch+'_'+p+'_'+key
                    original=(src.parent/fn).resolve()
                    if original not in files:files[original]=stack.enter_context(rt.TFile.Open(str(original)))
                    h=files[original].Get(hname)
                    if not h or h.GetNbinsX()!=(30 if ch=='SR_lowdm_c1' else 118):raise ValueError((key,ch))
                    new=h.Clone(name);new.SetDirectory(0)
                    for ib in range(new.GetNcells()):new.SetBinError(ib,0.)
                    if sig.WriteTObject(new,name,'Overwrite')<=0:raise OSError(name)
                if key!=bench:(cards/f'datacard_{key}.txt').write_text(template.replace('_'+bench,'_'+key))
    rec=dict(stock_conversion_verified=True,signal_cards=len(pts),cr_cards=1,relative_coefficients=24,
             response_checks=tests,stock_conversion_exit_codes=ready,
             signed_positive_rows=spec['signed'][0],native_zero_rows=spec['signed'][1],
             fits_run=False,observed_sr_used=False,entry='datacards/datacard_<model>_<mass>.txt',
             benchmark_workspace=f'workspaces/{bench}.root',dependency='templates/score_response.root',
             transfer_table='input/score_model.json')
    # One atomic exchange replaces the entire datacards directory. Publish
    # new uniquely named common inputs first; unrelated existing templates and
    # diagnostics are not removed. Historical limit/impact products are untouched.
    with (review/'.cronly.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (review/'score_cards.json').exists():raise FileExistsError('Current card set already published')
        for f in tpl.iterdir():
            if f.is_symlink():continue
            os.replace(f,review/'templates'/f.name)
        for f in (review/'datacards').iterdir():
            dest=cards/f.name
            if dest.is_symlink():dest.unlink()
            if not dest.exists():os.link(f,dest)
        import ctypes
        libc=ctypes.CDLL(None,use_errno=True)
        exchange=libc.renameat2
        if exchange(-100,os.fsencode(cards),-100,os.fsencode(review/'datacards'),2)!=0:
            raise OSError(ctypes.get_errno(),'datacard directory exchange failed')
        for key in ('cronly',bench):os.replace(stage/f'datacard_{key}.root',review/'workspaces'/f'{key}.root')
        os.replace(stage/'score_model.json',review/'input/score_model.json')
        write_json(review/'score_cards.json',rec)
    return rec


def publish_score_cards(review, *, prepare_only=False):
    """Canonical card-stage entry point. Never executes combine or starts fits."""
    import fcntl,subprocess
    from concurrent.futures import ThreadPoolExecutor
    from TROTASR.utils.io import write_json
    from TROTASR.workflows.combine_limits import runtime
    review=Path(review)
    if (review/'score_cards.json').is_file():
        return read_json(review/'score_cards.json')
    stage=review/'.score-card-build';stage.mkdir(exist_ok=True)
    with (stage/'cards.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        prepare_review(review,stage)
        if prepare_only:return None
        env=runtime(stage/'runtime')
        def compile_card(label):
            name='datacard_'+label
            with (stage/(name+'.log')).open('w') as stream:
                cmd=['text2workspace.py',name+'.txt','-m','120','-o',str(stage/(name+'.root'))]
                if label=='cronly':cmd.append('--X-allow-no-signal')
                rc=subprocess.run(cmd,cwd=stage/'datacards',env=env,stdout=stream,stderr=subprocess.STDOUT).returncode
                print('stock text2workspace',label,rc,flush=True)
                return label,rc
        with ThreadPoolExecutor(max_workers=2) as pool:results=dict(pool.map(compile_card,('cronly','T2tt_mStop1200_mLSP500')))
        write_json(stage/'stock_conversions.json',results)
        if any(results.values()):raise RuntimeError(f'Canonical card conversion failed: {results}')
        return complete_review(review,stage)
