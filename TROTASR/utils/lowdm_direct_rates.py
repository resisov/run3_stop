"""Direct LL/QCD score-rate bindings. No conditional total, auxiliary workspace or fit."""
from collections import Counter, defaultdict
from fnmatch import fnmatchcase
from pathlib import Path
from tempfile import TemporaryDirectory
import os
import re

import numpy as np
from TROTASR.utils.lowdm_score_templates import BASE, ERAS, configuration, weights
from TROTASR.utils.io import read_json, write_json


TARGET = re.compile(r'(Top|WJet|QCD)_(Nb1|Nb2plus)_(2022EE|2023BPix|2022|2023|2024|2025)')
OLD = re.compile(r'CMS_NPS26012_(ll|qcd)_norm_lowdm_(Nb1|Nb2plus)_inclusive')


def family(channel, proc):
    m = TARGET.fullmatch(proc)
    if not m:
        return None
    cr, mode = ('QCDCR','qcd') if m[1]=='QCD' else ('LLCR','ll')
    if channel not in (cr+'_lowdm_c1','SR_lowdm_c1'):
        return None
    return mode, m[2], m[3]


def rate(mode, nb, g):
    return f'CMS_NPS26012_{mode}_norm_lowdm_{nb}_score{g}'


def binding(ch, p, part):
    mode, nb, _ = family(ch,p)
    f=part['fractions']
    active=[j for j,x in enumerate(f[:5]) if x]
    if not active:  # no positive nominal overlap: retain native endpoint, unweighted
        return None
    if len(active)==1:
        return rate(mode,nb,active[0]), '1','[0.01,5]'
    terms='+'.join('('+format(f[g],'.17g')+')*@'+str(i) for i,g in enumerate(active))
    if any(f[g]<0 for g in active):
        terms='TMath::Max(0.,('+terms+'))'
    return ('ldmix_'+p+'_'+part['suffix'], '('+terms+')',
            ','.join(rate(mode,nb,j) for j in active))


def layout(ch,p,fr):
    groups=defaultdict(list)
    for i,row in enumerate(fr,1):
        # A CR's opposite Nb has no support; attach it to the fixed component if needed.
        groups[tuple(map(float,row))].append(i)
    out=[]
    for row,bins in groups.items():
        nz=[i for i,x in enumerate(row[:5]) if x]
        suf='fixed' if not nz else 'score'+str(nz[0]) if len(nz)==1 else 'row'+str(bins[0])
        out.append(dict(suffix=suf, bins=bins, fractions=row))
    return out


def read_rows(src):
    return [l.split() for l in src.read_text().splitlines()
            if l.strip() and not l.lstrip().startswith(('#','@'))]


def columns(rows):
    pp,ii=[r for r in rows if r[0]=='process']
    ch=next(r for r in rows if r[0]=='bin' and len(r)==len(pp))
    return list(zip(ch[1:],pp[1:])),ii[1:]


def write_shapes(rt,src,dst,cols):
    mats={};parts={};exceptions=[]; counts=Counter()
    for era in ERAS:
        mats[era]=(read_json(BASE/'merged/nominal'/era/'control_links.json.gz')['overlaps'],
                   configuration(era)['sr_binning']['category_labels'])
    with rt.TFile.Open(str(src),'READ') as old, rt.TFile.Open(str(dst),'RECREATE') as new:
        for ch in sorted({c for c,p in cols if c.endswith('_lowdm_c1')}):
            origin=old.GetDirectory(ch); target=new.mkdir(ch)
            procs=sorted({p for c,p in cols if c==ch and not p.startswith('signal_')},key=len,reverse=True)
            for p in procs:
                fam=family(ch,p)
                if fam:
                    fr=weights(ch.split('_')[0],p,fam[2],*mats[fam[2]])[0]
                    parts[ch,p]=layout(ch,p,fr)
            for key in origin.GetListOfKeys():
                k=key.GetName()
                p=next((p for p in procs if k==p or k.startswith(p+'_')),None)
                if p is None:continue
                end=k[len(p):]
                if end.startswith('_score'):continue
                h=key.ReadObj();h.SetDirectory(0);rt.SetOwnership(h,True)
                if not family(ch,p):
                    if target.WriteTObject(h,k)<=0:raise OSError(k)
                    continue
                for part in parts[ch,p]:
                    bins=part['bins']
                    y=sum(h.GetBinContent(i) for i in bins)
                    has_error=any(h.GetBinError(i)!=0 for i in bins)
                    if not end:
                        part['nominal']=y;part['supported']=bool(y or has_error)
                    if y or has_error:
                        part['supported']=True
                    if end and (part.get('nominal',0.)>0)!=(y>0):
                        exceptions.append(dict(channel=ch,process=p,part=part['suffix'],endpoint=end[1:],
                                               nominal=part['nominal'],varied=y))
                    name=p+'_'+part['suffix']+end
                    nh=h.Clone(name);nh.SetDirectory(0);rt.SetOwnership(nh,True);nh.Reset('ICES')
                    for ib in bins:
                        nh.SetBinContent(ib,h.GetBinContent(ib));nh.SetBinError(ib,h.GetBinError(ib))
                    if target.WriteTObject(nh,name)<=0:raise OSError(name)
                    counts[ch]+=1
    return {k:[s for s in v if s['supported']] for k,v in parts.items()},exceptions,dict(counts)


def card_text(rows, parts, rootname):
    cols,ids=columns(rows)
    by_id={};nxt=max(map(int,ids))+1;new=[];indices=[];rules=defaultdict(set)
    for i,(ch,p) in enumerate(cols):
        for s in parts.get((ch,p),[None]):
            name=p if s is None else p+'_'+s['suffix']
            if s is not None:
                rule=binding(ch,p,s)
                if rule:rules[rule,ch].add(name)
                if name not in by_id:by_id[name]=str(nxt);nxt+=1
            new.append((ch,name,ids[i] if s is None else by_id[name]));indices.append(i)
    ps=[r for r in rows if r[0]=='process'];out=[]
    for r in rows:
        if r[0]=='shapes' and r[1]=='*' and r[2].endswith('_lowdm_c1'):
            out.append([*r[:3],rootname,*r[4:]]);continue
        if r[1:2]==['rateParam'] and OLD.fullmatch(r[0]):continue
        if r[1:2]==['rateParam'] and any(fnmatchcase(c,r[2]) and fnmatchcase(p,r[3]) for c,p in parts):
            raise ValueError('Unmapped additional native rate on split column: '+str(r))
        if r[0]=='bin' and len(r)==len(cols)+1:r=['bin',*[x[0] for x in new]]
        elif r is ps[0]:r=['process',*[x[1] for x in new]]
        elif r is ps[1]:r=['process',*[x[2] for x in new]]
        elif r[0]=='rate':r=['rate',*[r[i+1] for i in indices]]
        elif r[1:2] in (['shape'],['lnN'],['shapeN2']):
            r=[*r[:2],*[r[2+i] for i in indices]]
        elif len(r)==len(cols)+2:raise ValueError(('unknown per-process row',r[:2]))
        if r[0] in ('jmax','kmax'):r=[r[0],'*']
        out.append(r)
    for ((name,expr,args),ch),names in sorted(rules.items()):
        if expr=='1':  # one declaration per family across eras, only if it selects exactly those columns
            pat=re.sub(r'_20(?:22EE|23BPix|22|23|24|25)_','_20*_',sorted(names)[0])
            for kind in sorted({p.split('_')[0] for p in names}):
                pp=kind+'_'+pat.split('_',1)[1]
                expected={p for p in names if p.startswith(kind+'_')}
                if expected=={p for c,p,_ in new if ch==c and fnmatchcase(p,pp)}:
                    out.append([name,'rateParam',ch,pp,expr,args])
                else:
                    out.extend([name,'rateParam',ch,p,expr,args] for p in sorted(expected))
        else:
            out.extend([name,'rateParam',ch,p,expr,args] for p in sorted(names))
    return '\n'.join(' '.join(r) for r in out)+'\n'


def build():
    import ROOT as rt
    rt.gROOT.SetBatch(True);rt.TH1.AddDirectory(False)
    out=BASE/'templates';rootname='templates_lowdm_direct.root'
    sources={tag:read_rows(out/('datacard_'+tag+'.txt.in')) for tag in ('cronly','T2tt_mStop1200_mLSP500')}
    cols=set(columns(sources['T2tt_mStop1200_mLSP500'])[0])
    with TemporaryDirectory(dir=out,prefix='.direct-') as td:
        td=Path(td)
        parts,exceptions,counts=write_shapes(rt,out/'templates_lowdm.root',td/rootname,cols)
        names=[]
        for tag,rows in sources.items():
            name='datacard_'+tag+'_direct.txt'
            relevant={k:v for k,v in parts.items() if k in set(columns(rows)[0])}
            card=card_text(rows,relevant,rootname)
            header='# LL and QCD: direct shared score rates. No inclusive or total-preserving LL/QCD factor.\n'
            header+='# Native photon inputs retained; this source does not install the adopted photon score operator. Not a released fit card.\n'
            (td/name).write_text(header+card);names.append(name)
        rec=dict(cards=names,template=rootname,free_ll_qcd_rates=20,
                 lowdm_histograms_written=counts,native_zero_support_transitions=exceptions,
                 photon_status='native inputs unchanged; adopted photon operator not yet bound in standalone text',
                 fit_ready=False,workspace_built=False,fit_started=False)
        for n in [rootname,*names]:os.replace(td/n,out/n)
        write_json(out/'direct_rates.json',rec)
    return rec
