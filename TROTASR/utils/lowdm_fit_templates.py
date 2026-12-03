"""Finish the direct CR/SR text cards using measured TH1 endpoints.

The one low-dM template file also carries scalar template interpolants. No
ModelConfig, likelihood, postfit parameter value or data is copied into it.
Both cards run with unmodified text2workspace.py.
"""
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
import fcntl
import math
import os
import re
import shutil

from TROTASR.utils.io import read_json, write_json
from TROTASR.utils.lowdm_score_templates import BASE, ERAS
from TROTASR.utils.statistics_model import combine_name
from TROTASR.workflows.cr_linked_workspace import GNN_BY_GROUP


def input_rows(path):
    return [s.split() for s in path.read_text().splitlines()
            if s.strip() and not s.lstrip().startswith(('#','@'))]


def table(rows):
    proc,ids=[r for r in rows if r[0]=='process']
    bins=next(r for r in rows if r[0]=='bin' and len(r)==len(proc))
    return list(zip(bins[1:],proc[1:])),bins,proc,ids,next(r for r in rows if r[0]=='rate')


def fmt(x):
    return format(float(x),'.17g')


class Scalars:
    def __init__(self,rt):
        self.rt=rt
        self.keep={}
        self.exports={}
    def keepnode(self,v):
        self.keep[v.GetName()]=v
        return v
    def args(self,vs):
        a=self.rt.RooArgList()
        for v in vs:a.add(v)
        return a
    def constant(self,x):
        n='ldv_'+fmt(x).replace('-','m').replace('.','p').replace('+','a')
        if n not in self.keep:self.keepnode(self.rt.RooConstVar(n,n,x))
        return self.keep[n]
    def var(self,n,lo=-7.,hi=7.):
        if n not in self.keep:self.keepnode(self.rt.RooRealVar(n,n,0.,lo,hi))
        return self.keep[n]
    def expr(self,n,s,vs):
        return self.keepnode(self.rt.RooFormulaVar(n,n,s,self.args(vs)))
    def add(self,n,vs):
        return self.keepnode(self.rt.RooAddition(n,n,self.args(vs))) if vs else self.constant(0)
    def prod(self,n,vs):
        return self.keepnode(self.rt.RooProduct(n,n,self.args(vs))) if vs else self.constant(1)
    def asym(self,n,lo,hi,theta):
        return self.keepnode(self.rt.AsymPow(n,n,self.constant(lo),self.constant(hi),theta))
    def smooth(self,name):
        key='ldsmooth_'+name
        if key not in self.keep:
            self.expr(key,'(@0>=1?1:(@0<=-1?-1:0.125*@0*(15+@0*@0*(-10+3*@0*@0))))',[self.var(name)])
        return self.keep[key]
    def export(self,a):
        self.exports[a.GetName()]=a
        return a.GetName()
    def save(self,f):
        w=self.rt.RooWorkspace('ldtpl')
        bundle=self.add('ld_template_functions',list(self.exports.values()))
        if getattr(w,'import')(bundle,self.rt.RooFit.Silence()):raise RuntimeError('scalar template import failed')
        f.cd()
        if w.Write('ldtpl')<=0:raise OSError('Failed to persist template functions')


def profile(g,native,rows,tab,ch,p,bins,*,with_lumi):
    """Stock hist-mode 1: linear/quadratic bin morph, asympow of parent integrals.

    The MC error in CMSHistFunc is the original bin error times the *coefficient*,
    not the ratio of morphed bin yields. Keep those quantities separate.
    """
    i=tab.index((ch,p));dir_=native.GetDirectory(ch);h=dir_.Get(p);n=h.Integral()
    if n<=0:raise ValueError(('empty unsplit histogram',ch,p))
    base='ldt_'+ch+'_'+p
    cent={b:h.GetBinContent(b+1) for b in bins}
    errs={b:h.GetBinError(b+1) for b in bins}
    diffs={b:[] for b in bins};norms=[];lumi=[]
    for rr in rows:
        if rr[1:2] not in (['shape'],['lnN']):continue
        k=rr[i+2]
        if k=='-':continue
        name=rr[0];theta=g.var(name)
        if rr[1]=='lnN':
            if with_lumi:
                fac=float(k)
                lumi.append(g.expr(base+'_l_'+name,'exp(@0*'+fmt(math.log(fac))+')',[theta]))
            continue
        if k!='1':raise ValueError(('unhandled morph scale',k))
        a,z=[dir_.Get(p+'_'+name+s) for s in ('Up','Down')]
        A,Z=a.Integral(),z.Integral()
        if min(A,Z)<=0:raise ValueError(('null native parent endpoint',ch,p,name))
        if max(abs(A/n-1),abs(Z/n-1))>=1e-3:
            # ShapeTools names the constants using %.6f in this runtime.
            norms.append(g.asym(base+'_e_'+name,float('%f'%(Z/n)),float('%f'%(A/n)),theta))
        for b,y in cent.items():
            u=a.GetBinContent(b+1)*n/A-y;d=z.GetBinContent(b+1)*n/Z-y
            if u or d:diffs[b].append((name,u-d,u+d))
    shape_norm=g.prod(base+'_shape_norm',norms)
    coeff=g.prod(base+'_coef',[shape_norm,*lumi])
    raw={}
    for b in bins:
        vals=[];terms=[fmt(cent[b])]
        for name,d,s in diffs[b]:
            j=len(vals);vals.extend([g.var(name),g.smooth(name)])
            terms.append('0.5*@%d*((%s)+(%s)*@%d)'%(j,fmt(d),fmt(s),j+1))
        raw[b]=g.expr(base+'_b'+str(b),'TMath::Max(0.,('+ '+'.join(terms)+'))',vals) if vals else g.constant(cent[b])
    return shape_norm,coeff,raw,errs,cent


def unit(rt,folder,n,b,nbin):
    h=rt.TH1D(n,'',nbin,0,nbin);h.SetDirectory(0);h.Sumw2()
    h.SetBinContent(b+1,1);h.SetBinError(b+1,0)
    if folder.WriteTObject(h,n)<=0:raise OSError(n)


def photon(g,native,rows,tab,folder):
    ch='GCR_lowdm_c1';gbins=range(10)
    all_y=defaultdict(list);var=defaultdict(list);phot=defaultdict(list);pv=defaultdict(list)
    base_rate={r[0]:float(r[4]) for r in rows if r[1:2]==['rateParam'] and r[2]==ch and r[4][0].isdigit()}
    rates={}
    for r in rows:
        if r[1:2]!=['rateParam'] or r[2]!=ch:continue
        if r[4][0].isdigit():rates[r[3]]=float(r[4])
        else:
            m=re.fullmatch(r'\(@0\*([\d.eE+-]+)\)',r[4])
            if not m:raise ValueError(('unrecognized native photon rate',r))
            rates[r[3]]=base_rate[r[5]]*float(m[1])
    for cc,p in tab:
        if cc!=ch:continue
        _,cf,raw,errs,cent=profile(g,native,rows,tab,ch,p,gbins,with_lumi=True)
        if p in rates:cf=g.prod('ldg_rate_'+p,[cf,g.constant(rates[p])])
        fam=p.split('_')[0];era=p.split('_')[-1]
        for b in gbins:
            y=g.prod(f'ldg_y_{p}_{b}',[cf,raw[b]])
            all_y[b].append(y)
            if fam=='PhotonJet':phot[era,b].append(y)
            if errs[b]:
                v=g.expr(f'ldg_v_{p}_{b}','@0*@0*'+fmt(errs[b]**2),[cf])
                var[fam,b].append(v)
                if fam=='PhotonJet':pv[era,b].append(v)
    families=sorted({p.split('_')[0] for c,p in tab if c==ch})
    stats={};fy={};gy={};sn=[]
    for b in gbins:
        n=f'prop_bin{ch}_bin{b}';sn.append(n)
        th=g.var(n);vv=[g.add(f'ldg_v_{f}_b{b}',var[f,b]) for f in families]
        vtot=g.add(f'ldg_vtot{b}',vv)
        # sigma / sumw2 = 1/sqrt(sumw2); native zero-error bins have no shift.
        d=g.expr(f'ldg_stat_per_var{b}','(@1>0?@0/sqrt(@1):0)',[th,vtot])
        for fam,v in zip(families,vv):stats[fam,b]=g.prod(f'ldg_stat_{fam}_{b}',[v,d])
        total=g.add(f'ldg_native_all{b}',all_y[b])
        fy[b]=g.expr(f'ldg_floor{b}','TMath::Max(0.,-(@0+@1*@2))',[total,d,vtot])
        for era in ERAS:
            gy[era,b]=g.expr(f'ldg_gamma_{era}_{b}','@0+@1*@2',
                [g.add(f'ldg_ys_{era}_{b}',phot[era,b]),g.add(f'ldg_vs_{era}_{b}',pv[era,b]),d])
    delta=defaultdict(list)
    for off,nb in [(0,'Nb1'),(5,'Nb2plus')]:
        ws=[g.constant(1.)]+[g.expr('ldw_'+n,'exp(@0)',[g.var(combine_name(n),math.log(.01),math.log(5.))])
                               for n in GNN_BY_GROUP[nb]]
        for era in ERAS:
            ys=[gy[era,b] for b in range(off,off+5)]
            base=g.add('ldg_total_'+nb+era,ys)
            den=g.add('ldg_weighted_'+nb+era,[g.prod(f'ldg_t_{era}_{off+i}',[y,w]) for i,(y,w) in enumerate(zip(ys,ws))])
            for i,(y,w) in enumerate(zip(ys,ws)):
                b=off+i
                delta[b].append(g.expr(f'ldg_change_{era}_{b}','@0*(@1*@2/@3-1)',[y,w,base,den]))
    extra=[]
    for b in gbins:
        key='gcr_score_bin'+str(b);unit(g.rt,folder,key,b,10)
        for fam in families:
            terms=[stats[fam,b]]
            if fam=='PhotonJet':terms.extend(delta[b])
            if fam=='PhotonJet':terms.append(fy[b])  # only the native channel-level floor, zero in the physical fit region
            a=g.add(f'ldg_{fam}_response{b}',terms)
            extra.append((ch,f'{fam}_scoreCorrection{b}',key,g.export(a)))
    return extra,sn


def sr_zeroes(g,native,direct,base_rows,full,folder,outdir):
    ch='SR_lowdm_c1';tab=table(base_rows)[0];src=direct.GetDirectory(ch)
    parts=[];extra=[]
    for rec in read_json(outdir/'direct_rates.json')['native_zero_support_transitions']:
        p=rec['process'];k=p+'_'+rec['part'];h=src.Get(k);v=src.Get(k+'_'+rec['endpoint'])
        if rec['nominal']==0:
            bins=[i for i in range(30) if v.GetBinContent(i+1)]
            if any(h.GetBinError(i+1) for i in range(30)):raise ValueError(('nonzero residual MC error',p))
        else:bins=[i for i in range(30) if h.GetBinContent(i+1)]
        alpha,_,raw,_,cent=profile(g,native,base_rows,tab,ch,p,bins,with_lumi=False)
        if not rec['nominal']:
            # Replace only the *basis*. The rate at nominal is exactly zero.
            # All affected bins share a single originally one-sided endpoint.
            q=v.Clone('positive_basis_'+k);q.SetDirectory(0)
            for b in range(30):q.SetBinError(b+1,0)
            if folder.WriteTObject(q,q.GetName())<=0:raise OSError(k)
            b=bins[0]
            a=g.expr('ldz_'+k,'@0*@1/'+fmt(v.GetBinContent(b+1)),[alpha,raw[b]])
            parts.append((ch,k,q.GetName(),g.export(a)))
        else:
            b,=bins
            # Keep the nominal TH1 and its MC error. A separate zero-error
            # correction changes only its content, including the exact zero Down.
            parts.append((ch,k,None,g.export(alpha)))
            key='sr_bin'+str(b);unit(g.rt,folder,key,b,30)
            a=g.expr('ldz_diff_'+k,'@0*(@1-'+fmt(cent[b])+')',[alpha,raw[b]])
            extra.append((ch,k+'_content',key,g.export(a),k))
    return parts,extra


def wjet_parent_basis(native, direct, dest):
    """Keep the zero-yield error in its positive physical parent, not a null process.

    Parent minus its deterministic reference is zero in yield at every shape
    coordinate. Its error is precisely the fixed slice; all score slices keep
    their own errors and rates. Neither reference carries another score rate.
    """
    ch='SR_lowdm_c1';p='WJet_Nb2plus_2023BPix'
    src=native.GetDirectory(ch);split=direct.GetDirectory(ch)
    out=dest.mkdir('wjet_parent')
    for key in src.GetListOfKeys():
        n=key.GetName()
        if n!=p and not n.startswith(p+'_CMS_'):continue
        suf=n[len(p):]; orig=src.Get(n); fixed=split.Get(p+'_fixed'+suf)
        if not fixed or any(fixed.GetBinContent(i) for i in range(1,31)):
            raise ValueError(('fixed component is not error-only',n))
        for tag,carry in ((p,True),(p+'_reference',False)):
            h=orig.Clone(tag+suf);h.SetDirectory(0)
            for i in range(h.GetNbinsX()+2):
                h.SetBinError(i,fixed.GetBinError(i) if carry else 0.)
            if out.WriteTObject(h,tag+suf)<=0:raise OSError(tag+suf)


def bind_wjet_parent(rows,rootfile):
    ch='SR_lowdm_c1';p='WJet_Nb2plus_2023BPix';ref=p+'_reference'
    cols,cb,ps,ids,rate=table(rows);idx=cols.index((ch,p+'_fixed'))
    ps[idx+1]=p
    cb.append(ch);ps.append(ref);ids.append(str(max(map(int,ids[1:]))+1));rate.append('-1')
    for row in rows:
        if row[1:2] in (['lnN'],['shape'],['shapeN2']):row.append(row[idx+2])
    j=next(i for i,r in enumerate(rows) if r[0]=='shapes')
    rows[j:j]=[['shapes',name,ch,rootfile,'wjet_parent/'+name,'wjet_parent/'+name+'_$SYSTEMATIC'] for name in (p,ref)]
    # The signed reference is deterministic; it is NOT a free negative rate.
    rows.append(['wjet_parent_reference_subtraction','rateParam',ch,ref,
                 '(-1+0*@0)','CMS_NPS26012_ll_norm_lowdm_Nb2plus_score0'])


def finish_card(rows,gextra,stats,parts,sextra,rootfile,with_sr):
    cols,cb,ps,ids,rate=table(rows);maxid=max(map(int,ids[1:]));routes=[];rates=[]
    for r in rows:
        if r[0]=='shapes' and r[3]=='templates_lowdm_direct.root':r[3]=rootfile
    # If the original uses '*', expand it without changing any non-GCR setting.
    # Threshold -1 leaves the native hist-mode 1 morph in place without adding
    # a second copy of the ten Gaussian GCR constraints.
    autos=[r for r in rows if r[1:2]==['autoMCStats']]
    channels=next(r[1:] for r in rows if r[0]=='bin')
    for r in autos:
        if r[0]=='*':
            rows.remove(r)
            rows.extend([[c,'autoMCStats','-1' if c=='GCR_lowdm_c1' else r[2],*r[3:]] for c in channels])
        elif r[0]=='GCR_lowdm_c1':r[2]='-1'
    rows.extend([[s,'param','0','1','[-7,7]'] for s in stats])
    rows.append(['ld_template_functions','extArg',rootfile+':ldtpl:RecycleConflictNodes'])
    if with_sr:
        for ch,k,key,a in parts:
            i=cols.index((ch,k))
            for r in rows:
                if r[1:2]==['shape']:r[2+i]='-'
            if key:routes.append(['shapes',k,ch,rootfile,'basis/'+key])
            rates.append(['ld_abs_'+k,'rateParam',ch,k,'(@0)',a])
    extra=[(*e,None) for e in gextra]+(sextra if with_sr else [])
    for ch,k,key,a,inherit in extra:
        j=cols.index((ch,inherit)) if inherit else None
        maxid+=1;cb.append(ch);ps.append(k);ids.append(str(maxid));rate.append('-1')
        routes.append(['shapes',k,ch,rootfile,'basis/'+key])
        for r in rows:
            if r[1:2] in (['shape'],['lnN'],['shapeN2']):
                r.append(r[2+j] if inherit and r[1]=='lnN' else '-')
        rates.append(['ld_apply_'+k,'rateParam',ch,k,'(@0)',a])
        if inherit:
            mix=[r for r in rows if r[1:4]==['rateParam',ch,inherit] and r[0].startswith('ldmix_')]
            if len(mix)!=1:raise ValueError(('no unique signed-row mix',inherit))
            rates.append([mix[0][0],'rateParam',ch,k,*mix[0][4:]])
    i=next(i for i,r in enumerate(rows) if r[0]=='shapes');rows[i:i]=routes
    return '\n'.join(' '.join(r) for r in rows+rates)+'\n'


def build():
    import ROOT as rt
    from TROTASR.workflows.combine_limits import fit_stack_limit
    fit_stack_limit();rt.gSystem.Load('libHiggsAnalysisCombinedLimit')
    rt.gROOT.SetBatch(True);rt.TH1.AddDirectory(False)
    d=BASE/'templates';rootfile='templates_lowdm_fit.root'
    rootpath=d/rootfile
    with (d/'fit_templates.lock').open('a') as lock, TemporaryDirectory(dir=d,prefix='.bind-') as tmp:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);tmp=Path(tmp)
        base=input_rows(d/'datacard_T2tt_mStop1200_mLSP500.txt.in')
        direct=d/'templates_lowdm_direct.root';shutil.copyfile(direct,tmp/rootfile)
        g=Scalars(rt)
        with rt.TFile.Open(str(d/'templates_lowdm.root')) as native,rt.TFile.Open(str(direct)) as src,rt.TFile.Open(str(tmp/rootfile),'UPDATE') as dest:
            folder=dest.mkdir('basis')
            gx,st=photon(g,native,base,table(base)[0],folder)
            pp,xx=sr_zeroes(g,native,src,base,None,folder,d)
            wjet_parent_basis(native,src,dest)
            g.save(dest)
        for tag in ('cronly','T2tt_mStop1200_mLSP500'):
            p='datacard_'+tag
            rows=input_rows(d/(p+'_direct.txt'))
            if tag!='cronly':bind_wjet_parent(rows,rootfile)
            card=finish_card(rows,gx,st,pp,xx,rootfile,tag!='cronly')
            if tag!='cronly' and card.count('\nphotonScoreTo_')!=60:raise ValueError('Missing fixed prefit photon SR projection')
            (tmp/(p+'_fit.txt')).write_text(card)
        os.replace(tmp/rootfile,rootpath)
        for card in tmp.glob('*.txt'):os.replace(card,d/card.name)
        write_json(d/'fit_templates.json',dict(template=rootfile,photon_sr_factors=60,photon_stat_constraints=len(st),
                  direct_ll_qcd_rates=20,uncut_zero_endpoints=len(pp),sr_data_used=False,
                  native_model_copies=0,extra_runtime_root_files=0))
