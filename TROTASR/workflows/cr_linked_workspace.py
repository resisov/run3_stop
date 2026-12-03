"""Transfer the adopted Photon CR model to blinded signal workspaces."""

import fcntl
import math
import re
from pathlib import Path

from TROTASR.utils.paths import ERAS, internal_path
from TROTASR.utils.io import read_json
from TROTASR.utils.statistics_model import combine_name


MODEL_REVISION = "photon_gnn_recoil_signal_nominal"
TOP_PT_MODEL_REVISION = "photon_gnn_both_nb_recoil_signal_nominal"
TOP_PT_CRONLY_REVISION = "tt_top_pt_tail500_photon_gnn_both_nb"
LOW = "GCR_lowdm_c1"
SR = "SR_lowdm_c1"
CSEV = "CMS_eff_g_CSEV_13p6TeV_2025"
PHOTON_GROUPS = ("Nb1", "Nb2plus")
GNN_BY_GROUP = {
    nb: tuple(f"gcr_lowdm_{nb.lower()}_gnn_logshape_bin{i}" for i in range(1, 5))
    for nb in PHOTON_GROUPS
}
RECOIL_BY_GROUP = {
    nb: tuple(f"CMS_NPS26012_sgamma_shape_lowdm_{nb}_bin{i}" for i in range(5))
    for nb in PHOTON_GROUPS
}
GNN = GNN_BY_GROUP["Nb1"]
RECOIL = RECOIL_BY_GROUP["Nb1"]
GAMMA = re.compile(r"PhotonJet_Nb(?:1|2plus)_u\d+_2025$")


def prepare_card(root, source, target, signal_file, *, nominal_only_input=False):
    """Remove signal uncertainty terms and keep only its nominal TH1 contents."""
    rows = [line.split() for line in source.read_text().splitlines()]
    processes, ids = [row[1:] for row in rows if row and row[0] == "process"]
    channels = next(row[1:] for row in rows if row and row[0] == "bin"
                    and len(row) == len(processes) + 1)
    signals = {i for i, value in enumerate(ids) if int(value) <= 0}
    if len(signals) != 12 or any(not channels[i].startswith("SR_") for i in signals):
        raise ValueError("Expected two signal channels per era and no CR signal")
    signal_shapes = {(channels[i], processes[i]) for i in signals}
    written, removed = set(), set()
    n_csev = 0
    files = {}
    try:
        with root.TFile.Open(str(signal_file), "CREATE") as output:
            if not output or output.IsZombie():
                raise OSError(f"Cannot create {signal_file}")
            for row in rows:
                if not row:
                    continue
                if row[0] == "shapes" and row[3] != "FAKE":
                    path = (source.parent / row[3]).resolve()
                    row[3] = str(path)
                    key = (row[2], row[1])
                    if key in signal_shapes:
                        if key in written:
                            raise ValueError(f"Duplicate nominal signal shape: {key}")
                        if path not in files:
                            files[path] = root.TFile.Open(str(path), "READ")
                        hist = files[path].Get(row[4])
                        if not hist or not hist.InheritsFrom("TH1") or hist.GetDimension() != 1:
                            raise ValueError(f"Missing nominal signal TH1: {row[4]}")
                        name = f"{row[2]}_{row[1]}"
                        clone = hist.Clone(name)
                        clone.SetDirectory(0)
                        for i in range(clone.GetNcells()):
                            clone.SetBinError(i, 0.)
                        output.WriteObject(clone, name)
                        row[3:] = [str(signal_file), name]
                        written.add(key)
                elif len(row) > 1 and row[1] in {"lnN", "shape", "shapeN", "shapeN2", "gmN"}:
                    offset = 3 if row[1] == "gmN" else 2
                    if len(row) != len(ids) + offset:
                        raise ValueError(f"Unexpected nuisance row: {row[0]}")
                    if any(row[i + offset] != "-" for i in signals):
                        removed.add(row[0])
                        for i in signals:
                            row[i + offset] = "-"
                    if combine_name(row[0]) == combine_name(CSEV):
                        for i, (channel, process) in enumerate(zip(channels, processes)):
                            if channel.startswith("GCR_") and GAMMA.fullmatch(process):
                                n_csev += row[i + offset] != "-"
                                row[i + offset] = "-"
                    if all(value == "-" for value in row[offset:]):
                        row.clear()
                elif len(row) > 1 and row[1] == "rateParam":
                    if any(row[2] in ("*", ch) and row[3] in ("*", proc)
                           for ch, proc in signal_shapes):
                        raise ValueError(f"Unexpected signal rateParam: {row[0]}")
                elif len(row) > 1 and row[1] == "autoMCStats":
                    if row != ["*", "autoMCStats", "10", "1", "1"]:
                        raise ValueError("Unexpected autoMCStats configuration")
                    row[:] = ["\n".join(
                        f"{ch} autoMCStats 10 {int(not ch.startswith('SR_'))} 1"
                        for ch in dict.fromkeys(channels))]
    finally:
        for handle in files.values():
            handle.Close()
    if written != signal_shapes or (not removed and not nominal_only_input) or not n_csev:
        raise ValueError("Incomplete signal/CSEV card transformation")
    # kmax can be '*' already; an explicit count would be stale.
    for row in rows:
        if row and row[0] == "kmax":
            row[:] = ["kmax", "*"]
    with target.open("x") as stream:
        stream.write("\n".join(" ".join(row) for row in rows) + "\n")
    return dict(signal_templates=len(written), removed_signal_terms=len(removed),
                removed_csev_columns=n_csev)


def _processes(w, channel):
    prop = w.function("prop_bin" + channel)
    if not prop or prop.ClassName() != "CMSHistErrorPropagator":
        raise ValueError(f"Missing native histogram likelihood for {channel}")
    return {a.getStringAttribute("combine.process"): (a, b)
            for a, b in zip(prop.wrapperList(), prop.coefList())}


def _yield_vector(w, wrapper, coefficient, bins, *, offset=0):
    x = w.var("CMS_th1x")
    saved = x.getVal()
    try:
        result = []
        for i in range(offset, offset + bins):
            x.setVal(i + .5)
            result.append(wrapper.getVal() * coefficient.getVal())
        return result
    finally:
        x.setVal(saved)


def _weights(donor, nb="Nb1"):
    """Read fixed prefit γ+jets Q·Sγ weights, not observed or fitted yields."""
    procs = _processes(donor, LOW)
    offset = 5 * PHOTON_GROUPS.index(nb)
    return {era: [_yield_vector(donor, *procs[f"PhotonJet_{nb}_u{u}_{era}"], 5, offset=offset)
                  for u in range(5)] for era in ERAS}


def _projection_formula(yields, recoil):
    total = [sum(row[g] for row in yields) for g in range(5)]
    row = yields[recoil]
    if (any(not math.isfinite(v) or v < 0 for v in total + row)
            or sum(row) <= 0 or sum(total) <= 0):
        raise ValueError(f"No supported Photon CR projection in recoil bin {recoil}")

    def weighted_average(values):
        fractions = [v / sum(values) for v in values]
        return "(" + "+".join([f"{fractions[0]:.17g}"] + [
            f"{value:.17g}*exp(@{i})" for i, value in enumerate(fractions[1:])]) + ")"

    return f"{weighted_average(row)}/{weighted_average(total)}"


def _import(root, w, node):
    if getattr(w, "import")(node, root.RooFit.RecycleConflictNodes(), root.RooFit.Silence()):
        raise ValueError(f"Failed to import {node.GetName()}")
    return w.arg(node.GetName())


def link_lowdm_controls(root, w, output, *, histogram_dir=None, bounds_source=None):
    """Attach each CR score deformation once, to a native (not previously linked) workspace.

    Keep the original CMSHistErrorPropagators and constraints. Add only the change
    in yields of the targeted processes. No observed bin enters a transfer weight.
    """
    import numpy as np
    from TROTASR.utils.lowdm_control_links import CR_PROCESSES, SR_PROCESSES, GROUPS, REVISION, era_projection
    from TROTASR.gnn4lowdm.configuration import configuration
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    if w.pdf("qgnn_cr_native_plus_delta") or w.obj("lowdm_score_revision"):
        raise ValueError("Use the native pre-link workspace, not a workspace with fitted/linked GNN corrections")
    cfg = w.obj("ModelConfig"); channels = {str(c.first) for c in w.cat("CMS_channel")}
    targets = {k:k+"_lowdm_c1" for k in CR_PROCESSES}
    if not set(targets.values()) <= channels or not cfg or not w.obj("ModelConfig_bonly"):
        raise ValueError("Both statistical models and all three low-dM control channels are required")
    with_sr = SR in channels
    if with_sr and histogram_dir is None:
        raise ValueError("Exact per-era MC score intersections are required for the SR")
    if with_sr:
        _require_nominal_signal(w)
    def args(seq):
        result=root.RooArgList()
        for n in seq: result.add(n)
        return result
    def node(name,expr,seq):
        return _import(root,w,root.RooFormulaVar(name,name,expr,args(seq)))
    def add(name,seq):
        return _import(root,w,root.RooAddition(name,name,args(seq)))
    def constant(name,val):
        return _import(root,w,root.RooConstVar(name,name,val))
    x = w.var("CMS_th1x")
    one = constant("ldlink_one",1.)
    procs = {ch:_processes(w,ch) for ch in (*targets.values(),*((SR,) if with_sr else ()))}
    shifts = {ch:[[] for _ in range(30 if ch==SR else 10)] for ch in procs}
    parameters = {}
    # Share the same unconstrained log-weight convention and numerical domain as
    # the adopted photon score fit. Do not load the fitted parameter values.
    bounds = bounds_source or w
    limits = bounds.var(combine_name(GNN[0])) or bounds.var(GNN[0])
    if not limits or not limits.getMin() < 0 < limits.getMax():
        raise ValueError("Accepted photon log-shape parameter bounds are unavailable")
    for region in targets:
        for nb in GROUPS:
            ww = [one]
            for j in range(1,5):
                weight_name = f"ldlink_{region.lower()}_{nb.lower()}_logshape{j}"
                name = combine_name(weight_name)
                t=_import(root,w,root.RooRealVar(name,name,0.,limits.getMin(),limits.getMax()))
                parameters[name]=t; ww.append(node(weight_name+"_weight","exp(@0)",[t]))
            parameters[region,nb]=ww
    frozen={name for nb in GROUPS for name in RECOIL_BY_GROUP[nb]}
    for name in frozen:
        v=w.var(name)
        if not v: raise ValueError("Missing native photon recoil coefficient: "+name)
        v.setConstant(True)  # retain the native central Sγ; no second fitted deformation
    def raw(ch,proc,slot):
        wrap,coeff=procs[ch][proc]
        label=f"ldlink_{ch}_{proc}_b{slot}"
        center=w.arg(f"ldlink_center{slot}") or constant(f"ldlink_center{slot}",slot+.5)
        # Recycle the same native channel/slot graph across processes and eras,
        # as in the canonical photon link. The wrapper name identifies the process.
        custom=root.RooCustomizer(wrap,f"ldlink_{ch}_bin{slot}")
        custom.replaceArg(x,center)
        fixed=_import(root,w,custom.build(False))
        return node(label+"_yield","@0*@1",[fixed,coeff])
    def match(ch,family,nb,era):
        # Photon and invisible-Z have existing recoil subcomponents. Top/W/QCD do not.
        pattern=rf"{family}_{nb}" + (r"_u[0-4]" if family in ("ZJet","PhotonJet") else "") + "_"+era
        names=[s for s in procs[ch] if re.fullmatch(pattern,s)]
        if not names: raise ValueError(f"Missing native {ch}/{family}/{nb}/{era}")
        return names
    def install_delta(ch,i,name,base,weight,norm):
        shifts[ch][i].append(node(name,"@0*(@1/@2-1)",[base,weight,norm]))
    signed_positive = signed_zero = 0
    for era in ERAS:
        if with_sr:
            config=configuration(era)
            categories=config["sr_binning"]["category_labels"]
        overlap=(era_projection(read_json(Path(histogram_dir)/era/"histograms.json.gz"),config,era)
                 if with_sr else None)
        for group,nb in enumerate(GROUPS):
            for region,ch in targets.items():
                prefix=f"ldlink_{era}_{nb}_{region}"; weights=parameters[region,nb]
                names=[p for family in CR_PROCESSES[region] for p in match(ch,family,nb,era)]
                bins=[add(f"{prefix}_cr{j}",[raw(ch,n,5*group+j) for n in names]) for j in range(5)]
                if sum(b.getVal() for b in bins)<=0: raise ValueError("Empty CR reference: "+prefix)
                crtot=add(prefix+"_crtotal",bins)
                crvar=add(prefix+"_crweighted",[node(f"{prefix}_wcr{j}","@0*@1",[b,weights[j]]) for j,b in enumerate(bins)])
                norm=node(prefix+"_crnorm","@0/@1",[crvar,crtot])
                for j,b in enumerate(bins):
                    install_delta(ch,5*group+j,f"{prefix}_cd{j}",b,weights[j],norm)
                if not with_sr: continue
                pieces=[]
                for family in SR_PROCESSES[region]:
                    for p in match(SR,family,nb,era):
                        slot=re.search(r"_u([0-4])_",p)
                        u=int(slot[1]) if slot else None
                        # Each native component may carry its own fixed measurement
                        # and era normalization; check support, not unscaled counts.
                        mc_rows=[]; native_rows=[]
                        for c,cat in enumerate(categories):
                            if cat.split("_")[0]!=nb: continue
                            table=overlap[cat,family]["sumw"]
                            matrix=(table.sum(2) if u is None else
                                    table[:,:,u] if u<4 else table[:,:,4:].sum(2))
                            for i,row in enumerate(matrix):
                                k=c*5+i; b=raw(SR,p,k); y=float(b.getVal()); mc=float(row.sum())
                                native_rows.append(y);mc_rows.append(max(mc,0.))
                                if not np.isfinite(row).all() or not math.isfinite(y) or y<0:
                                    raise ValueError(f"Invalid score input: {era}/{p}/{cat}/{i}")
                                if mc<=0:
                                    if abs(y)>1.e-8:
                                        raise ValueError(f"Positive native bin without replay support: {era}/{p}/{cat}/{i}")
                                    signed_zero += int(np.any(row<0))
                                    continue  # keep native yield and all existing shape/MC-stat variations
                                f=row/mc
                                expr="+".join(f"({v:.17g})*@{j}" for j,v in enumerate(f))
                                if np.any(row<0):
                                    signed_positive+=1
                                    expr="TMath::Max(0.,("+expr+"))"
                                avg=node(f"ldlink_score_{p}_{k}",expr,weights)
                                pieces.append((k,p,b,avg))
                        if sum(mc_rows)>0 and not np.allclose(np.array(mc_rows)*sum(native_rows)/sum(mc_rows),
                                native_rows,rtol=2e-6,atol=1e-7):
                            raise ValueError(f"Score replay differs from native nominal shape: {era}/{p}")
                if region=="GCR" and pieces:
                    # DY/RZ still fixes the Z total; redistribute its *shape* only.
                    a=add(prefix+"_ztot",[b for _,_,b,_ in pieces])
                    z=add(prefix+"_zweighted",[node(f"ldlink_zw_{p}_{k}","@0*@1",[b,v]) for k,p,b,v in pieces])
                    norm=node(prefix+"_znorm","@0/@1",[z,a])
                for k,p,b,avg in pieces:
                    install_delta(SR,k,f"ldlink_sd_{p}_{k}",b,avg,norm)
    # The signal-plus-background and background-only ModelConfigs can own
    # distinct native RooRealSumPdfs for the very same channel.
    extra_terms={}
    for ch,slots in shifts.items():
        extra_terms[ch]=[]
        for i,terms in enumerate(slots):
            if not terms: continue
            label=f"ldlink_{ch}_delta{i}"
            h=root.TH1D(label+"_hist","",x.getBins(),x.getMin(),x.getMax())
            h.SetDirectory(0);h.SetBinContent(i+1,1.)
            dh=root.RooDataHist(label+"_data","",args([x]),h)
            basis=_import(root,w,root.RooHistFunc(label+"_basis","",root.RooArgSet(x),dh))
            delta=add(label,terms)
            if abs(delta.getVal())>1e-6: raise ValueError("Nonzero central shift: "+label)
            extra_terms[ch].append((basis,delta))
    checks = {}
    for region,ch in targets.items():
        for n,nb in enumerate(GROUPS):
            for j in range(1,5):
                name=combine_name(f"ldlink_{region.lower()}_{nb.lower()}_logshape{j}")
                t=parameters[name]
                # At either sign, the sum of changes in each era and Nb must be zero.
                # The baseline, other processes and high-dM channels are untouched.
                for trial in (-.1,.1):
                    try:
                        t.setVal(trial)
                        for e in ERAS:
                            ds=[w.function(f"ldlink_{e}_{nb}_{region}_cd{k}").getVal() for k in range(5)]
                            if not all(map(math.isfinite,ds)) or abs(sum(ds))>1e-6+1e-10*sum(map(abs,ds)):
                                raise ValueError("Changed CR normalization at "+name+" "+e)
                    finally:
                        t.setVal(0.)
                checks[name]=True
    for key in ("ModelConfig","ModelConfig_bonly"):
        conf=w.obj(key);old=conf.GetPdf(); custom=root.RooCustomizer(old,"ldlink_"+key)
        replacements={}
        for ch,terms in extra_terms.items():
            branch=old.getPdf(ch)
            candidates=([branch] if branch.InheritsFrom("RooRealSumPdf") else
                        [p for p in branch.pdfList() if p.InheritsFrom("RooRealSumPdf")])
            if len(candidates)!=1:
                raise ValueError(f"No unique native histogram PDF in {key}/{ch}")
            native=candidates[0]
            fs=args(native.funcList());cs=args(native.coefList())
            for basis,delta in terms: fs.add(basis);cs.add(delta)
            name="ldlink_pdf_"+ch+("_bonly" if key=="ModelConfig_bonly" else "")
            target=_import(root,w,root.RooRealSumPdf(name,"",fs,cs,True))
            custom.replaceArg(native,target);replacements[ch]=target
        pdf=_import(root,w,custom.build(False))
        for ch in channels:
            before,after=old.getPdf(ch),pdf.getPdf(ch)
            if ch in replacements:
                new=replacements[ch]
                if not after or not (after.GetName()==new.GetName() or after.dependsOn(new)):
                    raise ValueError(f"{key} did not link {ch}")
            elif before.GetName()!=after.GetName():
                raise ValueError("Unexpected change to "+ch)
        nuis=root.RooArgSet()
        for n in conf.GetNuisanceParameters():
            if n.GetName() not in frozen: nuis.add(n)
        for key_,t in parameters.items():
            if isinstance(key_,str):
                if not pdf.dependsOn(t): raise ValueError("Disconnected score coefficient: "+key_)
                nuis.add(t)
        conf.SetPdf(pdf);conf.SetNuisanceParameters(nuis)
    _import(root,w,root.RooStringVar("lowdm_score_revision","",REVISION))
    if w.writeToFile(str(output),False): raise OSError(str(output))
    return dict(revision=REVISION,new_relative_shape_parameters=len(checks),six_era_cr_rate_conservation=True,
                channels=sorted(replacements),sr_included=with_sr,sr_observations_used=False,
                signed_positive_rows=signed_positive,native_zero_rows_preserved=signed_zero)


def build_lowdm_workspace(native, reference, target, histogram_dir=None):
    """Publish a separate, non-overwriting derived workspace, not a new fit result."""
    import os
    from tempfile import TemporaryDirectory
    import ROOT as root
    root.gROOT.SetBatch(True)
    if root.gSystem.Load("libHiggsAnalysisCombinedLimit")<0:
        raise RuntimeError("CMS Combine runtime required")
    root.RooMsgService.instance().setGlobalKillBelow(root.RooFit.ERROR)
    native,reference,target=map(Path,(native,reference,target))
    if target.exists(): raise FileExistsError(target)
    target.parent.mkdir(parents=True,exist_ok=True)
    with root.TFile.Open(str(native),"READ") as nf, root.TFile.Open(str(reference),"READ") as rf:
        if nf.IsZombie() or rf.IsZombie() or not nf.Get("w") or not rf.Get("w"):
            raise ValueError("Native and reference Combine workspaces required")
        with TemporaryDirectory(prefix=".lowdm-link-",dir=target.parent) as tmp:
            tmp_file=Path(tmp)/"workspace.root"
            report=link_lowdm_controls(root,nf.Get("w"),tmp_file,histogram_dir=histogram_dir,bounds_source=rf.Get("w"))
            with root.TFile.Open(str(tmp_file),"READ") as check:
                saved=check.Get("w")
                if not saved or str(saved.obj("lowdm_score_revision").getVal())!=report['revision']:
                    raise ValueError("New saved workspace does not carry its model revision")
            os.link(tmp_file,target)
    return report


def _require_nominal_signal(w):
    for channel in ("SR_highdm_c1", SR):
        for era in ERAS:
            wrapper, coefficient = _processes(w, channel)[f"signal_{era}"]
            morph = next(server for server in wrapper.servers()
                         if server.ClassName() == "CMSHistFunc")
            variables = set()
            for node in (morph, coefficient):
                variables.update(v.GetName() for v in node.getVariables() if not v.isConstant())
            if variables - {"r", "CMS_th1x"} or "r" not in variables:
                raise ValueError(f"Signal nuisance survived in {channel}/signal_{era}: {variables}")


def _fresh_photon(root, base, donor, groups):
    """Build the accepted five-bin relative deformation on the *new* native yields.

    The non-photon part stays in the native PDF. The additive correction is
    gamma_g*(exp(theta_g)*sum(gamma)/sum(gamma*exp(theta))-1), per era.
    Only parameter bounds come from the approved CR graph.
    """
    x=base.var("CMS_th1x"); procs=_processes(base,LOW)
    def args(seq):
        result=root.RooArgList()
        for item in seq:result.add(item)
        return result
    def formula(name,expression,seq):
        return _import(root,base,root.RooFormulaVar(name,name,expression,args(seq)))
    def total(name,seq):
        return _import(root,base,root.RooAddition(name,name,args(seq)))
    native=base.pdf('pdf_bin'+LOW+'_nuis')
    fs=args(list(native.funcList()));cs=args(list(native.coefList()))
    for nb in groups:
        offset = 5 * PHOTON_GROUPS.index(nb)
        slots = range(offset, offset + 5)
        weights = [_import(root, base, root.RooConstVar(f"qgnn_reference_weight_{nb}", "", 1.))]
        theta = []
        for g, name, reference in zip(list(slots)[1:], GNN_BY_GROUP[nb], GNN):
            old = donor.var(combine_name(reference)) or donor.var(reference)
            name = combine_name(name)
            parameter = _import(root, base, root.RooRealVar(name, name, 0., old.getMin(), old.getMax()))
            theta.append(parameter)
            weights.append(formula(f"qgnn_weight_bin{g}", "exp(@0)", [parameter]))
        centers = [_import(root, base, root.RooConstVar(f"qgnn_x{g}", "", g + .5)) for g in slots]
        delta = [[] for _ in slots]
        for era in ERAS:
            raw = []
            for g, center in zip(slots, centers):
                products = []
                for u in range(5):
                    wrapper, coefficient = procs[f"PhotonJet_{nb}_u{u}_{era}"]
                    custom = root.RooCustomizer(wrapper, f"qgnn_bin{g}")
                    custom.replaceArg(x, center)
                    fixed = _import(root, base, custom.build(False))
                    products.append(formula(f"qgnn_yield_{era}_{u}_{g}", "@0*@1", [fixed, coefficient]))
                raw.append(total(f"qgnn_raw_{era}_qgnn_bin{g}", products))
            norm = total(f"qgnn_total_{nb}_{era}", raw)
            if not math.isfinite(norm.getVal()) or norm.getVal() <= 0:
                raise ValueError(f"No Photon GNN normalization support in {era}/{nb}")
            weighted = [formula(f"qgnn_weighted_{era}_{g}", "@0*@1", [r, v])
                        for g, r, v in zip(slots, raw, weights)]
            den = total(f"qgnn_weighted_total_{nb}_{era}", weighted)
            for g, terms, r, weight in zip(slots, delta, raw, weights):
                terms.append(formula(f"qgnn_diff_{era}_{g}", "@0*(@1*@2/@3-1)", [r, weight, norm, den]))
        for g, terms in zip(slots, delta):
            hist = root.TH1D(f"qgnn_hist{g}", "", x.getBins(), x.getMin(), x.getMax())
            hist.SetDirectory(0)
            hist.SetBinContent(g + 1, 1.)
            data = root.RooDataHist(f"qgnn_data{g}", "", args([x]), hist)
            fs.add(_import(root, base, root.RooHistFunc(f"qgnn_basis{g}", "", root.RooArgSet(x), data)))
            cs.add(total(f"qgnn_delta_{g}", terms))
        # Check each era independently before summing the CR corrections.
        for parameter in theta:
            for value in (0., .2, -.2):
                parameter.setVal(value)
                for terms in zip(*delta):
                    shifts = [term.getVal() for term in terms]
                    if (not all(map(math.isfinite, shifts)) or abs(sum(shifts)) > 1e-6
                            or (value == 0. and max(map(abs, shifts)) > 1e-6)):
                        raise ValueError("Photon GNN normalization failed: " + parameter.GetName())
            parameter.setVal(0.)
    return _import(root, base, root.RooRealSumPdf("qgnn_cr_native_plus_delta", "", fs, cs, True))


def link_workspace(root, base, donor, output, *, fresh=False, groups=("Nb1",)):
    """Attach the adopted CR graph and its recoil projection to both models."""
    _require_nominal_signal(base)
    weights = {nb: _weights(base if fresh else donor, nb) for nb in groups}
    recoil_names = {name for nb in groups for name in RECOIL_BY_GROUP[nb]}
    gnn_names = []
    for name in recoil_names:
        if not fresh:base.var(name).setVal(donor.var(name).getVal())
        base.var(name).setConstant(True)

    if fresh:
        photon = _fresh_photon(root, base, donor, groups)
    else:
        # The frozen model reuses the donor's delta coefficients.
        functions, coefficients = root.RooArgList(), root.RooArgList()
        native = base.pdf(f"pdf_bin{LOW}_nuis")
        for f, c in zip(native.funcList(), native.coefList()):
            functions.add(f)
            coefficients.add(c)
        x = base.var("CMS_th1x")
        for g in range(5):
            coefficients.add(_import(root, base, donor.function(f"qgnn_delta_{g}")))
            hist = root.TH1D(f"cr_linked_bin_{g}", "", x.getBins(), x.getMin(), x.getMax())
            hist.SetDirectory(0)
            hist.SetBinContent(g + 1, 1.)
            data = root.RooDataHist(f"cr_linked_data_{g}", "", root.RooArgList(x), hist)
            basis = root.RooHistFunc(f"cr_linked_basis_{g}", "", root.RooArgSet(x), data)
            functions.add(_import(root, base, basis))
        photon = _import(root, base, root.RooRealSumPdf(
            "cr_linked_photon_pdf", "", functions, coefficients, True))
    sr_processes = _processes(base, SR)
    replacements = []
    for nb in groups:
        gnn_args = root.RooArgList()
        for name in GNN_BY_GROUP[nb]:
            parameter = base.var(combine_name(name)) or base.var(name)
            if not parameter or parameter.isConstant() or not parameter.getMin() < 0 < parameter.getMax():
                raise ValueError(f"Missing floating relative GNN coefficient: {name}")
            parameter.setVal(0.)
            gnn_args.add(parameter)
            gnn_names.append(parameter.GetName())
        prefix = "cr_linked_recoil_" if nb == "Nb1" else f"cr_linked_recoil_{nb.lower()}_"
        for era in ERAS:
            for u in range(5):
                process = f"ZJet_{nb}_u{u}_{era}"
                if process not in sr_processes:
                    raise ValueError(f"Missing SR Z→νν recoil process: {process}")
                _, original = sr_processes[process]
                projection = _import(root, base, root.RooFormulaVar(
                    f"{prefix}{u}_{era}", "", _projection_formula(weights[nb][era], u), gnn_args))
                varied = _import(root, base, root.RooProduct(
                    f"cr_linked_yield_{process}", "", root.RooArgList(original, projection)))
                replacements.append((original, varied))
    for config_name in ("ModelConfig", "ModelConfig_bonly"):
        config = base.obj(config_name)
        pdf = config.GetPdf()
        gcr = next(node for node in pdf.getPdf(LOW).pdfList()
                   if node.GetName().startswith(f"pdf_bin{LOW}_"))
        customized = root.RooCustomizer(pdf, f"cr_linked_{config_name}")
        customized.replaceArg(gcr, photon)
        for original, varied in replacements:
            customized.replaceArg(original, varied)
        model = _import(root, base, customized.build(False))
        nuisances = root.RooArgSet()
        for nuisance in config.GetNuisanceParameters():
            if nuisance.GetName() not in recoil_names:
                nuisances.add(nuisance)
        for name in gnn_names:
            nuisances.add(base.var(name))
        config.SetPdf(model)
        config.SetNuisanceParameters(nuisances)
    if base.writeToFile(str(output), True):
        raise OSError(f"Could not write {output}")
    return weights["Nb1"] if groups == ("Nb1",) else weights


def donor_workspace(run_root):
    """Resolve the current accepted CR-only workspace, not a fitted snapshot."""
    cronly = run_root / "cronly"
    publication = read_json(cronly / "publication.json")
    if (publication.get("kind") != "cronly" or
            publication.get("sr_observed_data_used") is not False):
        raise ValueError("The accepted blinded CR-only receipt is required")
    path = cronly / "current_workspace.root"
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def _cr_observations(w, *, only=None):
    """Read integer observations from a workspace with no SR channel."""
    from TROTASR.utils.era_merge import CHANNEL_BINS

    counts = {name: [0.] * n for name, n in CHANNEL_BINS.items() if not name.startswith("SR_")}
    category, data = w.cat("CMS_channel"), w.data("data_obs")
    if not category or {str(c.first) for c in category} != set(counts) or not data:
        raise ValueError("Expected a workspace with the six observed CR channels only")
    if only is not None:
        # A frozen donor can have the old high-dM tail binning. Only its
        # unchanged low-dM Photon channel supplies observations to this fit.
        counts = {only: counts[only]}
    seen = set()
    for i in range(data.numEntries()):
        row = data.get(i)
        channel = str(row.getCatLabel("CMS_channel"))
        if only is not None and channel != only:
            continue
        x, weight = float(row.getRealValue("CMS_th1x")), float(data.weight())
        if channel not in counts or not math.isfinite(x) or not math.isfinite(weight) or weight < 0 or weight != int(weight):
            raise ValueError("Invalid observed CR bin")
        index = math.floor(x)
        if not 0 <= index < len(counts[channel]) or x != index + .5:
            if weight == 0:
                continue  # An unused bin of the common CMS_th1x axis.
            raise ValueError("Observed CR bin lies outside its accepted channel")
        if (channel, index) in seen:
            raise ValueError("Duplicate observed CR bin")
        counts[channel][index] = weight
        seen.add((channel, index))
    return counts


def _linked_cr_card_rows(source, observation_root):
    """Resolve all source shapes; change only low-GCR observations and CSEV."""
    from TROTASR.workflows.diagnostic_common import cr_channels

    text = source.read_text()
    expected = cr_channels(text, ERAS)
    if set(expected) != {f"{region}_{mode}_c1" for region in ("LLCR", "QCDCR", "GCR")
                         for mode in ("highdm", "lowdm")}:
        raise ValueError("The Photon GNN link requires the era-merged observed CR card")
    rows = [line.split() for line in text.splitlines()]
    processes, ids = [row[1:] for row in rows if row and row[0] == "process"]
    channels = next(row[1:] for row in rows if row and row[0] == "bin"
                    and len(row) == len(ids) + 1)
    low_source, removed, csev_rows = None, 0, 0
    for row in rows:
        if not row:
            continue
        if row[0] == "shapes":
            row[3] = str(internal_path(source.parent / row[3]))
            if row[1:3] == ["data_obs", LOW]:
                if low_source or len(row) != 5 or row[4] != f"{LOW}/data_obs":
                    raise ValueError("Expected one explicit native observed low Photon CR shape")
                low_source = row[3]
                row[3] = str(observation_root)
        elif combine_name(row[0]) == combine_name(CSEV):
            csev_rows += 1
            if len(row) != len(processes) + 2 or row[1] not in {"lnN", "shape", "shapeN", "shapeN2"}:
                raise ValueError("Unexpected 2025 Photon CSEV nuisance row")
            for i, (channel, process) in enumerate(zip(channels, processes), 2):
                if channel.startswith("GCR_") and GAMMA.fullmatch(process):
                    removed += row[i] != "-"
                    row[i] = "-"
            if all(value == "-" for value in row[2:]):
                row.clear()
    if not low_source or csev_rows != 1 or not removed:
        raise ValueError("Missing native GCR observation or approved 2025 Photon CSEV columns")
    return rows, low_source, removed


def prepare_cronly_card(root, source, target, observation_root, donor, projection):
    """Carry the actual low Nb=1 Photon GNN observations into the new CR card."""
    from TROTASR.utils.era_merge import write_observation_sum

    rows, low_source, removed = _linked_cr_card_rows(source, observation_root)
    donor_counts = _cr_observations(donor,only=LOW)[LOW]
    record = projection.get("channels", {}).get(LOW, {})
    labels = record.get("labels", [])
    expected = [f"GCR_lowdm_gnn_Nb{nb}_bin{i}" for nb in (1, 2) for i in range(5)]
    if (projection.get("schema") != "trotasr_cronly_prefit_postfit_v1"
            or projection.get("sr_observations_included") is not False
            or tuple(projection.get("years", ())) != ERAS or labels != expected
            or record.get("data") != donor_counts):
        raise ValueError("Frozen low Photon CR observation does not match its approved GNN-bin projection")
    with root.TFile.Open(low_source, "READ") as templates:
        if not templates or templates.IsZombie() or templates.TestBit(root.TFile.kRecovered):
            raise ValueError("Cannot read the selected low Photon CR observation")
        hist = templates.Get(f"{LOW}/data_obs")
        if not hist or hist.GetNbinsX() != 10:
            raise ValueError("The selected low Photon CR does not have the accepted ten-bin layout")
        counts, variances = [], []
        for i in range(6, 11):
            value, variance = float(hist.GetBinContent(i)), float(hist.GetBinError(i)) ** 2
            if (value != donor_counts[i-1] or str(hist.GetXaxis().GetBinLabel(i)) != labels[i-1]
                    or not math.isclose(variance, value, rel_tol=2.e-12, abs_tol=1.e-12)):
                raise ValueError("Unchanged low Photon CR Nb>=2 observation differs from the approved source")
            counts.append(value)
            variances.append(variance)
    # Donor use is restricted to observed Nb=1 GNN-bin counts, never its fit.
    write_observation_sum(observation_root, {
        LOW: dict(values=donor_counts[:5] + counts, variances=donor_counts[:5] + variances)
    }, {LOW: labels})
    with target.open("x") as stream:
        stream.write("\n".join(" ".join(row) for row in rows) + "\n")
    return dict(removed_csev_columns=removed, low_photon_gnn_observed_bins=5)


def _photon_pdf(w):
    pdf = w.pdf("qgnn_cr_native_plus_delta")
    n = 10 if (w.var(combine_name(GNN_BY_GROUP["Nb2plus"][0])) or w.var(GNN_BY_GROUP["Nb2plus"][0])) else 5
    if (not pdf or pdf.funcList().getSize() != n + 1 or pdf.coefList().getSize() != n + 1
            or any(pdf.funcList().at(i+1).GetName() != f"qgnn_basis{i}"
                   or pdf.coefList().at(i+1).GetName() != f"qgnn_delta_{i}"
                   for i in range(n))):
        raise ValueError("The accepted low Photon CR GNN graph is missing")
    return pdf


def _vector(w, nodes, count):
    x = w.var("CMS_th1x")
    saved = x.getVal()
    try:
        result = []
        for i in range(count):
            x.setVal(i + .5)
            result.extend(float(node.getVal()) for node in nodes)
        return result
    finally:
        x.setVal(saved)


def _same_vector(first, second, name):
    if len(first) != len(second) or not all(math.isclose(a, b, rel_tol=2.e-9, abs_tol=1.e-7)
                                            for a, b in zip(first, second)):
        raise ValueError("Unchanged Photon CR model differs at " + name)


def _link_cronly_workspace(root, base, donor, output):
    """Attach only the adopted Photon GNN graph to the changed CR likelihood."""
    counts = _cr_observations(base)
    if counts[LOW] != _cr_observations(donor,only=LOW)[LOW]:
        raise ValueError("Native conversion changed the approved low Photon CR observations")
    if base.pdf("qgnn_cr_native_plus_delta"):
        raise ValueError("Native CR fit must not already carry a Photon GNN graph")
    source = _photon_pdf(donor)
    common = set(_processes(base, LOW))
    if common != set(_processes(donor, LOW)):
        raise ValueError("Unchanged low Photon CR process inventory differs from the donor")
    for name in RECOIL:
        original, frozen = base.var(name), donor.var(name)
        if not original or not frozen or not frozen.isConstant() or not math.isfinite(frozen.getVal()):
            raise ValueError("Missing accepted fixed photon recoil coefficient: " + name)
        # These are explicitly fixed prefit constants of the accepted model.
        original.setVal(frozen.getVal())
        original.setConstant(True)
    for name in GNN:
        frozen = donor.var(name)
        if not frozen or frozen.isConstant() or not frozen.getMin() < 0 < frozen.getMax():
            raise ValueError("Missing adopted relative Photon GNN coefficient: " + name)
        frozen.setVal(0.)
    if any(not var.isConstant() and var.GetName() not in GNN and not base.arg(var.GetName())
           for var in source.getVariables()):
        raise ValueError("Photon GNN graft cannot import any other floating parameter from the donor")
    reference_weights, native_weights = _weights(donor), _weights(base)
    for era in ERAS:
        for recoil, (first, second) in enumerate(zip(reference_weights[era], native_weights[era])):
            _same_vector(first, second, f"{era}/recoil{recoil}")
    _import(root, base, source)
    photon = _photon_pdf(base)
    for name in GNN:
        var = base.var(name)
        frozen = donor.var(name)
        if (not var or var.isConstant() or (var.getMin(), var.getMax()) != (frozen.getMin(), frozen.getMax())
                or not photon.dependsOn(var)):
            raise ValueError("Photon GNN coefficient is not linked to the selected workspace: " + name)
        var.setVal(0.)
    _same_vector(_vector(base, [photon], 10), _vector(donor, [source], 10), "prefit nominal")
    for name in GNN:
        for value in (-.20, .20):
            var, frozen = base.var(name), donor.var(name)
            if not var.getMin() < value < var.getMax():
                raise ValueError("Unexpected adopted Photon GNN coefficient range")
            var.setVal(value)
            frozen.setVal(value)
            try:
                _same_vector(_vector(base, [photon], 10), _vector(donor, [source], 10), name)
            finally:
                var.setVal(0.)
                frozen.setVal(0.)
    _install_cr_photon(root,base,photon,counts,output)


def _install_cr_photon(root,base,photon,counts,output,groups=("Nb1",)):
    recoil_names = {name for nb in groups for name in RECOIL_BY_GROUP[nb]}
    for config_name in ("ModelConfig", "ModelConfig_bonly"):
        config = base.obj(config_name)
        if not config:
            raise ValueError("Missing native CR model config: " + config_name)
        pdf = config.GetPdf()
        native = pdf.getPdf(LOW)
        if native and native.GetName().startswith(f"pdf_bin{LOW}_"):
            candidates = [native]
        else:
            candidates = [node for node in native.pdfList()
                          if node.GetName().startswith(f"pdf_bin{LOW}_")]
        if len(candidates) != 1:
            raise ValueError("No unique native low Photon CR graph")
        customized = root.RooCustomizer(pdf, f"cr_gnn_link_{config_name}")
        customized.replaceArg(candidates[0], photon)
        linked = _import(root, base, customized.build(False))
        for channel in counts:
            before, after = pdf.getPdf(channel), linked.getPdf(channel)
            if channel == LOW:
                if not after or (after.GetName() != photon.GetName() and not after.dependsOn(photon)):
                    raise ValueError("ModelConfig does not depend on the adopted low Photon GNN graph")
            elif not after or after.GetName() != before.GetName():
                raise ValueError("Linked model modified a non-Photon CR channel: " + channel)
        nuisances = root.RooArgSet()
        for nuisance in config.GetNuisanceParameters():
            if nuisance.GetName() not in recoil_names:
                nuisances.add(nuisance)
        for nb in groups:
            for name in GNN_BY_GROUP[nb]:
                nuisances.add(base.var(combine_name(name)) or base.var(name))
        config.SetPdf(linked)
        config.SetNuisanceParameters(nuisances)
    # The prospective model is always an observed-CR background-only r=0 fit.
    r = base.var("r")
    if not r:
        raise ValueError("Missing native signal-strength coordinate")
    r.setVal(0.)
    if _cr_observations(base) != counts:
        raise ValueError("Photon GNN graph graft modified observations")
    if output.exists() or base.writeToFile(str(output), False):
        raise OSError(f"Cannot create {output}")


def cronly_workspace_step(stage, source, output, run_root):
    """Run native CR card preparation and graph graft under the donor lock."""
    import ROOT as root

    root.gROOT.SetBatch(True)
    root.gSystem.Load("libHiggsAnalysisCombinedLimit")
    root.RooMsgService.instance().setGlobalKillBelow(root.RooFit.ERROR)
    donor = donor_workspace(run_root)
    with (donor.parent / "controller.lock").open("rb") as owner:
        fcntl.flock(owner, fcntl.LOCK_SH | fcntl.LOCK_NB)
        with root.TFile.Open(str(donor), "READ") as cronly:
            if not cronly or cronly.IsZombie() or cronly.TestBit(root.TFile.kRecovered):
                raise ValueError("Frozen CR-only structure workspace is unavailable")
            w = cronly.Get("w")
            if not w:
                raise ValueError("Missing frozen CR-only structure workspace")
            if stage == "prepare":
                publication = read_json(donor.parent / "publication.json")
                from TROTASR.workflows.diagnostic_common import provisional_cronly_products
                products = provisional_cronly_products(donor.parent, publication,
                    required=("workspace", "projection"))
                if not products or products["workspace"] != donor:
                    raise ValueError("CR projection must belong to its approved frozen workspace")
                print(prepare_cronly_card(root, source, output / "linked_card.txt",
                      output / "linked_data_obs.root", w, read_json(products["projection"])))
            elif stage == "link":
                with root.TFile.Open(str(source), "READ") as native:
                    if not native or native.IsZombie() or native.TestBit(root.TFile.kRecovered) or not native.Get("w"):
                        raise ValueError("Missing new native CR-only workspace")
                    b=native.Get("w")
                    if output.parent==run_root/'top_pt':
                        state = read_json(output / "state.json")
                        groups = PHOTON_GROUPS if state["model_revision"] == TOP_PT_CRONLY_REVISION else ("Nb1",)
                        for nb in groups:
                            for name in RECOIL_BY_GROUP[nb]:
                                b.var(name).setConstant(True)
                        counts=_cr_observations(b)
                        if counts[LOW]!=_cr_observations(w,only=LOW)[LOW]:
                            raise ValueError('Changed low GCR observations')
                        photon = _fresh_photon(root, b, w, groups)
                        _install_cr_photon(root, b, photon, counts, output/'workspace.root', groups)
                    else:
                        _link_cronly_workspace(root,b,w,output/"workspace.root")
            else:
                raise ValueError("Unknown linked CR-only workspace stage")


def workspace_step(stage, source, directory, run_root, *, products=None):
    """Run each ROOT-intensive conversion step in a single downstream process."""
    products = run_root if products is None else products
    import ROOT as root
    root.gROOT.SetBatch(True)
    root.RooMsgService.instance().setGlobalKillBelow(root.RooFit.ERROR)
    if stage == "prepare":
        if source.parent != products / "grid/datacards":
            raise ValueError("Workspace input is not an accepted Run 3 grid card")
        print(prepare_card(root, source, directory / "card.txt", directory / "signal.root",nominal_only_input=products==run_root/'top_pt'))
    elif stage == "link":
        root.gSystem.Load("libHiggsAnalysisCombinedLimit")
        donor = donor_workspace(run_root)
        with (donor.parent / "controller.lock").open("rb") as owner:
            fcntl.flock(owner, fcntl.LOCK_SH | fcntl.LOCK_NB)
            marker = read_json(products / "limits/model.json")
            revision = marker.get("model_revision")
            fresh = products == run_root / "top_pt"
            if (revision not in ((MODEL_REVISION, TOP_PT_MODEL_REVISION) if fresh else (MODEL_REVISION,)) or
                    not donor.is_file() or donor.stat().st_size <= 0):
                raise ValueError("The adopted CR-only workspace is unavailable")
            with root.TFile.Open(str(source), "READ") as native, root.TFile.Open(
                    str(donor), "READ") as cronly:
                if not native or native.IsZombie() or not cronly or cronly.IsZombie():
                    raise ValueError("Missing or unreadable linked-workspace input")
                groups = PHOTON_GROUPS if revision == TOP_PT_MODEL_REVISION else ("Nb1",)
                link_workspace(root, native.Get("w"), cronly.Get("w"), directory / "linked.root",
                               fresh=fresh, groups=groups)
    else:
        raise ValueError(f"Unknown workspace step: {stage}")
