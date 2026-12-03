"""Publish the six-era Combine inputs with the NPS nuisance names."""
import re
import shutil
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml

from .paths import ROOT
from .statistics_model import review_nuisance_names


def rename_histograms(path, names):
    import ROOT as root

    changed = 0
    suffix = re.compile(r"_(" + "|".join(map(re.escape, names)) + r")(Up|Down)$")
    with root.TFile.Open(str(path), "UPDATE") as output:
        for directory_key in output.GetListOfKeys():
            if not directory_key.IsFolder():
                continue
            directory = output.GetDirectory(directory_key.GetName())
            for key in list(directory.GetListOfKeys()):
                original = key.GetName()
                match = suffix.search(original)
                if not match:
                    continue
                new = original[:match.start(1)] + names[match[1]] + match[2]
                if directory.GetKey(new):
                    raise ValueError(f"Template name collision in {path.name}: {new}")
                hist = key.ReadObj()
                hist.SetDirectory(0)
                hist.SetName(new)
                if directory.WriteTObject(hist, new) <= 0:
                    raise OSError(f"Cannot write {directory.GetName()}/{new}")
                directory.Delete(original + ";*")
                changed += 1
    return changed


def rename_card(source, destination, names):
    """Only change nuisance declarations; preserve all rates and shape rules."""
    kinds = {"shape", "shapeN2", "lnN", "rateParam", "param", "flatParam"}
    parameters = {}
    with source.open() as incoming, destination.open("x") as output:
        for line in incoming:
            fields = line.split(None, 2)
            if len(fields) > 1 and fields[1] in kinds:
                old = fields[0]
                new = names.get(old, old)
                if new in parameters and parameters[new] != old:
                    raise ValueError(f"Parameter name collision: {old} and {parameters[new]}")
                parameters[new] = old
                if new != old:
                    line = line.replace(old, new, 1)
            output.write(line)
    return parameters


def model_sets(w):
    result = {}
    for key in ("ModelConfig", "ModelConfig_bonly"):
        cfg = w.obj(key)
        if cfg:
            for group in ("NuisanceParameters", "GlobalObservables", "ParametersOfInterest"):
                members = getattr(cfg, "Get" + group)()
                result[key, group] = {v.GetName() for v in members} if members else set()
    return result


def model_probe(w, names):
    """Sample the extended bin predictions on synthetic coordinates without reading data."""
    pdf = w.obj("ModelConfig").GetPdf()
    x = w.var("CMS_th1x")
    channels = [pdf.getPdf(str(c.first)) for c in w.cat("CMS_channel")]
    projections = []
    initial_x = x.getVal()
    try:
        for name in names:
            var = w.var(name)
            before = var.getVal()
            try:
                for value in (before, min(var.getMax(), before + .25)):
                    var.setVal(value)
                    x.setVal(.5)
                    for channel in channels:
                        projections.append(float(channel.getVal()))
            finally:
                var.setVal(before)
    finally:
        x.setVal(initial_x)
    return projections


def rename_workspace(source, target, names):
    """Relabel a saved graph, including constrained-parameter global observables."""
    from TROTASR.workflows.combine_limits import fit_stack_limit
    fit_stack_limit()
    import ROOT as root

    root.gSystem.Load("libHiggsAnalysisCombinedLimit")
    with root.TFile.Open(str(source)) as original:
        w = original.Get("w")
        members = model_sets(w)
        renames = {old: new for old, new in names.items() if w.var(old)}
        parameters = list(renames)
        reference = model_probe(w, parameters)
        extras = {old + suffix: new + suffix for old, new in renames.items()
                  for suffix in ("_In", "_Pdf") if w.arg(old + suffix)}
        renames.update(extras)
        for old, new in renames.items():
            if w.arg(new):
                raise ValueError(f"Workspace name collision: {new}")
            node = w.arg(old)
            if node.GetTitle() == old:
                node.SetTitle(new)
            node.SetName(new)
        for snapshot in w.getSnapshots():
            for var in snapshot:
                if var.GetName() in renames:
                    var.SetName(renames[var.GetName()])
        expected = {k: {renames.get(n, n) for n in v} for k, v in members.items()}
        for (key, group), values in expected.items():
            if values:
                variables = root.RooArgSet()
                for name in sorted(values):
                    variables.add(w.arg(name))
                getattr(w.obj(key), "Set" + group)(variables)
        if w.writeToFile(str(target), False):
            raise OSError(target)
    with root.TFile.Open(str(target)) as saved:
        w = saved.Get("w")
        if model_sets(w) != expected or any(w.arg(old) or not w.arg(new) for old, new in renames.items()):
            raise ValueError(f"RooFit parameter sets changed in {target}")
        current = model_probe(w, [names[n] for n in parameters])
        if not all(math.isfinite(a) and math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12)
                   for a, b in zip(reference, current)):
            raise ValueError(f"Channel PDF values changed in {target}")
    return len(renames)


def review_fit_result(source, target, names):
    """Keep the saved CR fit and covariance in their original parameter order."""
    import ROOT as root
    from TROTASR.workflows.combine_limits import fit_stack_limit

    fit_stack_limit()
    with root.TFile.Open(str(source)) as f, root.TFile.Open(str(target), "CREATE") as out:
        fit = f.Get("fit_b")
        expected = []
        for getter in ("floatParsInit", "floatParsFinal", "constPars"):
            members = getattr(fit, getter)()
            for v in members:
                n = v.GetName()
                if n in names:
                    if v.GetTitle() == n:
                        v.SetTitle(names[n])
                    v.SetName(names[n])
            expected.append([(v.GetName(), v.getVal(), v.getError()) for v in members])
        if out.WriteTObject(fit, "fit_b") <= 0:
            raise OSError(target)
    with root.TFile.Open(str(target)) as saved:
        fit = saved.Get("fit_b")
        for values, getter in zip(expected, ("floatParsInit", "floatParsFinal", "constPars")):
            if values != [(v.GetName(), v.getVal(), v.getError()) for v in getattr(fit, getter)()]:
                raise ValueError(f"Saved parameter order or fit values changed in {target}")


def publish_review_inputs(grid, destination):
    import ROOT as root
    from .io import read_json, write_json

    grid, destination = Path(grid), Path(destination)
    manifest = read_json(grid / "manifest.json")
    if manifest.get("status") != "cards_ready" or destination.exists():
        raise ValueError(f"Supply a completed card grid and an unused review directory: {destination}")
    names = review_nuisance_names()
    dictionary = ROOT / "input/systematics.yml"
    entries = yaml.safe_load(dictionary.read_text())
    points = [p for p in manifest["points"] if p["fit_ready"]]
    cards = ["datacard_" + p["model"] + "_" + p["mass"] + ".txt" for p in points]
    cards.append("datacard_cronly.txt")
    destination.parent.mkdir(parents=True, exist_ok=True)
    root.gROOT.SetBatch(True)
    root.TH1.AddDirectory(False)
    with TemporaryDirectory(dir=destination.parent, prefix=".nps-cards-") as tmp:
        stage = Path(tmp) / "review"
        for d in ("input", "templates", "datacards", "workspaces", "diagnostics"):
            (stage / d).mkdir(parents=True, exist_ok=True)
        shutil.copyfile(dictionary, stage / "input/systematics.yml")
        for source in (grid / "datacards").glob("*.root"):
            shutil.copyfile(source, stage / "datacards" / source.name)
        all_names = set()
        for card in cards:
            all_names.update(rename_card(grid / "datacards" / card, stage / "datacards" / card, names))
        for name in all_names:
            if sum(bool(re.fullmatch(pattern, name)) for pattern in entries) != 1:
                raise ValueError("Missing or ambiguous NPS dictionary entry: " + name)
        changed = {}
        for source in sorted((grid / "templates").glob("*.root")):
            target = stage / "templates" / source.name
            shutil.copyfile(source, target)
            changed[source.name] = rename_histograms(target, names)
        run = grid.parent
        workspaces = {
            "T2tt_mStop1200_mLSP500": run / "limits/T2tt/mStop1200_mLSP500/workspace.root",
            "cronly": run / "cronly/workspace.root",
            "lowdm_control_links_cronly": run.parent / "lowdm_control_links/cronly_nominal_test/workspace.root",
        }
        graphs = {}
        for label, source in workspaces.items():
            graphs[label] = rename_workspace(source, stage / "workspaces" / (label + ".root"), names)
            if label in ("cronly", "lowdm_control_links_cronly"):
                review_fit_result(source.parent / "fitDiagnostics_cronly.root",
                                  stage / "diagnostics" / (label + "_fit_b.root"), names)
        impact_name = "impacts_T2tt_mStop1200_mLSP500.json"
        impacts = read_json(run / "impacts/bounded_sgamma_precision" / impact_name)
        for parameter in impacts["params"]:
            old = parameter["name"]
            parameter["name"] = names.get(old, old)
        if len({p["name"] for p in impacts["params"]}) != len(impacts["params"]):
            raise ValueError("Duplicate impact parameter after renaming")
        write_json(stage / "diagnostics" / impact_name, impacts)
        report = dict(source=str(grid), signal_cards=len(points), cr_cards=1, template_endpoints=changed,
                      workspace_variables=graphs, impact_parameters=len(impacts["params"]),
                      datacard_names=len(all_names), rename=names)
        write_json(stage / "nuisance_names.json", report)
        stage.rename(destination)
    return report
