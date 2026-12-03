"""Fixed nominal score overlaps for the simultaneous low-dM control-region model."""
import numpy as np

from .sr_binning import NATIVE_EDGES

REVISION = "lowdm_ll_qcd_photon_score_transfer_v1"
GROUPS = ("Nb1", "Nb2plus")
CR_PROCESSES = {"LLCR": ("Top", "WJet"), "QCDCR": ("QCD",), "GCR": ("PhotonJet",)}
SR_PROCESSES = {"LLCR": ("Top", "WJet"), "QCDCR": ("QCD",), "GCR": ("ZJet",)}
RAW = {"Top": ("ST", "TT"), "WJet": ("WtoLNu",), "QCD": ("QCD",), "ZJet": ("Zto2Nu",)}
MOMENTS = ("sumw", "sumw2", "entries")


def partition(record, sr_edges, cr_edges):
    """Return SR bin × CR score interval × recoil. Never split a bin by width."""
    se, ce = np.array(sr_edges), np.array(cr_edges)
    union = np.union1d(se, ce)
    if (se.shape != (6,) or ce.shape != (6,) or se[0] != ce[0] or se[-1] != ce[-1]
            or not np.all(np.diff(se) > 0) or not np.all(np.diff(ce) > 0)):
        raise ValueError("Incompatible CR/SR score axes")
    fine = record.get("gnn_cr_sr_recoil")
    if fine is None:
        raise ValueError("Missing exact low-dM SR MC score overlaps; replay the selected MC")
    coarse = record["gnn_recoil"]
    if fine["edges"] != [union.tolist(), NATIVE_EDGES] or coarse["edges"] != [se.tolist(), NATIVE_EDGES]:
        raise ValueError("Wrong score/recoil edges for the target era and SR category")
    if record["gnn_score"]["edges"] != se.tolist():
        raise ValueError("Wrong score marginal")
    ix = np.searchsorted(se, union[:-1], side="right")-1
    jx = np.searchsorted(ce, union[:-1], side="right")-1
    out = {}
    for name in MOMENTS:
        src = np.asarray(fine[name], dtype=float)
        if (src.shape != (len(union)-1, 8) or not np.isfinite(src).all()
                or (name != "sumw" and np.any(src < 0))):
            raise ValueError("Invalid score overlap "+name)
        mat = np.zeros((5,5,8))
        np.add.at(mat, (ix,jx), src)
        if (not np.allclose(mat.sum(1),coarse[name],rtol=1e-9,atol=1e-8)
                or not np.allclose(mat.sum((1,2)),record["gnn_score"][name],rtol=1e-9,atol=1e-8)):
            raise ValueError("Score intersection does not reproduce native SR "+name)
        out[name] = mat
    return out


def era_projection(payload, config, era):
    if (str(payload["contract"]["year"]) != era or payload.get("sr_data_blinded") is not True
            or payload.get("status") != "complete"):
        raise ValueError("Complete blinded target-era MC input required: "+era)
    sr = payload["histograms"]["lowdm"]["nominal"]["SR"]
    categories = config["sr_binning"]["category_labels"]
    result = {}
    for cat in categories:
        cells = sr.get(cat, {})
        for family, samples in RAW.items():
            merged = {m: np.zeros((5,5,8)) for m in MOMENTS}
            for sample in samples:
                if sample not in cells:
                    continue  # sparse native category, cross-checked against the workspace
                try:
                    part = partition(cells[sample],config["sr_binning"]["edges_by_category"][cat],
                                     config["cr_binning"]["score_edges"])
                except ValueError as exc:
                    raise ValueError(f"{era}/{cat}/{sample}: {exc}") from exc
                for m in MOMENTS:
                    merged[m] += part[m]
            result[cat,family] = merged
    return result


def scale_formula(row, reference):
    """Positive relative score weights, reference bin fixed at one; no extra overall rate."""
    def average(values):
        a = np.asarray(values, dtype=float)
        if a.shape != (5,) or not np.isfinite(a).all() or np.any(a < 0) or a.sum() <= 0:
            raise ValueError("Cannot construct a physical nominal score mixture")
        w = a/a.sum()
        return "(" + "+".join([f"{w[0]:.17g}"] + [f"{v:.17g}*exp(@{j})" for j,v in enumerate(w[1:])]) + ")"
    return average(row)+"/"+average(reference)
