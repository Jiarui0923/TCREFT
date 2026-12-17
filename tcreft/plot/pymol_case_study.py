"""PyMOL rendering of the sample-level case study on the real structure."""
from __future__ import annotations

import json
import os

import numpy as np

from ..eft.flow import REGION_SLICES, read_flow

# region -> the samples.csv column holding the deposition chain id, and the contact-map axis
_REGION_CHAIN_COL = {"peptide": "chain_peptide", "CDR3a": "chain_alpha", "CDR3b": "chain_beta"}
_AXIS = {"peptide": ("CDR3a", "peptide", "cols"),
         "CDR3a": ("CDR3a", "peptide", "rows"),
         "CDR3b": ("CDR3b", "peptide", "rows")}


def prepare_case_study(flow_dir, tracked, bm, sample_id, scores_by_key=None,
                       n_changepoints=6, delta_eps=None, title="", model_name=""):
    """Build the JSON-serialisable case-study description (no PyMOL needed)."""
    from .figures import _epoch_of, _resolve_sample, _select_change_indices
    from ..eft.struct_labels import StructLabelLabeler

    keys, stacks, ids, _attrs = read_flow(flow_dir)
    frow, trow = _resolve_sample(tracked, ids, sample_id)
    att = stacks["attribution"][frow]  # [119, T]
    sel = _select_change_indices(att, n_changepoints)
    sid = str(tracked["sample_id"].iloc[trow])
    row = bm[sid]
    labeler = StructLabelLabeler(bm, tracked)

    regions = {}
    for region in ["peptide", "CDR3a", "CDR3b"]:
        ra, rb, axis = _AXIS[region]
        try:
            labs = bm.residue_labels(sid, ra, rb, axis)
        except Exception:  # noqa: BLE001
            continue
        chain = str(row.get(_REGION_CHAIN_COL[region], "") or "")
        if not chain:
            continue
        s, _e = REGION_SLICES[region]
        resids = [str(x).split(":")[-1] for x in labs]
        regions[region] = {"chain": chain, "resids": resids, "slot": int(s),
                           "L": len(resids)}
    if not regions:
        raise ValueError(f"no mappable regions for {sample_id!r}")

    # ground-truth nearest-atom contact distance per consumed residue (for the first panel)
    pos = bm.folder_names.index(row["folder_name"])
    for region, r in regions.items():
        try:
            gt = np.asarray(bm.ground_truth(region, metric="nearest")[pos], dtype=float)
        except Exception:  # noqa: BLE001
            gt = np.full(r["L"], np.nan)
        r["dist"] = [float(x) for x in gt[:r["L"]]] + [float("nan")] * max(0, r["L"] - len(gt))

    imp, vmax = {}, 0.0
    for region, r in regions.items():
        s, L = r["slot"], r["L"]
        cur = np.array([np.nan_to_num(att[s:s + L, t]) for t in sel])  # [ncol, L]
        d = np.zeros_like(cur)
        d[1:] = cur[1:] - cur[:-1]
        imp[region] = d
        vmax = max(vmax, float(np.max(np.abs(d))) if d.size else 0.0)
    vmax = vmax or 1.0
    eps = float(delta_eps) if delta_eps is not None else 0.03 * vmax

    labels = {}
    for region, r in regions.items():
        for p in range(r["L"]):
            lab = labeler.residue_primary_label(sid, region, p)
            if lab:
                labels.setdefault(region, {})[r["resids"][p]] = lab

    epochs, prev = [], None
    for ci, t in enumerate(sel):
        key = keys[t]
        sc = (scores_by_key or {}).get(key, {}).get(sid)
        residues = [{"chain": r["chain"], "resid": r["resids"][p], "region": region,
                     "delta": float(imp[region][ci][p])}
                    for region, r in regions.items() for p in range(r["L"])]
        epochs.append({"key": key,
                       "label": "init" if str(key).startswith("init") else f"ep {_epoch_of(key)}",
                       "score": None if sc is None else float(sc),
                       "delta_score": None if (sc is None or prev is None) else float(sc - prev),
                       "residues": residues})
        if sc is not None:
            prev = sc

    return {"sample_id": sid, "pdb_id": str(row.get("pdb_id", "")), "title": title,
            "model": model_name, "eps": eps, "vmax": vmax, "regions": regions,
            "labels": labels, "epochs": epochs}


def render(data, pdb_path, out_png):
    """Render the prepared case study with PyMOL (import happens here; needs the PyMOL env)."""
    import math
    import tempfile

    import pymol
    from pymol import cmd
    from pymol.cgo import CYLINDER

    # wider canvases for the labelled panels (edge labels need room); axes get proportional widths
    # so the structure scale matches across panels.
    W_EPOCH, W_CHAIN, W_LABEL, H, FOV = 720, 940, 1560, 820, 20.0
    W = W_EPOCH
    pymol.finish_launching(["pymol", "-qc"])
    cmd.reinitialize()
    cmd.load(pdb_path, "cx")
    cmd.hide("everything", "cx")
    cmd.bg_color("white")
    cmd.show("cartoon", "cx")
    cmd.set("ray_opaque_background", 1)
    cmd.set("orthoscopic", 1)          # depth does not affect x/y projection -> exact label placing
    cmd.set("field_of_view", FOV)
    cmd.set("label_size", 26)
    cmd.set("label_color", "grey15")   # dark labels (requirement 3)
    cmd.set("label_font_id", 7)
    cmd.set("label_outline_color", "white")   # white halo so text reads over the cartoon (no box)
    cmd.set("label_connector", 0)      # leader lines are drawn as CGO cylinders instead

    def _resi(x):  # PyMOL reads a leading '-' as a range operator, so escape negatives
        x = str(x)
        return "\\" + x if x.startswith("-") else x

    def _sel(res):
        return f"cx and chain {res['chain']} and resi {_resi(res['resid'])}"

    regions = data["regions"]
    consumed_sel = "cx and (" + " or ".join(
        f"(chain {r['chain']} and resi {'+'.join(_resi(x) for x in r['resids'])})"
        for r in regions.values()) + ")"

    # Cα coordinates of every consumed residue, from the loaded structure
    coord = {}
    for region, r in regions.items():
        for resid in r["resids"]:
            c = cmd.get_coords(f"cx and chain {r['chain']} and resi {_resi(resid)} and name CA")
            if c is not None and len(c):
                coord[(r["chain"], resid)] = np.asarray(c[0], dtype=float)

    def _cen(region):
        pts = [coord[(regions[region]["chain"], rid)] for rid in regions[region]["resids"]
               if (regions[region]["chain"], rid) in coord]
        return np.mean(pts, axis=0) if pts else None

    ca_c, cb_c, pep_c = _cen("CDR3a"), _cen("CDR3b"), _cen("peptide")
    cdr_mid = np.mean([c for c in (ca_c, cb_c) if c is not None], axis=0)

    # ---- native orientation: orient on the consumed interface, then measured camera-space turns
    def _cam(P):
        """True on-screen coordinates of a world point (x=right, y=up)."""
        v = cmd.get_view()
        rot = np.array(v[0:9]).reshape(3, 3)
        cen0 = np.array(v[12:15])
        c = rot.dot(np.asarray(P) - cen0)
        return np.array([-c[0], -c[1], c[2]])

    def _angdiff(a, b):
        return ((a - b + 180.0) % 360.0) - 180.0

    cmd.orient(consumed_sel)
    # roll about the view axis so (cdr_mid - peptide) points to +y (up). Calibrate the turn sign
    # empirically with a 10 deg probe, then turn exactly onto +y - no hand-built view matrix.
    def _updown_angle():
        w = _cam(cdr_mid) - _cam(pep_c)
        return math.degrees(math.atan2(w[1], w[0]))
    th0 = _updown_angle()
    cmd.turn("z", 10.0)
    th1 = _updown_angle()
    per = _angdiff(th1, th0) / 10.0
    if abs(per) > 1e-3:
        cmd.turn("z", _angdiff(90.0, th1) / per)
    if _cam(cdr_mid)[1] < _cam(pep_c)[1]:      # CDR must sit above the peptide
        cmd.turn("z", 180.0)
    if _cam(ca_c)[0] > _cam(cb_c)[0]:          # CDR3a on the left, CDR3b on the right
        cmd.turn("y", 180.0)                   # rotate about the up axis -> mirrors L/R, keeps up

    # zoom to fit the interface fairly tightly (the labelled panel gets its side room from the
    # wider canvas, not from zooming out, so the structure stays large in every panel)
    campts = np.array([_cam(P) for P in coord.values()])
    ext = float(np.max(np.abs(campts[:, :2])))
    cmd.zoom(consumed_sel, buffer=max(3.0, 0.15 * ext))

    # consumed interface opaque + thick; rest faint context at 25% opacity
    cmd.set("cartoon_transparency", 0.75, "cx")          # grey context: 25% opacity
    cmd.set("cartoon_transparency", 0.0, consumed_sel)   # coloured residues: fully solid
    cmd.set("cartoon_loop_radius", 0.6)
    cmd.set("cartoon_tube_radius", 0.8)
    cmd.set("ray_shadows", 0)

    # ---- native label placement (pseudoatoms at screen-edge positions + CGO leader lines) ------
    def _screen_half():
        v = cmd.get_view()
        dist = -v[11]
        hh = dist * math.tan(math.radians(FOV) / 2.0)
        return hh * (W / float(H)), hh  # half-width, half-height in world units

    def _world_at(scr_x, scr_y, cam_z=0.0):
        """World point that projects to on-screen (scr_x, scr_y) at camera depth `cam_z`."""
        v = cmd.get_view()
        rot = np.array(v[0:9]).reshape(3, 3)
        cen0 = np.array(v[12:15])
        return cen0 + rot.T.dot(np.array([-scr_x, -scr_y, cam_z]))

    def _place_labels(entries):
        """entries: list of (residue_world_points, text, colour). Each label's text sits in a
        balanced left/right column with a leader line (in the label's colour) to the centroid of
        the residues it marks; the residues themselves are colour-marked by the caller."""
        hw, hh = _screen_half()
        step = 0.34 * hh                      # vertical spacing that clears the large label text
        top_lim, bot_lim = 0.92 * hh, -0.92 * hh
        if not entries:
            return
        rows = []
        for pts, txt, col in entries:
            ss = np.array([_cam(P) for P in pts], dtype=float)
            centroid = np.mean(np.array(pts, dtype=float), axis=0)
            rows.append((float(ss[:, 0].mean()), float(ss[:, 1].mean()), centroid, txt, col))
        by_x = sorted(rows, key=lambda e: e[0])   # balanced two-column split by x-rank
        mid = len(by_x) // 2
        left = sorted(by_x[:mid], key=lambda e: -e[1])
        right = sorted(by_x[mid:], key=lambda e: -e[1])
        cgo = []
        for side, xsign in ((left, -1.0), (right, 1.0)):
            n = len(side)
            if not n:
                continue
            xx = xsign * 0.72 * hw
            mean_y = float(np.mean([cy for _cx, cy, _c, _t, _col in side]))
            top = min(mean_y + (n - 1) / 2.0 * step, top_lim)
            if top - (n - 1) * step < bot_lim:
                top = min(bot_lim + (n - 1) * step, top_lim)
            for i, (_cx, _cy, centroid, txt, col) in enumerate(side):
                yy = top - i * step
                wbox = _world_at(xx, yy)
                cmd.pseudoatom("annot", pos=[float(wbox[0]), float(wbox[1]), float(wbox[2])],
                               label=txt)
                cgo.extend([CYLINDER, float(wbox[0]), float(wbox[1]), float(wbox[2]),
                            float(centroid[0]), float(centroid[1]), float(centroid[2]), 0.07,
                            col[0], col[1], col[2], col[0], col[1], col[2]])
        if cgo:
            cmd.load_cgo(cgo, "conn")
        cmd.show("labels", "annot")

    def _place_chain_labels():
        """Chain indicators (CDR3a / CDR3b / peptide) placed by each region, pushed apart so they
        clear each other and the per-residue labels: CDR3a up-left of its loop, CDR3b up-right,
        peptide below."""
        hw, hh = _screen_half()
        offs = {"CDR3a": (-0.02 * hw, 0.20 * hh),   # above the CDR3a loop, in the clear gap
                "CDR3b": (0.20 * hw, 0.03 * hh),    # right of the CDR3b loop
                "peptide": (-0.13 * hw, -0.14 * hh)}  # down-left of the peptide, into the free zone
        for region in ("CDR3a", "CDR3b", "peptide"):
            c = _cen(region)
            if c is None:
                continue
            s = _cam(c)
            dx, dy = offs[region]
            w = _world_at(float(s[0]) + dx, float(s[1]) + dy)
            cmd.pseudoatom("chainlab", pos=[float(w[0]), float(w[1]), float(w[2])], label=region)
        cmd.show("labels", "chainlab")

    def _clear_labels():
        cmd.delete("annot")
        cmd.delete("conn")
        cmd.delete("chainlab")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.image as mpimg
    import matplotlib.pyplot as plt
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import LinearSegmentedColormap, Normalize

    chg_cmap = LinearSegmentedColormap.from_list(
        "chg", [(0.85, 0.08, 0.08), (0.86, 0.86, 0.86), (0.05, 0.62, 0.12)])
    dist_cmap = LinearSegmentedColormap.from_list(
        "dist", [(0.05, 0.62, 0.12), (0.95, 0.82, 0.15), (0.85, 0.08, 0.08)])
    # qualitative palette to colour-mark residues by their structural label on the labels panel
    label_palette = [(0.12, 0.47, 0.71), (1.00, 0.50, 0.05), (0.17, 0.63, 0.17),
                     (0.84, 0.15, 0.16), (0.58, 0.40, 0.74), (0.09, 0.75, 0.81),
                     (0.89, 0.47, 0.76), (0.55, 0.34, 0.29), (0.74, 0.74, 0.13),
                     (0.30, 0.30, 0.30)]
    vmax = data["vmax"] or 1.0
    all_d = [d for r in regions.values() for d in r.get("dist", []) if np.isfinite(d)]
    dmin, dmax = (min(all_d), max(all_d)) if all_d else (0.0, 15.0)

    def _pymol_color(name, rgb):
        cmd.set_color(name, [float(rgb[0]), float(rgb[1]), float(rgb[2])])
        return name

    tmp = tempfile.mkdtemp()

    def _shoot(path):
        cmd.ray(W, H)
        cmd.png(path, dpi=150)

    # panel 0: the real nearest-atom contact distance (green near, red far); only the chain
    # indicators (CDR3a / CDR3b / peptide) are labelled here - no per-residue labels.
    W = W_CHAIN
    cmd.color("grey85", "cx")
    for region, r in regions.items():
        for rid, dv in zip(r["resids"], r.get("dist", [])):
            if np.isfinite(dv):
                nrm = (dv - dmin) / (dmax - dmin) if dmax > dmin else 0.0
                cmd.color(_pymol_color(f"d_{region}_{rid}", dist_cmap(nrm)),
                          f"cx and chain {r['chain']} and resi {_resi(rid)}")
    _place_chain_labels()
    p0 = os.path.join(tmp, "panel_contact.png")
    _shoot(p0)
    _clear_labels()

    # panel 1 (labels): colour-mark the residues by their structural label and name each label,
    # leader-lined (in the label's colour) to the residues it marks. Rendered on the wide canvas.
    W = W_LABEL
    label_groups = {}
    for region, r in regions.items():
        for rid in r["resids"]:
            lab = data["labels"].get(region, {}).get(rid)
            key = (r["chain"], rid)
            if lab and key in coord:
                label_groups.setdefault(lab, []).append((r["chain"], rid, key))
    label_colors = {lab: label_palette[i % len(label_palette)]
                    for i, lab in enumerate(sorted(label_groups))}
    cmd.color("grey85", "cx")
    for lab, members in label_groups.items():
        col = label_colors[lab]
        for chain, rid, _key in members:
            cmd.color(_pymol_color(f"lab_{chain}_{rid}", col),
                      f"cx and chain {chain} and resi {_resi(rid)}")
    entries = [([coord[key] for _c, _r, key in members], lab, label_colors[lab])
               for lab, members in label_groups.items()]
    _place_labels(entries)
    p_labels = os.path.join(tmp, "panel_labels.png")
    _shoot(p_labels)
    _clear_labels()
    W = W_EPOCH   # narrower canvas for the (unlabelled) epoch panels

    # epoch panels (skip the all-grey init baseline; keep its role in the first delta)
    show = data["epochs"][1:]
    epanels = []
    for ci, ep in enumerate(show, start=1):
        cmd.color("grey85", "cx")
        for j, res in enumerate(ep["residues"]):
            nrm = res["delta"] / vmax
            cmd.color(_pymol_color(f"c{ci}_{j}", chg_cmap(0.5 + 0.5 * max(-1.0, min(1.0, nrm)))),
                      _sel(res))
        p = os.path.join(tmp, f"panel_{ci}.png")
        _shoot(p)
        epanels.append(p)

    # ---- compose a single row: distance | labels | epochs ----------------------------------
    green, red = (0.05, 0.62, 0.12), (0.85, 0.08, 0.08)
    ncol = 2 + len(epanels)
    # the two labelled structure panels get a proportionally wider axis (their image is wider) so
    # the structure stays at the same scale as the narrower epoch panels
    rc = W_CHAIN / float(W_EPOCH)   # distance panel (narrower -> smaller gap to the labels panel)
    r0 = W_LABEL / float(W_EPOCH)   # structural-labels panel
    fig, axes = plt.subplots(1, ncol, figsize=((rc + r0 + len(epanels)) * 1.7, 4.7),
                             gridspec_kw={"width_ratios": [rc, r0] + [1.0] * len(epanels)})
    axes = np.atleast_1d(axes).ravel()
    # tight spacing: small top gap under the title, panels close together and to the colorbar
    fig.subplots_adjust(left=0.006, right=0.994, top=0.86, bottom=0.24, wspace=-0.02)

    ax0 = axes[0]
    ax0.imshow(mpimg.imread(p0))
    ax0.axis("off")
    ax0.set_title("contact distance", fontsize=16)
    ax0.text(0.5, -0.05, "structure", transform=ax0.transAxes, ha="center", va="top",
             fontsize=15)

    ax1 = axes[1]
    ax1.imshow(mpimg.imread(p_labels))
    ax1.axis("off")
    ax1.set_title("structural labels", fontsize=16)

    for i, ep in enumerate(show, start=2):
        ax = axes[i]
        ax.imshow(mpimg.imread(epanels[i - 2]))
        ax.axis("off")
        # epoch id at the TOP of each panel
        ax.set_title(ep["label"], fontsize=16)
        # prediction probability value at the bottom (where the epoch id used to be), with the
        # delta beside it on the same line so the two never overlap
        sc, dd = ep["score"], ep["delta_score"]
        if sc is not None and dd is not None:
            ax.text(0.48, -0.05, f"{sc:.1f}", transform=ax.transAxes, ha="right", va="top",
                    fontsize=15, color="0.12")
            ax.text(0.52, -0.05, f"({'+' if dd >= 0 else '−'}{abs(dd):.1f})",
                    transform=ax.transAxes, ha="left", va="top", fontsize=15,
                    color=green if dd >= 0 else red, fontweight="bold")
        elif sc is not None:
            ax.text(0.5, -0.05, f"{sc:.1f}", transform=ax.transAxes, ha="center", va="top",
                    fontsize=15, color="0.12")

    # colorbars: distance under panel 0, importance change under the epoch panels (the labels
    # panel is categorical - its key is the on-structure text, so it needs no colorbar).
    cb_y, cb_h = 0.150, 0.018   # thinner colorbars, close beneath the panels' bottom text
    p_contact = ax0.get_position()
    p_labels = axes[1].get_position()
    p_first, p_last = axes[2].get_position(), axes[-1].get_position()
    # the distance panel is narrow, so widen its colorbar (toward the labels panel) enough that
    # the label is not clipped
    dw = max(p_contact.width, 0.20)
    cax_d = fig.add_axes([p_contact.x0, cb_y, dw, cb_h])
    cb_d = fig.colorbar(ScalarMappable(norm=Normalize(dmin, dmax), cmap=dist_cmap),
                        cax=cax_d, orientation="horizontal")
    cb_d.set_label("contact distance (Å): near → far", fontsize=13)
    cb_d.ax.tick_params(labelsize=11)
    cax_c = fig.add_axes([p_first.x0, cb_y, p_last.x1 - p_first.x0, cb_h])
    cb_c = fig.colorbar(ScalarMappable(norm=Normalize(-vmax, vmax), cmap=chg_cmap),
                        cax=cax_c, orientation="horizontal")
    cb_c.set_label("importance change: decrease → increase", fontsize=14)
    cb_c.ax.tick_params(labelsize=12)

    bits = [b for b in (data.get("sample_id"), data.get("pdb_id"), data.get("model")) if b]
    fig.suptitle("   ·   ".join(bits), fontsize=19, y=0.945)   # title close to the panels
    # crop the surrounding whitespace (notably the empty band below the colorbars) so the bars
    # sit close to the images
    fig.savefig(out_png, dpi=150, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    return out_png


def render_from_json(json_path, pdb_path, out_png):
    with open(json_path) as fh:
        data = json.load(fh)
    return render(data, pdb_path, out_png)


if __name__ == "__main__":
    import sys
    render_from_json(sys.argv[1], sys.argv[2], sys.argv[3])
    print("wrote", sys.argv[3])
