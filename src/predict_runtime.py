"""
================================================================================
PREDICT_RUNTIME — how long Script 05 (MCMC) will take, before and during production
================================================================================
The time of one star is (seconds per MCMC step) x (number of steps).

  seconds per step: set by the mesh (triangles per star), exposure-time smearing (cadence >= 300 s),
                    morphology (contact or not), the machine, and whether a second queue runs.
  number of steps : set by the convergence gate (50 tau and R-hat), between 1500 and the ceiling 6000;
                    it cannot be predicted per star, so it is given as the class's median and 84th
                    percentile, with the ceiling as the bound.

The estimate narrows as information arrives:
  pre   (after Script 04)     mesh unknown -> taken as a probability per class
  live  (while 05 runs)       the mesh gate's line in the log fixes the mesh; the [eta] line gives s/it

Subcommands (from Code/):
  python predict_runtime.py fit                 refit the speed model from this project's history
                                                (Runs/run_stats/05Optimization_chunks.csv) -> Runs/run_stats/runtime_model.json
  python predict_runtime.py backtest            leave-one-star-out test of the model on finished stars
  python predict_runtime.py pre [catalogue]     predict every star of the catalogue without a current result
  python predict_runtime.py live [logs...]      update with the running queues' logs (default Runs/phaseF_*.log)
  python3 predict_runtime.py calibrate          (WSL/Linux with PHOEBE) time forward models on THIS machine;
                                                a new machine's predictions are scaled by it
Without history (a new project) the shipped DEFAULTS are used; run `calibrate` once on the new machine.
Read-only on all pipeline records; writes only Runs/run_stats/runtime_model.json, speed_calibration.json and
runtime_prediction.csv.
================================================================================
"""
import csv
import glob
import json
import math
import os
import re
import sys
import time
from collections import defaultdict
from datetime import datetime

import numpy as np

import paths                      # run from the project root (Code/), like every stage
RS = os.path.join("Runs", "run_stats")
MODEL_JSON = os.path.join(RS, "runtime_model.json")
CALIB_JSON = os.path.join(RS, "speed_calibration.json")
CEILING = 6000
MESHES = (2000, 3000, 4000)

# Shipped defaults: fitted 29 Nov 2026 on 27 finished stars (i7-11700F, WSL2, mpirun -n 8, 14 walkers).
DEFAULTS = {
    "source": "shipped defaults (fit of 29 Nov 2026, i7-11700F, 27 stars)",
    "coef": {"base_s_it": 11.6, "mesh_exponent": 1.795, "smearing": 4.12, "noncontact": 2.46, "second_queue": 1.30},
    "scatter": 1.13,
    "steps": {"contact": {"median": 3400, "p84": 5500, "n": 19},
              "noncontact": {"median": 4200, "p84": 6000, "n": 8}},
    "mesh_prob": {"contact": {"2000": 0.47, "3000": 0.37, "4000": 0.16},
                  "noncontact": {"2000": 1.0, "3000": 0.0, "4000": 0.0}},
    "overhead": None,       # s/it at 2000 triangles / (2 x one forward model), set by fit + calibrate here
}


# ----------------------------------------------------------------------------- records
def _csv(path):
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def latest_by_star(path):
    out = {}
    if os.path.exists(path):
        for r in _csv(path):
            out[r["star"]] = r
    return out


def results(star):
    p = os.path.join(paths.RESULTS_DIR, f"results_{star.replace(' ', '_')}.csv")
    info = {}
    if os.path.exists(p):
        with open(p, encoding="utf-8") as f:
            for r in csv.reader(f):
                if len(r) > 2:
                    info[r[1]] = r[2]
    return info


def is_current(info):
    return info.get("run_id", "") >= "20261008"       # Phase E/F results (post-audit pipeline)


def star_class(star, morph):
    return "contact" if morph.get(star, {}).get("morphology", "contact") == "contact" else "noncontact"


def smearing(star, cad):
    c = cad.get(star, {}).get("cadence_s")
    try:
        return float(c) >= 300
    except (TypeError, ValueError):
        return False


def current_chain(chunks, star, final_steps):
    """The chunks of the star's current chain: walk back from the last chunk while steps join up."""
    cs = sorted((c for c in chunks if c["star"] == star), key=lambda c: c["ended"])
    if not cs or int(cs[-1]["step_to"]) != final_steps:
        return []
    chain = [cs[-1]]
    for c in reversed(cs[:-1]):
        if int(c["step_to"]) == int(chain[-1]["step_from"]):
            chain.append(c)
        if int(chain[-1]["step_from"]) == 0:
            break
    return list(reversed(chain)) if int(chain[-1]["step_from"]) <= 100 else []


def history():
    """Finished stars with their current chains, sessions, mesh and class."""
    chunks = _csv(os.path.join(RS, "05Optimization_chunks.csv"))
    for c in chunks:
        c["t1"] = datetime.strptime(c["ended"], "%Y-%m-%d %H:%M:%S").timestamp()
        c["t0"] = c["t1"] - float(c["chunk_seconds"])
    cad = latest_by_star(os.path.join(RS, "02DataAcquisition_stars.csv"))
    morph = latest_by_star(os.path.join(RS, "04Modeling_stars.csv"))
    stars = sorted({c["star"] for c in chunks if not c["star"].startswith("ZZ")})
    out = []
    for star in stars:
        info = results(star)
        if not is_current(info) or not info.get("steps"):
            continue
        chain = current_chain(chunks, star, int(float(info["steps"])))
        if not chain:
            continue
        sessions = []
        for rid in dict.fromkeys(c["run_id"] for c in chain):
            cs = [c for c in chain if c["run_id"] == rid]
            t0, t1 = min(c["t0"] for c in cs), max(c["t1"] for c in cs)
            conc = int(any(c["run_id"] != rid and c["star"] != star and t0 <= c["t1"] <= t1 for c in chunks))
            sessions.append({"run_id": rid, "s_it": float(np.median([float(c["s_per_iter"]) for c in cs])),
                             "n": sum(int(c["steps"]) for c in cs), "conc": conc})
        out.append({"star": star, "ntri": int(float(info.get("ntriangles") or 2000)),
                    "smear": smearing(star, cad), "cls": star_class(star, morph),
                    "steps": int(float(info["steps"])), "mcmc_s": sum(float(c["chunk_seconds"]) for c in chain),
                    "sessions": sessions})
    return out


# ----------------------------------------------------------------------------- model
def design(ntri, smear, cls, conc):
    return [1.0, math.log(ntri / 2000.0), float(smear), float(cls != "contact"), float(conc)]


def fit_model(hist):
    X, y = [], []
    for h in hist:
        for s in h["sessions"]:
            X.append(design(h["ntri"], h["smear"], h["cls"], s["conc"]))
            y.append(math.log(s["s_it"]))
    X, y = np.array(X), np.array(y)
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    sd = float((y - X @ b).std(ddof=X.shape[1])) if len(y) > X.shape[1] else math.log(DEFAULTS["scatter"])
    m = {"coef": {"base_s_it": math.exp(b[0]), "mesh_exponent": b[1], "smearing": math.exp(b[2]),
                  "noncontact": math.exp(b[3]), "second_queue": math.exp(b[4])},
         "scatter": math.exp(sd), "steps": {}, "mesh_prob": {}}
    for cls in ("contact", "noncontact"):
        st = sorted(h["steps"] for h in hist if h["cls"] == cls)
        if st:
            m["steps"][cls] = {"median": float(np.median(st)), "p84": float(np.percentile(st, 84)), "n": len(st)}
        else:
            m["steps"][cls] = DEFAULTS["steps"][cls]
        meshes = [h["ntri"] for h in hist if h["cls"] == cls]
        m["mesh_prob"][cls] = ({str(k): meshes.count(k) / len(meshes) for k in MESHES} if meshes
                               else DEFAULTS["mesh_prob"][cls])
    return m


def s_it(model, ntri, smear, cls, conc, calib_scale=1.0):
    c = model["coef"]
    v = c["base_s_it"] * (ntri / 2000.0) ** c["mesh_exponent"]
    v *= (c["smearing"] if smear else 1.0) * (c["noncontact"] if cls != "contact" else 1.0)
    v *= c["second_queue"] if conc else 1.0
    return v * calib_scale


def load_model():
    if os.path.exists(MODEL_JSON):
        with open(MODEL_JSON, encoding="utf-8") as f:
            return json.load(f)
    return dict(DEFAULTS)


def calib_scale(model):
    """Machine factor: (this machine's 2000-triangle model time) / (the reference machine's), when both exist."""
    if not os.path.exists(CALIB_JSON):
        return 1.0, "no calibration on this machine (history/defaults as is)"
    with open(CALIB_JSON, encoding="utf-8") as f:
        cal = json.load(f)
    ref = model.get("reference_t_eval_2000")
    if not ref or cal.get("host") == model.get("reference_host"):
        return 1.0, f"calibration of {cal.get('host')} is the reference machine"
    return cal["t_eval"]["2000"] / ref, f"scaled by this machine's calibration ({cal.get('host')})"


def predict_star(model, star, smear, cls, conc, scale=1.0, ntri=None):
    """Expected s/it (over the mesh probability unless ntri is known) and times in hours."""
    probs = {int(k): v for k, v in model["mesh_prob"][cls].items()} if ntri is None else {ntri: 1.0}
    e = sum(p * s_it(model, n, smear, cls, conc, scale) for n, p in probs.items())
    worst = s_it(model, max(n for n, p in probs.items() if p > 0), smear, cls, conc, scale)
    st = model["steps"][cls]
    sc = model.get("scatter", DEFAULTS["scatter"])      # s/it scatter: x1 on the 84th band, x2 on the bound
    return {"s_it": e, "h_med": e * st["median"] / 3600, "h_84": e * sc * st["p84"] / 3600,
            "h_max": worst * sc ** 2 * CEILING / 3600}


# ----------------------------------------------------------------------------- commands
def cmd_fit():
    hist = history()
    m = fit_model(hist)
    m["source"] = f"fit {datetime.now():%Y-%m-%d %H:%M} on {len(hist)} finished stars ({sum(len(h['sessions']) for h in hist)} sessions)"
    old = load_model()
    for k in ("reference_t_eval_2000", "reference_host", "overhead"):
        if old.get(k) is not None:
            m[k] = old[k]
    with open(MODEL_JSON, "w", encoding="utf-8") as f:
        json.dump(m, f, indent=1)
    c = m["coef"]
    print(m["source"])
    print(f"  base {c['base_s_it']:.1f} s/it (contact, 2000 triangles, no smearing, one queue); scatter x{m['scatter']:.2f}")
    print(f"  mesh 3000 x{1.5 ** c['mesh_exponent']:.2f}, 4000 x{2 ** c['mesh_exponent']:.2f}; smearing x{c['smearing']:.2f}; "
          f"non-contact x{c['noncontact']:.2f}; second queue x{c['second_queue']:.2f}")
    for cls, st in m["steps"].items():
        print(f"  steps {cls}: median {st['median']:.0f}, 84th {st['p84']:.0f} (n {st['n']}); mesh "
              + ", ".join(f"{k} {v:.0%}" for k, v in m["mesh_prob"][cls].items()))
    print(f"wrote {MODEL_JSON}")


def cmd_backtest():
    hist = history()
    rows = []
    for h in hist:
        m = fit_model([x for x in hist if x["star"] != h["star"]])
        conc = round(sum(s["conc"] * s["n"] for s in h["sessions"]) / max(1, sum(s["n"] for s in h["sessions"])))
        meas = sum(s["s_it"] * s["n"] for s in h["sessions"]) / sum(s["n"] for s in h["sessions"])
        true_mesh = predict_star(m, h["star"], h["smear"], h["cls"], conc, ntri=h["ntri"])
        prob_mesh = predict_star(m, h["star"], h["smear"], h["cls"], conc)
        rows.append((h, meas, true_mesh, prob_mesh))
    lr_true = [math.log(t["s_it"] / meas) for h, meas, t, p in rows]
    lr_prob = [math.log(p["s_it"] / meas) for h, meas, t, p in rows]
    print(f"Leave-one-star-out on {len(rows)} finished stars")
    print(f"  s/it, true mesh       : median ratio x{math.exp(np.median(lr_true)):.2f}, scatter x{math.exp(np.std(lr_true)):.2f}, "
          f"worst x{math.exp(max(lr_true, key=abs)):.2f}")
    print(f"  s/it, mesh probability: median ratio x{math.exp(np.median(lr_prob)):.2f}, scatter x{math.exp(np.std(lr_prob)):.2f}, "
          f"worst x{math.exp(max(lr_prob, key=abs)):.2f}")
    for label, k in (("true mesh", 2), ("mesh probability", 3)):
        within84 = sum(r[0]["mcmc_s"] / 3600 <= r[k]["h_84"] for r in rows)
        withinmax = sum(r[0]["mcmc_s"] / 3600 <= r[k]["h_max"] for r in rows)
        ratio = [r[0]["mcmc_s"] / 3600 / r[k]["h_med"] for r in rows]
        print(f"  MCMC time, {label:16}: <= 84th-percentile prediction {within84}/{len(rows)}, <= ceiling bound "
              f"{withinmax}/{len(rows)}; actual/median-prediction {min(ratio):.2f}-{max(ratio):.2f} (median {np.median(ratio):.2f})")
    print(f"\n  {'star':10} {'cls':10} {'tri':>4} {'sm':>2} {'meas s/it':>9} {'pred(true)':>10} {'pred(prob)':>10} "
          f"{'MCMC h':>7} {'pred med h':>10} {'pred 84 h':>9}")
    for h, meas, t, p in rows:
        print(f"  {h['star']:10} {h['cls']:10} {h['ntri']:4} {'y' if h['smear'] else '-':>2} {meas:9.1f} {t['s_it']:10.1f} "
              f"{p['s_it']:10.1f} {h['mcmc_s'] / 3600:7.1f} {t['h_med']:10.1f} {t['h_84']:9.1f}")


def pending(catalogue):
    cad = latest_by_star(os.path.join(RS, "02DataAcquisition_stars.csv"))
    morph = latest_by_star(os.path.join(RS, "04Modeling_stars.csv"))
    out = []
    for r in _csv(catalogue):
        star = r["name"]
        if is_current(results(star)):
            continue
        if os.path.exists(os.path.join(paths.RESULTS_DIR, f"parked_{star.replace(' ', '_')}.txt")):
            continue
        out.append((star, smearing(star, cad), star_class(star, morph), cad.get(star, {}).get("cadence_s", "?")))
    return out


def cmd_pre(catalogue, live_info=None):
    model = load_model()
    scale, why = calib_scale(model)
    print(f"model: {model.get('source')}; {why}")
    rows, tot = [], defaultdict(float)
    for star, smear, cls, cadence in pending(catalogue):
        li = (live_info or {}).get(star)
        p1 = predict_star(model, star, smear, cls, 0, scale, ntri=li.get("ntri") if li else None)
        p2 = predict_star(model, star, smear, cls, 1, scale, ntri=li.get("ntri") if li else None)
        done = li.get("step", 0) if li else 0
        if li and li.get("s_it"):                       # measured speed replaces the model's
            p1 = dict(p1, s_it=li["s_it"])
        st = model["steps"][cls]
        rem = lambda n: max(0, n - done) * p1["s_it"] / 3600
        row = {"star": star, "class": cls, "cadence_s": cadence, "smearing": smear,
               "mesh": li.get("ntri") if li else "?", "step_now": done,
               "s_it_1q": round(p1["s_it"], 1), "s_it_2q": round(p2["s_it"], 1),
               "h_to_median": round(rem(st["median"]), 1), "h_to_84th": round(rem(st["p84"]), 1),
               "h_to_ceiling_worst": round(max(0, CEILING - done) * (p1["s_it"] if li and li.get("ntri") else
                                                                     p1["h_max"] * 3600 / CEILING) / 3600, 1)}
        rows.append(row)
        tot["med"] += row["h_to_median"]
        tot["84"] += row["h_to_84th"]
        tot["max"] += row["h_to_ceiling_worst"]
    q2 = 2 / model["coef"]["second_queue"]              # throughput of two queues against one
    print(f"\n{'star':11} {'class':10} {'cad':>5} {'mesh':>5} {'step':>5} {'s/it':>6} {'2q s/it':>7} "
          f"{'h median':>8} {'h 84th':>7} {'h worst':>8}")
    for r in rows:
        print(f"{r['star']:11} {r['class']:10} {str(r['cadence_s'])[:5]:>5} {str(r['mesh']):>5} {r['step_now']:5} "
              f"{r['s_it_1q']:6.1f} {r['s_it_2q']:7.1f} {r['h_to_median']:8.1f} {r['h_to_84th']:7.1f} "
              f"{r['h_to_ceiling_worst']:8.1f}")
    print(f"\n{len(rows)} stars. Total, one queue: {tot['med'] / 24:.1f} d (median steps), {tot['84'] / 24:.1f} d (84th), "
          f"{tot['max'] / 24:.1f} d (all at the ceiling, worst mesh)")
    print(f"           two queues: {tot['med'] / 24 / q2:.1f} d, {tot['84'] / 24 / q2:.1f} d, {tot['max'] / 24 / q2:.1f} d "
          f"(x{q2:.2f} throughput)")
    path = os.path.join(RS, "runtime_prediction.csv")
    if rows:
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"wrote {path}")


def parse_live(logs):
    """Running star per log: mesh from the gate lines, last [eta] step and s/it."""
    info = {}
    for log in logs:
        with open(log, "rb") as f:
            text = f.read().decode("utf-8", "replace").replace("\r", "\n")
        starts = list(re.finditer(r"OPTIMISATION: (.+?)  \(", text))
        if not starts:
            continue
        star = starts[-1].group(1)
        if is_current(results(star)):                      # finished (an old log's last block)
            continue
        if re.search(rf"\[runstats\] {re.escape(star)}: (done|skipped)", text[starts[-1].end():]):
            continue
        # every block of this star, newest first (a resumed star's mesh line is in an earlier session)
        bounds = [m.end() for m in starts] + [len(text)]
        blocks = [text[bounds[k]:bounds[k + 1]] for k, m in enumerate(starts) if m.group(1) == star][::-1]
        d = {"log": os.path.basename(log),
             "state": "stopped" if re.search(r"05 exited with code \d+", text[starts[-1].end():]) else "running"}
        for body in blocks:
            if "ntri" not in d:
                r = re.search(r"\[mesh\] raised from \d+ to (\d+)", body)
                if r:
                    d["ntri"] = int(r.group(1))
                elif re.search(r"\[mesh\] 2000 triangles: noise", body):
                    d["ntri"] = 2000
            if "s_it" not in d:
                etas = re.findall(r"\[eta\] (\d+)/6000 steps · last \d+ chunk\(s\) ([\d.]+) s/it", body)
                if etas:
                    d["s_it"] = float(etas[-1][1])
                    d.setdefault("step", int(etas[-1][0]))
            if "step" not in d:
                r = re.search(r"\[resume\] Loaded .*?(\d+)/6000", body)
                if r:
                    d["step"] = int(r.group(1))
            if "Bundle loaded" in body and "[resume]" not in body:
                break                                       # the chain's fresh start: older blocks are another chain
        info[star] = d
    return info


def cmd_live(logs, catalogue):
    logs = logs or sorted(glob.glob(os.path.join("Runs", "phaseF_*.log")))
    info = parse_live(logs)
    for star, d in info.items():
        print(f"{d['state']}: {star} ({d['log']}): mesh {d.get('ntri') or 'not in this session'}, "
              f"step {d.get('step', 0)}, {d.get('s_it', '?')} s/it")
    cmd_pre(catalogue, info)


def cmd_calibrate():
    """Time forward models at 2000/3000/4000 triangles on this machine (PHOEBE needed)."""
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    import phoebe
    phoebe.logger(clevel="ERROR")
    ref = None
    for star in ("NU Cyg", "BV Dra", "DN Cam"):
        p = os.path.join(paths.BUNDLE_DIR, f"bundle_{star.replace(' ', '_')}_final.phoebe")
        if os.path.exists(p):
            ref = (star, p)
            break
    if not ref:
        sys.exit("no reference contact bundle found (data/bundles/bundle_<star>_final.phoebe)")
    b = phoebe.load(ref[1])
    t = {}
    for ntri in MESHES:
        b.set_value_all("ntriangles", ntri)
        b.run_compute(model="calib", overwrite=True)            # warm-up
        times = []
        for _ in range(6 if ntri == 2000 else 3):
            t0 = time.perf_counter()
            b.run_compute(model="calib", overwrite=True)
            times.append(time.perf_counter() - t0)
        t[str(ntri)] = float(np.median(times))
        print(f"  {ntri} triangles: {t[str(ntri)]:.2f} s per model (median of {len(times)})")
    load = os.getloadavg()[0] if hasattr(os, "getloadavg") else float("nan")
    cal = {"host": os.uname().nodename if hasattr(os, "uname") else "?", "date": f"{datetime.now():%Y-%m-%d %H:%M}",
           "reference_star": ref[0], "t_eval": t, "load_avg_1min": load,
           "mesh_exponent_measured": math.log(t["4000"] / t["2000"]) / math.log(2)}
    with open(CALIB_JSON, "w", encoding="utf-8") as f:
        json.dump(cal, f, indent=1)
    model = load_model()
    two = 2 * t["2000"]
    print(f"  load average {load:.1f}; mesh exponent from timings {cal['mesh_exponent_measured']:.2f} "
          f"(history {model['coef']['mesh_exponent']:.2f})")
    print(f"  2 x model time = {two:.1f} s against the history base {model['coef']['base_s_it']:.1f} s/it "
          f"(overhead x{model['coef']['base_s_it'] / two:.2f})")
    if model.get("reference_host") in (None, cal["host"]):
        model["reference_host"], model["reference_t_eval_2000"] = cal["host"], t["2000"]
        model["overhead"] = model["coef"]["base_s_it"] / two
        with open(MODEL_JSON, "w", encoding="utf-8") as f:
            json.dump(model, f, indent=1)
        print(f"  this machine recorded as the reference in {MODEL_JSON}")
    print(f"wrote {CALIB_JSON}")


def main():
    args = sys.argv[1:]
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    cat = os.path.join(paths.TARGETS_DIR, "phaseF_queue.csv")
    if not args or args[0] in ("-h", "--help"):
        print(__doc__)
    elif args[0] == "fit":
        cmd_fit()
    elif args[0] == "backtest":
        cmd_backtest()
    elif args[0] == "pre":
        cmd_pre(args[1] if len(args) > 1 else cat)
    elif args[0] == "live":
        cmd_live(args[1:], cat)
    elif args[0] == "calibrate":
        cmd_calibrate()
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
