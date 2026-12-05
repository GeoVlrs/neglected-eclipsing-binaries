"""
================================================================================
AUDIT — ERROR BUDGET OF EACH FINISHED STAR (statistical and systematic terms)
================================================================================
Summary:
    The results files quote MCMC intervals only. This audit lists, per finished
    star (a results file whose input_bundle_sha is the current bundle's), every
    term the thesis tables need (Pipeline_Log Entries 110, 112, 115-118, 124, 126):

      stat      the MCMC 1-sigma (results file), and beta, a correlated-residual
                factor from the final residuals (time-averaging method: beta =
                measured scatter of N-point binned residuals / (sigma_1 / sqrt(N)
                * sqrt(M / (M - 1))), mean over N = 2..15; Winn et al. 2008, read
                through Cubillos et al. 2017, who show it can underestimate
                correlated noise: a lower bound);
      q         contact stars: incl/fill-out change over the q range
                (Audits/q_systematics.csv); semi-detached: q is fitted;
      T1        sigma_T1 (Audits/t1_anchor.csv) x dT2/dT1 at a fixed TESS-band
                surface-brightness ratio (blackbodies, 600-1000 nm, as Entry 110):
                T2_sys_T1, blackbody only, an upper bound for ramp stars.
                T2_sys_T1_lo/_hi (Entry 135) add the gravity-darkening change: for a
                non-contact star, moving T1 by -/+sigma also moves the primary along
                the 6600-8000 K ramp (gravdark.py), by S x (change in ramp fraction);
      gd        (Entry 135) the gravity-darkening choice for non-contact stars: the
                T2 shift from the ramp to the two end members (step8000, step6600)
                at the adopted T1; zero outside 6600-8000 K, where all three agree.
                Contact stars use step8000, chosen by chi-squared (Entry 93): blank.
                S = dT2 per unit ramp fraction of the primary (beta 0.32 -> 1.0,
                albedo 0.6 -> 1.0), from converged Nelder-Mead fits in
                Audits/model_tests.csv that differ only in the primary's beta
                (slope of T2 against beta1, median over matching groups). A
                stalled fit counts only if named in ACCEPT_STALLED (RZ Dra G1,
                Entry 139); gd_S_src then says so. Stars
                without such fits borrow the measured range: the smaller |S| for
                the T1 term, the larger for the gd term (both conservative). The
                secondary's own ramp position is not varied (secondaries of the
                finished stars are below 6600 K);
      spot      a star's own shifts where it has converged spotted fits
                (Audits/spot_terms.csv); otherwise, for stars with |O'Connell|
                >= 1 % (Audits/oconnell.csv), the sample-wide term from the spot
                tests on six stars (i -0.9..+1.0 deg, q -4..+3 %, f -0.001..+0.008,
                T2 <= 81 K, detached <= 120 K): interim values under the spot-term
                rule of 11 Nov 2026 (see SPOT below);
      LD        sample-wide i +0.8..+2.1 deg (linear 0.6 against table LD); a star with its own
                limb-darkening fits uses its own shifts instead (Audits/ld_terms.csv: star,
                i_deg, q_pct, f, T2_K, source; GK Cep from Entry 193, 13 more from Entry 196,
                each a range from zero (option 2, 24 Nov); columns ld_q_pct, ld_f, ld_T2_K, ld_src);
      l3        fitted, fixed or none (from the flags). Fitted and fixed values are
                converted to the share of the mean model flux (Entries 136-137):
                in PHOEBE's dataset-scaled mode l3_frac puts k times more third
                light into the model, l3_eff/(1-l3_eff) = k l3_frac/(1-l3_frac),
                k from Audits/l3_scaling.csv (k_final, measured on the final
                bundle; used only if its l3_frac_med equals the results file's).
                Columns l3_frac (raw), l3_k, l3_pct, l3_pct_lo/_hi (16/84 %);
      floor     share of bins where the 0.003 error floor dominates.

    Semi-detached stars: r2 (constrained to the lobe) gets an error from the q
    posterior: for 300 posterior draws, q and requiv@primary are set in the final
    bundle, the constraints run, and r2 = requiv@secondary / sma is read; the same
    pass gives the primary's fraction of its lobe (requiv / requiv_max) and the
    share of draws above 0.97. When the PRIMARY is the lobe-filling star (Entry 186:
    SU Cep; read from the bundle's semidetached constraint), the roles swap: the draws
    set q and requiv@secondary, and the constrained r1 and the secondary's fraction of
    its lobe go to the columns r1, r1_lo, r1_hi, r2_lobe_med, r2_lobe_p97 (the r2 and
    r1_lobe columns stay empty); column lobe_filler names the star at its lobe.

    T1 term with an asymmetric sigma_T1 (Entry 187: SU Cep -650/+1000 K): t1_anchor.csv's
    sigma_T1_lo / sigma_T1_hi set T2_sys_T1_lo / _hi (and the ramp shifts at T1 - lo,
    T1 + hi); T2_sys_T1 stays sigma_T1 (the larger side) x dT2/dT1. Equal sides give the
    symmetric values of before.

    Read-only: loads the final bundles, computes no light curve.
Incremental (Entry 175): a row is recomputed only if the star is new or an input of that row
changed (result, bundles, sigma_T1, q term, O'Connell, spot or blend term, third-light scaling,
error floor, gravity-darkening slope, or this script's code). All other rows are kept verbatim.
What each row was computed from is recorded in Audits/error_budget_inputs.json. A row whose
result is no longer current is removed. The table is replaced atomically after every star, so
an interrupted run loses nothing and the next run continues.
Usage (WSL, from Code/; about a minute per recomputed star):
    python3 Audits/audit_error_budget.py                  new and changed stars of the queue
    python3 Audits/audit_error_budget.py --check          report what would be recomputed; no writing
    python3 Audits/audit_error_budget.py --star "ES UMa"  also force this star (repeatable)
    python3 Audits/audit_error_budget.py --all            recompute every finished star
    python3 Audits/audit_error_budget.py <catalogue.csv>  compute only these stars; others are kept
    AUDIT_DIR=<folder> reads the tables from, and writes to, a copy of Audits/ (for tests).
Output:
    Audits/error_budget.csv, Audits/error_budget_inputs.json; a table on stdout.
================================================================================
"""
import argparse
import ast
import csv
import hashlib
import json
import logging
import math
import os
import sys

import numpy as np

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)
AUDIT = os.environ.get("AUDIT_DIR") or os.path.join(CODE, "Audits")   # a copy, for tests
OUT = os.path.join(AUDIT, "error_budget.csv")
INPUTS = os.path.join(AUDIT, "error_budget_inputs.json")   # what each row was computed from
BURN = 350
N_DRAWS = 300
# Spot term (Entries 115-118, widened in 146-147 by TZ Lyr's continued spot fits:
# i +0.23/+0.45 deg, q -1.0/-3.7 %, T2 +14/+33 K). q is two-sided. A minimum,
# not a per-star error. Since Entry 163 i and f are two-sided as well: V1128 Tau's
# spotted fit moved i by -0.85 deg and f by -0.001 (the first negative shifts), so
# the ranges now span the spot tests on six stars (V842 Her, V358 Cep, PX Car,
# TZ Lyr, OT Cep, V1128 Tau). T2 is kept at <=35 K (OT Cep +41, V1128 Tau +81 K
# exceed it; both carry their own term).
SPOT = {"i_deg": "-0.9..+1.0", "q_pct": "-4..+3", "f": "-0.001..+0.008", "T2_K": "<=81"}
# T2: <= 81 K is the largest shift among the contact and semi-detached spot tests
# (V1128 Tau +81, OT Cep +41, the others <= 35 K); detached stars keep PX Car's
# +120 K, quoted separately since Entry 117 (interim values, user decision 11 Nov).
SPOT_T2_DETACHED = "<=120"
#
# SPOT-TERM RULE, fixed 11 Nov 2026 before any further spot fits (Entry 164).
# Fixed in advance so that the term cannot drift towards whatever looks best.
#  1. A spot shift = a CONVERGED spotted fit minus a no-spot reference fit of the
#     same batch and settings (the better-chi2 converged spot fit if both stars were
#     tried). Fits stopped at the model cap are continued to convergence or not used.
#  1a. ADDED 13 Nov 2026, after DF Hya (Entry 169-170); an amendment made after seeing
#     that case, not part of the rule as first fixed. A converged spot fit is not used
#     while a spot fit of the same batch that stopped at the model cap has a chi2 less
#     than half of its own. The capped fit is then continued (once, up to the same
#     cap). If it converges, item 1 applies (the better-chi2 converged fit). If it still
#     has not converged, the star has no own term and takes the sample-wide term.
#     Reason: Nelder-Mead "converged" means the simplex shrank, not that the best
#     solution was found. chi2 of the converged fit / capped rival so far: V1128 Tau
#     408 / 772, TY UMa 49.9 / equal, BV Dra 80.1 / 82.1 (unaffected), DF Hya
#     244.7 / 44.2 (the one case the amendment acts on).
#  1b. AMENDMENT 2, 20 Nov 2026 (Entry 183; user decision after the held decisions 2, 4, 5).
#     REPLACES items 1 and 1a. Made after seeing BW Dra, GW Gem and EF Cep, on evidence
#     that does not depend on their terms: in the 35 restarts on disk, all 8 restarts of
#     NM-"converged" fits moved (i up to 0.51 deg, q up to 7 %), while capped fits split
#     into settled and improving. The NM flag (chi2 spread < 0.01) lies far below the mesh
#     noise, so it is not used. Thresholds fixed before any new run; applied to every star.
#     a. A fit is SETTLED when one restart from its best point (a continuation, fresh
#        simplex) changes chi2 by <= max(1, chi2r) x max(1, mesh noise) and each term
#        quantity (i, T2, f, q) by <= max(0.25 x chain sigma, floor: 0.1 deg, 10 K,
#        0.005, 1 %). SETTLED-BOUNDARY: settled with > 20 % of models rejected or a
#        radius/parameter at its lobe or bound (a constrained optimum; flagged).
#        IMPROVING: chi2 still falls beyond tolerance. UNSETTLED: parameters move
#        beyond tolerance without a better chi2. Runs/tools/settle.py; Audits/fit_status.csv.
#     b. Fits that feed a term run in restart chunks of 400 models until settled
#        (Runs/tools/run_until_settled.py), ceiling 2400 models; the no-spot reference too.
#     c. Per hypothesis (spot on one star / the other) its best SETTLED fit counts, the
#        lowest chi2, whatever the NM flag; a worse fit simply loses (item 1a not needed).
#     d. Term = shift of the best hypothesis's settled fit from the settled reference,
#        as a range from zero. Another hypothesis joins the range if its chi2 is within
#        the chi2 tolerance of the best, or if the preference does not survive one model
#        at the next finer mesh (audit_model_tests.py --eval-only).
#     e. Halfway rule: a hypothesis still improving at the ceiling defines the term only
#        if its chi2 already beats every settled alternative by more than the tolerance;
#        its range is then widened by its last-chunk drift and flagged "unfinished".
#        Otherwise the star takes the sample-wide term.
#     RZ Dra G1 below (ACCEPT_STALLED) is settled-boundary under (a).
#  2. Residual wave A_res of a finished star: the rms of a 4th-order Fourier series
#     fitted by least squares to the 151 binned residuals (data - model) of its
#     production fit, in % of the normalised flux (the constant term is fitted but
#     not counted: an offset is not a wave). The Fourier series keeps the
#     coherent wave and drops bin-to-bin noise. It measures any coherent misfit;
#     the spot fit tests whether a spot explains it. (Reason: V1128 Tau's maxima
#     differ by only 0.47 %, yet its residuals carry a +-1.5 % wave and it gave the
#     largest T2 shift: the O'Connell size alone misses spots.)
#  3. Trigger: a star carries a spot term if |O'Connell| >= 1 % or A_res >= 0.3 %
#     (the systematic error floor of 04, SYS_ERROR_FLOOR). Each such finished star
#     is proposed for spot fits (spot on each star, start longitudes 90 and 270, and
#     the reference); the user approves each batch.
#  4. A star with its own converged spotted fits uses its own shifts (spot_terms.csv).
#  5. Any other triggered star: per quantity (i in deg, q in %, f, T2 in % of T2),
#     the term is +-k * A_res, k = the 90th percentile of |shift| / A_res over the
#     converged fits of its group (contact and semi-detached together; detached
#     apart), PROVIDED the group has >= 8 converged fits and a one-sided Spearman
#     test of |shift| against A_res gives p < 0.05 for that quantity. Otherwise the
#     flat term: the largest |shift| (two-sided) while the group has fewer than 10
#     converged fits, the 90th percentile of |shift| from 10 on.
#  6. The term is recomputed ONCE, in the January audit pass after the production
#     freeze, and reported with N, the statistic used and the test result; it is
#     not retuned star by star.
#  7. Until then (interim): the flat values above (SPOT, SPOT_T2_DETACHED), which
#     include capped fits, and the trigger |O'Connell| >= 1 % (A_res is not computed
#     yet).
# Per-star spot terms (user decision 6 Nov, option 2; first used Entry 162):
# Audits/spot_terms.csv (star, i_deg, q_pct, f, T2_K, source) replaces the
# sample-wide term for a star whose own spotted fits exist, whatever its O'Connell.
SPOT_TERMS_CSV = os.path.join(AUDIT, "spot_terms.csv")
# Blend terms (Entry 166): for a star whose TESS aperture holds a variable neighbour that
# was NOT removed (Targets/variable_neighbours.csv lists the removed ones), the shift that
# removing it produced in test fits (Audits/blend_terms.csv: star, i_deg, f, T2_K,
# source). Optional; a missing file means no blend terms.
BLEND_TERMS_CSV = os.path.join(AUDIT, "blend_terms.csv")
# Atmosphere (intensity) term (user decision 28 Nov 2026, Entry 216): a star whose settled intensity-only
# shift (ck2004 intensities with LD 0.6 minus blackbody, both settled) exceeds 0.2 deg in i or 30 K in T2
# carries that shift as its own term, a range from zero (Audits/atm_terms.csv: star, i_deg, f, T2_K, source).
# So far only EF Cep. The other atmosphere-test stars stay evidence; the sample-wide question waits for the
# remaining three (January pass). Optional; a missing file means no atmosphere terms.
ATM_TERMS_CSV = os.path.join(AUDIT, "atm_terms.csv")
# Gaia anchor term (decision 6 R1, Entry 183). 04 puts Gaia MSC's teff_msc1 on PHOEBE's primary;
# MSC's primary is the brighter star in BP+RP (Creevey et al. 2023). Where T1 comes from MSC and the
# PHOEBE secondary is the brighter star at both 0.51 and 0.78 micron (Planck x (r2/r1)^2, a guide),
# the anchor may belong to the other star: one-sided term T1 0..+T1(1/(T2/T1) - 1), T2 0..+(T1 - T2)
# (full move, T2/T1 held), and i from a measured T1-moved fit where one exists (Audits/anchor_terms.csv;
# blank until measured). Bands that disagree: term applied, flagged "ambiguous".
ANCHOR_TERMS_CSV = os.path.join(AUDIT, "anchor_terms.csv")
GAIA_BANDS_UM = (0.51, 0.78)
# Radial-velocity q term for non-contact stars (decision 8 R1, Entry 183): where q is fitted but a
# double-lined orbit gives another value, the shift of a fit with q fixed at it (Audits/qrv_terms.csv).
QRV_TERMS_CSV = os.path.join(AUDIT, "qrv_terms.csv")
LD_I = "+0.8..+2.1"
# Per-star limb-darkening terms (user decision 23 Nov 2026, Entry 195): a star's own measured shift
# (another LD law against the production linear 0.6, both fits settled) replaces the sample-wide LD_I.
#
# LD-TERM RULE, fixed 24 Nov 2026 before any further LD fit (Entry 198; user decisions 24 Nov after the
# 14-star test of Entry 196). Applied to every star, as part of its assessment (Runs/tools/ld_pair.py):
#  1. Pair: the production law (linear 0.6) against quadratic LD (Claret 2017 by Teff), at the production
#     settings (geometry, q or free q, mesh, third light, gravity darkening, irradiation); both fits run
#     until SETTLED under rule 1b (chunks of 400, ceiling 2400).
#  2. Start: the star's own settled spot fit if it carries an own spot term (that fit is then the linear
#     member of the pair); else the production solution for both. An own spot fit not yet settled is
#     restarted to settled first.
#  3. Term: the shift of the quadratic fit from the linear one, a range from zero, whichever law fits
#     better (option 2, Entry 197): i, T2, f (contact), q % (non-contact with free q).
#  4. A star without a row keeps the sample-wide LD_I until measured; every finished star must have a
#     row at the production freeze.
#  5. Atmosphere (ck2004, Runs/atm_test/ATMOSPHERE_PLAN.md): the intensity-only shift (ck2004 intensities
#     with LD 0.6 minus blackbody) becomes its own term only if any of the ten stars exceeds 0.2 deg in i
#     or 30 K in T2; otherwise it is reported as a check. CORRECTION (Entries 212, 216): of the seven done,
#     six stay within 0.16 deg and 21 K, but EF Cep moves i by +0.76 deg (settled fits): it carries its own
#     term (ATM_TERMS_CSV above; user decision 28 Nov 2026).
LD_TERMS_CSV = os.path.join(AUDIT, "ld_terms.csv")
GD_KEY = ("star", "label", "geometry", "ld", "irrad", "l3", "spot", "free_q", "T1")
# Non-converged fits accepted in the slope, each named here, keyed by
# (star, label, beta1, chi2) as written in model_tests.csv (Entry 139, user decision
# 4 Nov). RZ Dra G1 (label GD, beta1 0.674, T1 8015): it stopped at the 500-model cap
# against the r2 = lobe boundary; a further 500 models moved chi2 only 89.996 -> 89.992
# and left T2 unchanged. Only that lower-chi2 row is used.
ACCEPT_STALLED = {("RZ Dra", "GD", "0.67409", "89.99152"): "RZ Dra G1"}


def ramp_frac(t):
    """The primary's position on the gravity-darkening ramp (0 convective, 1 radiative)."""
    from gravdark import BETA_CONVECTIVE, BETA_RADIATIVE, envelope_coeffs
    return (envelope_coeffs(t, "ramp")[0] - BETA_CONVECTIVE) / (BETA_RADIATIVE - BETA_CONVECTIVE)


def gd_sensitivity(path):
    """{star: (S, n_groups, n_groups_with_a_stalled_fit)}: dT2 per unit ramp fraction
    of the primary, from fits that differ only in the primary's beta (converged, or
    named in ACCEPT_STALLED; same star/label/geometry/LD/irradiation/l3/spot/
    q-freedom/T1)."""
    from gravdark import BETA_CONVECTIVE, BETA_RADIATIVE
    groups = {}
    try:
        rows = list(csv.DictReader(open(path, encoding="utf-8")))
    except OSError:
        return {}
    for r in rows:
        stalled = (r.get("star"), r.get("label"), r.get("beta1"), r.get("chi2")) in ACCEPT_STALLED
        if (r.get("converged") != "True" and not stalled) or r.get("geometry") == "contact":
            continue                      # contact stars do not use the ramp
        try:
            x = (float(r["beta1"]) - BETA_CONVECTIVE) / (BETA_RADIATIVE - BETA_CONVECTIVE)
            t2 = float(r["T2"])
        except (KeyError, ValueError):
            continue
        groups.setdefault(tuple(r.get(k, "") for k in GD_KEY), []).append((x, t2, stalled))
    per_star = {}
    for key, pts in groups.items():
        xs = np.array([p[0] for p in pts])
        if xs.max() - xs.min() < 0.2:
            continue
        slope = float(np.polyfit(xs, [p[1] for p in pts], 1)[0])
        per_star.setdefault(key[0], []).append((slope, any(p[2] for p in pts)))
    return {s: (float(np.median([v[0] for v in vs])), len(vs), sum(v[1] for v in vs))
            for s, vs in per_star.items()}


def file_sha(path):
    h = hashlib.sha256()
    try:
        with open(path, "rb") as fh:
            for block in iter(lambda: fh.read(1 << 20), b""):
                h.update(block)
    except OSError:
        return ""
    return h.hexdigest()[:12]


def results(path):
    out = {}
    for r in csv.DictReader(open(path, encoding="utf-8", errors="replace")):
        def num(x):
            try:
                return float(x)
            except (TypeError, ValueError):
                return math.nan
        out[r["Symbol"]] = (r["Value"], num(r["Value"]), num(r["Sigma_minus"]), num(r["Sigma_plus"]))
    return out


def band_ln_slope(T):
    """d ln S / dT for a blackbody integrated over 600-1000 nm (energy units)."""
    lam = np.linspace(600e-9, 1000e-9, 400)
    c2 = 1.4387769e-2

    def S(t):
        trap = getattr(np, "trapezoid", None) or np.trapz
        return trap(lam ** -5 / np.expm1(c2 / (lam * t)), lam)
    dT = 1.0
    return (np.log(S(T + dT)) - np.log(S(T - dT))) / (2 * dT)


def dT2_dT1(t1, t2):
    """Change of T2 per kelvin of T1 at a fixed band surface-brightness ratio."""
    return band_ln_slope(t1) / band_ln_slope(t2)


def planck_ratio(lam_um, t1, t2):
    """B_lambda(T1) / B_lambda(T2) at wavelength lam_um (micron)."""
    c2 = 14387.77                                          # h c / k in micron K
    return math.expm1(c2 / (lam_um * t2)) / math.expm1(c2 / (lam_um * t1))


def beta_factor(res):
    res = np.asarray(res, float)
    s1 = np.std(res, ddof=1)
    out = []
    for n in range(2, 16):
        m = len(res) // n
        if m < 5:
            break
        binned = res[: m * n].reshape(m, n).mean(axis=1)
        expect = s1 / math.sqrt(n) * math.sqrt(m / (m - 1))
        out.append(np.std(binned, ddof=1) / expect)
    return float(np.mean(out)) if out else math.nan


def _num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return math.nan


def l3_share(l3_frac, k):
    """Share of the mean model flux that l3_frac puts into the model in PHOEBE's
    dataset-scaled mode: l3_eff/(1-l3_eff) = k l3_frac/(1-l3_frac) (Entries 136-137)."""
    x = k * l3_frac / (1.0 - l3_frac)
    return x / (1.0 + x)


def table(path, key="star"):
    try:
        return {r[key]: r for r in csv.DictReader(open(path, encoding="utf-8"))}
    except OSError:
        return {}


COLS = ["star", "morphology", "chi2_red", "beta", "resid_rms", "floor_share",
     "T1_K", "sigma_T1", "T2_K", "T2_sig", "dT2_dT1_bb", "T2_sys_T1",
     "T2_sys_T1_lo", "T2_sys_T1_hi", "gd_x1", "gd_S_K", "gd_S_src",
     "T2_sys_gd_lo", "T2_sys_gd_hi",
     "T2_over_T1", "T2T1_sig", "incl", "incl_sig", "incl_sys_q", "q", "q_sig",
     "fillout", "fillout_sig", "fillout_sys_q", "oconnell_pct", "spot_i_deg",
     "spot_q_pct", "spot_f", "spot_T2_K", "ld_incl", "l3", "l3_frac", "l3_k", "l3_pct",
     "l3_pct_lo", "l3_pct_hi", "r2", "r2_lo", "r2_hi",
     "r1_lobe_med", "r1_lobe_p97", "flags", "spot_src", "blend_i_deg", "blend_f",
     "blend_T2_K", "blend_src", "T2_sys_q", "q_term_src", "anchor_L1L2_bp", "anchor_L1L2_rp",
     "anchor_T1_K", "anchor_T2_K", "anchor_i_deg", "anchor_src", "qrv_i_deg", "qrv_T2_K", "qrv_src",
     # added 23 Nov 2026 (Entry 195), at the end so the earlier columns keep their places
     "sigma_T1_lo", "sigma_T1_hi", "ld_f", "ld_T2_K", "ld_src",
     "lobe_filler", "r1", "r1_lo", "r1_hi", "r2_lobe_med", "r2_lobe_p97",
     # added 24 Nov 2026 (Entry 197): the LD term's q part for semi-detached stars
     "ld_q_pct",
     # added 26 Nov 2026 (Entry 203): signed q term per range end (Audits/q_systematics.csv)
     "incl_sys_q_lo", "incl_sys_q_hi", "fillout_sys_q_lo", "fillout_sys_q_hi", "T2_sys_q_lo", "T2_sys_q_hi",
     # added 28 Nov 2026 (Entry 216): own atmosphere (intensity) term (Audits/atm_terms.csv)
     "atm_i_deg", "atm_f", "atm_T2_K", "atm_src"]
QSIGNED = ("incl_sys_q_lo", "incl_sys_q_hi", "fillout_sys_q_lo", "fillout_sys_q_hi", "T2_sys_q_lo", "T2_sys_q_hi")


def code_hash():
    """Hash of this script's parsed code: comments and the module docstring do not count."""
    tree = ast.parse(open(os.path.abspath(__file__), encoding="utf-8").read())
    if ast.get_docstring(tree) is not None:
        tree.body = tree.body[1:]
    return hashlib.sha256(ast.dump(tree).encode()).hexdigest()[:12]


def load_tables():
    """The shared inputs of the budget."""
    t = dict(t1a=table(os.path.join(AUDIT, "t1_anchor.csv")),
             qsys=table(os.path.join(AUDIT, "q_systematics.csv")),
             spot_terms=table(SPOT_TERMS_CSV), blend_terms=table(BLEND_TERMS_CSV),
             anchor_terms=table(ANCHOR_TERMS_CSV), qrv_terms=table(QRV_TERMS_CSV),
             ld_terms=table(LD_TERMS_CSV), atm_terms=table(ATM_TERMS_CSV),
             oc=table(os.path.join(AUDIT, "oconnell.csv")),
             floor=table(os.path.join(AUDIT, "error_floor.csv")),
             l3k=table(os.path.join(AUDIT, "l3_scaling.csv")),
             gds=gd_sensitivity(os.path.join(AUDIT, "model_tests.csv")))
    s_all = [abs(v[0]) for v in t["gds"].values()]
    t["s_small"], t["s_large"] = (-min(s_all), -max(s_all)) if s_all else (math.nan, math.nan)
    return t


def input_parts(star, t, code):
    """(results, {input: value}) of a star with a current result, else (None, None). Only the
    fields the row uses are included, so an unrelated change in a table causes no work."""
    safe = star.replace(" ", "_")
    rp = os.path.join(CODE, "data", "results", f"results_{safe}.csv")
    if not os.path.exists(rp):
        return None, None
    r = results(rp)
    ib = file_sha(os.path.join(CODE, "data", "bundles", f"bundle_{safe}.phoebe"))
    if r.get("input_bundle_sha", ("",))[0] != ib:
        return None, None                              # not a result of the current bundle
    pick = lambda tab, *keys: [t[tab].get(star, {}).get(k, "") for k in keys]  # noqa: E731
    meas = t["gds"].get(star)
    contact = r.get("morphology", ("",))[0] == "contact"
    parts = {"result file": file_sha(rp), "input bundle": ib,
             "final bundle": file_sha(os.path.join(CODE, "data", "bundles", f"bundle_{safe}_final.phoebe")),
             "T1 uncertainty": pick("t1a", "sigma_T1", "sigma_T1_lo", "sigma_T1_hi"),
             "LD term": sorted(t["ld_terms"].get(star, {}).items()),
             "q term": pick("qsys", "incl_sys_q", "fillout_sys_q", "T2_sys_q", "q_term_src", *QSIGNED),
             "T1 source": pick("t1a", "T1_source"),
             "anchor term": sorted(t["anchor_terms"].get(star, {}).items()),
             "velocity q term": sorted(t["qrv_terms"].get(star, {}).items()),
             "O'Connell": pick("oc", "oconnell_pct"),
             "spot term": sorted(t["spot_terms"].get(star, {}).items()),
             "blend term": sorted(t["blend_terms"].get(star, {}).items()),
             "atmosphere term": sorted(t["atm_terms"].get(star, {}).items()),
             "third-light scaling": pick("l3k", "k_final", "k_input", "l3_frac_med"),
             "error floor": pick("floor", "frac_floor_dominated"),
             "gravity-darkening slope": "" if contact else repr(meas if meas else (t["s_small"], t["s_large"])),
             "code": code}
    return r, json.loads(json.dumps(parts))            # lists throughout, as read back from the file


def budget_row(star, r, phoebe, t):
    """One row of the table, computed from the star's results and final bundle."""
    safe = star.replace(" ", "_")
    t1a, qsys, spot_terms, blend_terms, oc, floor, l3k = (t[k] for k in (
        "t1a", "qsys", "spot_terms", "blend_terms", "oc", "floor", "l3k"))
    gds, s_small, s_large = t["gds"], t["s_small"], t["s_large"]
    morph = r.get("morphology", ("",))[0]
    g = lambda k, i=1: r.get(k, ("", math.nan, math.nan, math.nan))[i]
    row = {"star": star, "morphology": morph, "chi2_red": g("chi2_red"),
           "T1_K": g("T1_K"), "T2_K": g("T2_K"), "T2_sig": 0.5 * (g("T2_K", 2) + g("T2_K", 3)),
           "T2_over_T1": g("T2_over_T1"), "T2T1_sig": 0.5 * (g("T2_over_T1", 2) + g("T2_over_T1", 3)),
           "incl": g("incl_deg"), "incl_sig": 0.5 * (g("incl_deg", 2) + g("incl_deg", 3)),
           "q": g("q"), "q_sig": 0.5 * (g("q", 2) + g("q", 3)),
           "fillout": g("fillout_factor"), "fillout_sig": 0.5 * (g("fillout_factor", 2) + g("fillout_factor", 3)),
           "flags": r.get("flags", ("",))[0]}
    fb = os.path.join(CODE, "data", "bundles", f"bundle_{safe}_final.phoebe")
    b = phoebe.load(fb)
    obs = np.asarray(b.get_value("fluxes", dataset="lc01", context="dataset"), float)
    mod = np.asarray(b.get_value("fluxes", dataset="lc01", model="solution_model"), float)
    times = np.asarray(b.get_value("times", dataset="lc01", context="dataset"), float)
    order = np.argsort(times)
    resid = (obs - mod)[order]
    row["resid_rms"] = float(np.std(resid, ddof=1))
    row["beta"] = beta_factor(resid)
    # T1 term
    a = t1a.get(star, {})
    try:
        s_t1 = float(a.get("sigma_T1", "nan"))
    except ValueError:
        s_t1 = math.nan
    row["sigma_T1"] = s_t1
    # asymmetric sigma_T1 (Entry 187); a blank side falls back to sigma_T1
    s_lo, s_hi = _num(a.get("sigma_T1_lo")), _num(a.get("sigma_T1_hi"))
    s_lo = s_lo if math.isfinite(s_lo) else s_t1
    s_hi = s_hi if math.isfinite(s_hi) else s_t1
    row["sigma_T1_lo"], row["sigma_T1_hi"] = s_lo, s_hi
    row["dT2_dT1_bb"] = dT2_dT1(row["T1_K"], row["T2_K"])
    row["T2_sys_T1"] = row["dT2_dT1_bb"] * s_t1
    # gravity darkening (Entry 135)
    t1v = row["T1_K"]
    row.update(gd_x1="", gd_S_K="", gd_S_src="", T2_sys_gd_lo="", T2_sys_gd_hi="")
    row["T2_sys_T1_lo"] = -row["dT2_dT1_bb"] * s_lo
    row["T2_sys_T1_hi"] = row["dT2_dT1_bb"] * s_hi
    if morph != "contact" and math.isfinite(t1v):
        x0 = ramp_frac(t1v)
        meas = gds.get(star)
        s_t1term, s_gd = (meas[0], meas[0]) if meas else (s_small, s_large)
        row["gd_x1"] = x0
        row["gd_S_K"] = meas[0] if meas else f"{s_small:.0f}..{s_large:.0f}"
        row["gd_S_src"] = (f"measured ({meas[1]}" + (f"; {meas[2]} with a stalled fit" if meas[2] else "")
                           + ")") if meas else "borrowed"
        if math.isfinite(s_t1):
            lo = -row["dT2_dT1_bb"] * s_lo + s_t1term * (ramp_frac(t1v - s_lo) - x0)
            hi = row["dT2_dT1_bb"] * s_hi + s_t1term * (ramp_frac(t1v + s_hi) - x0)
            row["T2_sys_T1_lo"], row["T2_sys_T1_hi"] = min(lo, hi), max(lo, hi)
        x_s8000 = 1.0 if t1v >= 8000.0 else 0.0
        x_s6600 = 1.0 if t1v > 6600.0 else 0.0
        ends = [s_gd * (x_s8000 - x0), s_gd * (x_s6600 - x0)]
        row["T2_sys_gd_lo"], row["T2_sys_gd_hi"] = min(ends + [0.0]) + 0.0, max(ends + [0.0]) + 0.0   # no -0
    # q term (contact)
    qs = qsys.get(star, {})
    row["incl_sys_q"] = qs.get("incl_sys_q", "") if morph == "contact" else ""
    row["fillout_sys_q"] = qs.get("fillout_sys_q", "") if morph == "contact" else ""
    row["T2_sys_q"] = qs.get("T2_sys_q", "") if morph == "contact" else ""
    row["q_term_src"] = qs.get("q_term_src", "") if morph == "contact" else ""
    for k in QSIGNED:                                  # signed q term per range end (Entry 203)
        row[k] = qs.get(k, "") if morph == "contact" else ""
    # Gaia anchor term (decision 6 R1)
    row.update(anchor_L1L2_bp="", anchor_L1L2_rp="", anchor_T1_K="", anchor_T2_K="", anchor_i_deg="",
               anchor_src="")
    src = str(a.get("T1_source", ""))
    if src.startswith("MSC") or src.startswith("own MSC"):
        try:
            r1 = float(b.get_value("requiv", component="primary", context="component"))
            r2 = float(b.get_value("requiv", component="secondary", context="component"))
            ratios = [(r1 / r2) ** 2 * planck_ratio(lam, row["T1_K"], row["T2_K"]) for lam in GAIA_BANDS_UM]
        except Exception as exc:
            ratios = []
            row["anchor_src"] = f"radii unavailable ({type(exc).__name__})"
        if ratios:
            row["anchor_L1L2_bp"], row["anchor_L1L2_rp"] = ratios
            n_sec = sum(x < 1.0 for x in ratios)
            if n_sec:
                t1v, t2v = row["T1_K"], row["T2_K"]
                row["anchor_T1_K"] = f"0..+{t1v * (t1v / t2v - 1.0):.0f}"
                row["anchor_T2_K"] = f"0..+{t1v - t2v:.0f}"
                at = t["anchor_terms"].get(star, {})
                row["anchor_i_deg"] = f"0..{at['i_deg']}" if at.get("i_deg") else ""
                row["anchor_src"] = ("PHOEBE secondary brighter in Gaia BP and RP" if n_sec == 2 else
                                     "ambiguous: the bands disagree") + (
                    "; i measured (anchor_terms.csv)" if at.get("i_deg") else "; i not measured yet")
    # radial-velocity q term (decision 8 R1)
    qv = t["qrv_terms"].get(star, {})
    row["qrv_i_deg"], row["qrv_T2_K"] = qv.get("i_deg", ""), qv.get("T2_K", "")
    row["qrv_src"] = (f"q {qv.get('q_rv')} (velocities) against {qv.get('q_production')}: " + qv.get("source", "")) if qv else ""
    # spot term
    try:
        ocp = float(oc.get(star, {}).get("oconnell_pct", "nan"))
    except ValueError:
        ocp = math.nan
    row["oconnell_pct"] = ocp
    spot = math.isfinite(ocp) and abs(ocp) >= 1.0
    own = spot_terms.get(star)
    for k, v in SPOT.items():
        if k == "T2_K" and morph == "detached":
            v = SPOT_T2_DETACHED
        row[f"spot_{k}"] = own.get(k, "") if own else (v if spot else "")
    row["spot_src"] = (own.get("source", "own fits") if own else ("sample-wide" if spot else ""))
    bl = blend_terms.get(star, {})
    for k in ("i_deg", "f", "T2_K"):
        row[f"blend_{k}"] = bl.get(k, "")
    row["blend_src"] = bl.get("source", "")
    at = t["atm_terms"].get(star, {})
    for k in ("i_deg", "f", "T2_K"):
        row[f"atm_{k}"] = at.get(k, "")
    row["atm_src"] = at.get("source", "")
    ldo = t["ld_terms"].get(star)
    row["ld_incl"] = ldo.get("i_deg", "") if ldo else LD_I
    row["ld_f"], row["ld_T2_K"] = (ldo.get("f", ""), ldo.get("T2_K", "")) if ldo else ("", "")
    row["ld_q_pct"] = ldo.get("q_pct", "") if ldo else ""
    row["ld_src"] = ldo.get("source", "own fits") if ldo else ""
    fl = row["flags"]
    row.update(l3="none", l3_frac=math.nan, l3_k=math.nan, l3_pct=math.nan,
               l3_pct_lo=math.nan, l3_pct_hi=math.nan)
    ks = l3k.get(star, {})
    k_fin, k_in = _num(ks.get("k_final")), _num(ks.get("k_input"))
    if "third_light_fitted" in fl:
        med = g("l3_frac")
        lo, hi = med - g("l3_frac", 2), med + g("l3_frac", 3)
        row["l3_frac"] = med
        if math.isfinite(k_fin) and abs(_num(ks.get("l3_frac_med")) - med) < 1e-6:
            row.update(l3_k=k_fin, l3_pct=100 * l3_share(med, k_fin),
                       l3_pct_lo=100 * l3_share(lo, k_fin), l3_pct_hi=100 * l3_share(hi, k_fin))
            row["l3"] = f"fitted {row['l3_pct']:.1f} % [{row['l3_pct_lo']:.1f}, {row['l3_pct_hi']:.1f}]"
        else:
            row["l3"] = f"fitted l3_frac {med:.4f} (no current k: run Audits/audit_l3_scaling.py)"
    elif "third_light_fixed" in fl:
        try:
            v = float(b.get_value("l3_frac", dataset="lc01", context="dataset"))
        except Exception:
            v = math.nan
        k = k_fin if math.isfinite(k_fin) else k_in
        row["l3_frac"] = v
        if math.isfinite(v) and math.isfinite(k):
            row.update(l3_k=k, l3_pct=100 * l3_share(v, k))
            row["l3"] = f"fixed {row['l3_pct']:.1f} %"
        else:
            row["l3"] = f"fixed l3_frac {v:.5f} (no k: run Audits/audit_l3_scaling.py)"
    row["floor_share"] = floor.get(star, {}).get("frac_floor_dominated", "")
    # derived geometry for semi-detached stars
    row.update(r2=math.nan, r2_lo=math.nan, r2_hi=math.nan, r1_lobe_med=math.nan,
               r1_lobe_p97=math.nan, lobe_filler="", r1=math.nan, r1_lo=math.nan, r1_hi=math.nan,
               r2_lobe_med=math.nan, r2_lobe_p97=math.nan)
    filler = None
    if morph == "semidetached":
        from earlywarn import semidetached_filler
        filler = semidetached_filler(b) or "secondary"
        row["lobe_filler"] = filler
    if morph == "semidetached" and filler == "primary":
        # the primary is held at its lobe (Entry 186): the secondary's radius is the fitted one
        ch = np.asarray(b.get_value("samples", solution="best_solution"), float)
        tw = [str(t) for t in b.get_value("fitted_twigs", solution="best_solution")]
        x = ch[BURN:].reshape(-1, ch.shape[-1])
        iq = next(i for i, t in enumerate(tw) if t.startswith("q@"))
        ir = next(i for i, t in enumerate(tw) if t.startswith("requiv@secondary"))
        rng = np.random.default_rng(1)
        idx = rng.choice(len(x), size=min(N_DRAWS, len(x)), replace=False)
        sma = float(b.get_value("sma@binary@component"))
        r1s, fr = [], []
        for k in idx:
            b.set_value("q@binary@component", float(x[k, iq]))
            b.set_value("requiv@secondary@component", float(x[k, ir]))
            b.run_delayed_constraints()
            r1s.append(float(b.get_value("requiv@primary@component")) / sma)
            fr.append(float(x[k, ir]) / float(b.get_value("requiv_max@secondary@component")))
        p = np.percentile(r1s, [16, 50, 84])
        row.update(r1=p[1], r1_lo=p[1] - p[0], r1_hi=p[2] - p[1],
                   r2_lobe_med=float(np.median(fr)), r2_lobe_p97=float(np.mean(np.asarray(fr) > 0.97)),
                   r1_results=g("r1_frac"))
    elif morph == "semidetached":
        ch = np.asarray(b.get_value("samples", solution="best_solution"), float)
        tw = [str(t) for t in b.get_value("fitted_twigs", solution="best_solution")]
        x = ch[BURN:].reshape(-1, ch.shape[-1])
        iq = next(i for i, t in enumerate(tw) if t.startswith("q@"))
        ir = next(i for i, t in enumerate(tw) if t.startswith("requiv@primary"))
        rng = np.random.default_rng(1)
        idx = rng.choice(len(x), size=min(N_DRAWS, len(x)), replace=False)
        sma = float(b.get_value("sma@binary@component"))
        r2s, fr = [], []
        for k in idx:
            b.set_value("q@binary@component", float(x[k, iq]))
            b.set_value("requiv@primary@component", float(x[k, ir]))
            b.run_delayed_constraints()
            r2s.append(float(b.get_value("requiv@secondary@component")) / sma)
            fr.append(float(x[k, ir]) / float(b.get_value("requiv_max@primary@component")))
        p = np.percentile(r2s, [16, 50, 84])
        row.update(r2=p[1], r2_lo=p[1] - p[0], r2_hi=p[2] - p[1],
                   r1_lobe_med=float(np.median(fr)), r1_lobe_p97=float(np.mean(np.asarray(fr) > 0.97)),
                   r2_results=g("r2_frac"))
    print(f"{star:9s} {morph[:4]} chi2r {row['chi2_red']:.2f} beta {row['beta']:.2f} "
          f"T2 {row['T2_K']:.0f} +-{row['T2_sig']:.0f} (stat) +-{row['T2_sys_T1']:.0f} (T1: "
          f"{s_t1:.0f} K x {row['dT2_dT1_bb']:.2f}; with gd {row['T2_sys_T1_lo']:+.0f}/{row['T2_sys_T1_hi']:+.0f})"
          + (f"  gd-choice {row['T2_sys_gd_lo']:+.0f}/{row['T2_sys_gd_hi']:+.0f} (x1 {row['gd_x1']:.2f}, S {row['gd_S_K'] if isinstance(row['gd_S_K'], str) else format(row['gd_S_K'], '.0f')}"
             f"{' ' + row['gd_S_src'] if row['gd_S_src'] else ''})" if row["gd_x1"] != "" else "  gd-choice - (contact)")
          + f"  i {row['incl']:.2f} +-{row['incl_sig']:.2f} "
          f"q-sys {row['incl_sys_q'] or '-'}  spot {'own' if own else ('yes' if spot else 'no')} ({ocp:+.2f} %)  l3 {row['l3']}"
          + (f"  r1 (at its lobe) {row['r1']:.4f} +{row['r1_hi']:.4f}/-{row['r1_lo']:.4f} (results "
             f"{row['r1_results']:.4f})  r2/lobe {row['r2_lobe_med']:.3f} P(>0.97) {row['r2_lobe_p97']:.2f}"
             if filler == "primary" else
             f"  r2 {row['r2']:.4f} +{row['r2_hi']:.4f}/-{row['r2_lo']:.4f} (results {row['r2_results']:.4f})"
             f"  r1/lobe {row['r1_lobe_med']:.3f} P(>0.97) {row['r1_lobe_p97']:.2f}"
             if morph == "semidetached" else "")
          + (f"  sigma_T1 -{s_lo:.0f}/+{s_hi:.0f}" if s_lo != s_hi else "")
          + (f"  LD own (i {row['ld_incl']}, T2 {row['ld_T2_K'] or '-'})" if ldo else ""))
    return row


def formatted(row):
    return {k: (f"{v:.6g}" if isinstance(v, float) and math.isfinite(v) else
                ("" if isinstance(v, float) else v)) for k, v in row.items()}


def save(rows, record, order):
    """Replace the table and the record atomically; rows in queue order."""
    tmp = OUT + ".tmp"
    with open(tmp, "w", newline="", encoding="utf-8") as h:
        w = csv.DictWriter(h, fieldnames=COLS, extrasaction="ignore")
        w.writeheader()
        for star in sorted(rows, key=lambda s: order.get(s, len(order))):
            w.writerow(rows[star])
    tmp2 = INPUTS + ".tmp"
    with open(tmp2, "w", encoding="utf-8") as h:
        json.dump(record, h, indent=0, sort_keys=True)
    os.replace(tmp, OUT)
    os.replace(tmp2, INPUTS)


def main() -> int:
    ap = argparse.ArgumentParser(description="Error budget of the finished stars (incremental).")
    ap.add_argument("catalogue", nargs="?", help="compute only these stars (default: the whole queue)")
    ap.add_argument("--star", action="append", default=[], help="force this star (repeatable)")
    ap.add_argument("--all", action="store_true", help="recompute every finished star")
    ap.add_argument("--check", action="store_true", help="report what would be recomputed; write nothing")
    a = ap.parse_args()
    logging.disable(logging.WARNING)
    names = lambda p: [r["name"] for r in csv.DictReader(open(p, encoding="utf-8"))]  # noqa: E731
    queue = names(os.path.join(CODE, "Targets", "phaseF_queue.csv"))
    wanted = names(a.catalogue) if a.catalogue else queue
    t = load_tables()
    print("gravity-darkening sensitivity S (K per unit ramp fraction), measured: "
          + ", ".join(f"{k} {v[0]:.0f} ({v[1]} group{'s' if v[1] > 1 else ''}"
                      f"{f', {v[2]} with a stalled fit' if v[2] else ''})" for k, v in sorted(t["gds"].items())))
    rows = table(OUT)
    try:
        record = json.load(open(INPUTS, encoding="utf-8"))
    except (OSError, ValueError):
        record = {}
    code = code_hash()
    order = {s: i for i, s in enumerate(queue + [w for w in wanted if w not in queue])}
    todo, removed, outside = [], [], []
    for star in list(order) + [s for s in rows if s not in order]:
        r, parts = input_parts(star, t, code)
        if r is None:
            if star in rows:
                removed.append(star)
            if star in a.star:
                print(f"{star}: no current result, cannot be computed")
            continue
        old = record.get(star)
        if star not in rows:
            why = ["new"]
        elif old is None:
            why = ["no record"]
        else:
            why = [k for k in parts if parts[k] != old.get(k)]
        if a.all or star in a.star:
            why = why or ["forced"]
        if not why:
            continue
        if star in wanted or star in a.star or a.all:
            todo.append((star, r, parts, why))
        else:
            outside.append((star, why))
    for star in removed:
        print(f"{star}: result no longer current, row removed")
    for star, why in outside:
        print(f"{star}: STALE, not in this catalogue, row kept ({', '.join(why)})")
    for star, _r, _p, why in todo:
        print(f"{star}: to compute ({', '.join(why)})")
    kept = len(rows) - len(removed) - sum(1 for x in todo if x[0] in rows)
    print(f"{len(todo)} to compute, {kept} kept, {len(removed)} removed")
    if a.check:
        return 0
    for star in removed:
        rows.pop(star, None)
        record.pop(star, None)
    if not todo:
        if removed:
            save(rows, record, order)
        print("table:", OUT)
        return 0
    import phoebe
    for star, r, parts, _why in todo:
        rows[star] = formatted(budget_row(star, r, phoebe, t))
        record[star] = parts
        save(rows, record, order)
    print("table:", OUT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
