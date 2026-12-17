"""design.R: DE cases (registerCase) and transcript-level designs (makeDesign)."""

import numpy as np
import pandas as pd

from . import _rbase as rb
from ._rbase import stop
from ._rstats import sample_int
from .simAbundance import _drawLFC

_cases = {}


def _stopifnot(*checks):
    for ok, expr in checks:
        if not ok: raise ValueError(f"{expr} is not TRUE")


def registerCase(name, eligible, effect, isoform=None, size=None, centre=False):
    """Register a differential case.

    The design of makeDesign() draws genes for each case of a registry. Four cases are built in
    ("DTE", "DTU", "DTUswap", "DTEDTU"); registerCase() adds custom ones, which then work anywhere a
    built-in does.

    Parameters
    ----------
    name
        Case name (a single string, not "Null"). Use it in the de argument of makeDesign() and
        simTPM(). Registering an existing name replaces it.
    eligible
        Function function(B) of a gene's baseline vector B (its transcripts) returning True if the
        gene can take the case.
    effect
        Function function(B, lfc, a) returning the gene's abundances in the changed group, given the
        log2 effect lfc and the index a of the isoform the case acts on (NA for a whole-gene case).
    isoform
        None for a whole-gene case, or a function function(B) returning the indices of the isoforms
        to act on (one or more; stored in a design as their TranscriptIDs joined by ";").
    size
        None (the log2 effect is drawn from the lfc and dist of the spec), or a function function(B,
        a) returning the log2 effect implied by the isoforms a, for a case whose size is fixed by
        the baseline (as "DTUswap").
    centre
        True for an expression case, whose effect(B, lfc, a) / B is a factor per transcript:
        simTPM() centres each transcript's log2 effects on the midpoint of their range across the
        groups (as "DTE" and "DTEDTU"). False (the default) for a usage case: the effect acts on the
        gene's reference-group abundances (as "DTU" and "DTUswap").

    Returns
    -------
    registerCase() returns the name, invisibly. caseNames() returns a character vector of the
    registered case names.

    See Also
    --------
    makeDesign(), simTPM()

    Notes
    -----
    Text of the R help page. In Python, arguments and list elements have "_" for R's "."; R's x$y is
    x.y (or x["y"]) for lists and x["y"] for data frames, which keep R's column names; NULL, TRUE
    and FALSE are None, True and False; matrices with row and column names are pandas DataFrames.
    """
    _stopifnot((isinstance(name, str), "is.character(name)"), (True, "length(name) == 1L"), (name != "Null", "name != \"Null\""), (callable(eligible), "is.function(eligible)"), (callable(effect), "is.function(effect)"),
               (isoform is None or callable(isoform), "is.null(isoform) || is.function(isoform)"), (size is None or callable(size), "is.null(size) || is.function(size)"), (centre is True or centre is False, "isTRUE(centre) || isFALSE(centre)"))
    _cases[name] = dict(eligible=eligible, effect=effect, isoform=isoform, size=size, centre=centre)
    return name


def caseNames():
    """Register a differential case.

    The design of makeDesign() draws genes for each case of a registry. Four cases are built in
    ("DTE", "DTU", "DTUswap", "DTEDTU"); registerCase() adds custom ones, which then work anywhere a
    built-in does.

    Parameters
    ----------
    name
        Case name (a single string, not "Null"). Use it in the de argument of makeDesign() and
        simTPM(). Registering an existing name replaces it.
    eligible
        Function function(B) of a gene's baseline vector B (its transcripts) returning True if the
        gene can take the case.
    effect
        Function function(B, lfc, a) returning the gene's abundances in the changed group, given the
        log2 effect lfc and the index a of the isoform the case acts on (NA for a whole-gene case).
    isoform
        None for a whole-gene case, or a function function(B) returning the indices of the isoforms
        to act on (one or more; stored in a design as their TranscriptIDs joined by ";").
    size
        None (the log2 effect is drawn from the lfc and dist of the spec), or a function function(B,
        a) returning the log2 effect implied by the isoforms a, for a case whose size is fixed by
        the baseline (as "DTUswap").
    centre
        True for an expression case, whose effect(B, lfc, a) / B is a factor per transcript:
        simTPM() centres each transcript's log2 effects on the midpoint of their range across the
        groups (as "DTE" and "DTEDTU"). False (the default) for a usage case: the effect acts on the
        gene's reference-group abundances (as "DTU" and "DTUswap").

    Returns
    -------
    registerCase() returns the name, invisibly. caseNames() returns a character vector of the
    registered case names.

    See Also
    --------
    makeDesign(), simTPM()

    Notes
    -----
    Text of the R help page. In Python, arguments and list elements have "_" for R's "."; R's x$y is
    x.y (or x["y"]) for lists and x["y"] for data frames, which keep R's column names; NULL, TRUE
    and FALSE are None, True and False; matrices with row and column names are pandas DataFrames.
    """
    return rb.sortStrings(_cases)


def _getCase(name):
    if name not in _cases:
        raise stop("unknown DE case: ", name)
    return _cases[name]


def _registerBuiltins():
    def twoExpressed(B): return np.sum(B > 0) >= 2
    def pickExpressed(B):
        i = np.flatnonzero(B > 0) + 1
        return i[sample_int(i.size, 1) - 1]

    registerCase("DTE", eligible=lambda B: rb.sum(B) > 0, effect=lambda B, lfc, a: B * rb.rpow(2, lfc), centre=True)

    def dtu(B, lfc, a):
        if rb.length(a) != 1: raise stop("'DTU' needs one isoform")
        u = B / rb.sum(B)
        ua = u[a - 1] * rb.rpow(2, lfc) / (1 - u[a - 1] + u[a - 1] * rb.rpow(2, lfc))
        v = u * (1 - ua) / (1 - u[a - 1])
        v[a - 1] = ua
        return rb.sum(B) * v
    registerCase("DTU", eligible=twoExpressed, isoform=pickExpressed, effect=dtu)

    def swapEligible(B):
        top = np.sort(B[B > 0])[::-1]
        return top.size >= 2 and top[0] > top[1]
    def swapSize(B, a):
        if rb.length(a) != 2: raise stop("'DTUswap' needs two isoforms")
        a = np.asarray(a).reshape(-1)
        return rb.log2(B[a[1] - 1] / B[a[0] - 1])
    def swapEffect(B, lfc, a):
        B = np.array(B, dtype=float)
        a = np.asarray(a).reshape(-1)
        B[a - 1] = B[a[::-1] - 1]
        return B
    registerCase("DTUswap", eligible=swapEligible, isoform=lambda B: np.argsort(-np.asarray(B), kind="stable")[:2] + 1, size=swapSize, effect=swapEffect)

    def dtedtu(B, lfc, a):
        if rb.length(a) != 1: raise stop("'DTEDTU' needs one isoform")
        B = np.array(B, dtype=float)
        B[a - 1] = B[a - 1] * rb.rpow(2, lfc)
        return B
    registerCase("DTEDTU", eligible=twoExpressed, isoform=pickExpressed, effect=dtedtu, centre=True)
    return None


def _checkSpec(de):
    if isinstance(de, dict) and not de: return {}
    if not isinstance(de, dict) or any(not isinstance(k, str) or k == "" for k in de):
        raise stop("de must be a named list of cases, e.g. list(DTE = list(prop = 0.05, lfc = 1))")
    de = dict(de)
    for cs in de:
        _getCase(cs)
        sp = {**dict(prop=None, lfc=1, dist="null"), **dict(de[cs])}
        sp = {k: v for k, v in sp.items() if v is not None or k not in de[cs]}
        prop = sp.get("prop")
        if not rb.isNumeric(prop) or rb.length(prop) != 1 or not np.isfinite(rb.num(prop)) or rb.num(prop) < 0 or rb.num(prop) > 1:
            raise stop("de$", cs, "$prop must be a single number in [0, 1]")
        if not rb.isNumeric(sp.get("lfc")) or rb.length(sp["lfc"]) != 1 or not np.isfinite(rb.num(sp["lfc"])) or rb.num(sp["lfc"]) <= 0:
            raise stop("de$", cs, "$lfc must be a single positive number")
        if not isinstance(sp.get("dist"), str) or sp["dist"] not in ("null", "uniform", "normal"):
            raise stop("de$", cs, "$dist must be one of \"null\", \"uniform\" or \"normal\"")
        de[cs] = sp
    return de


def _strsplit(x, sep):
    parts = x.split(sep)
    if parts and parts[-1] == "": parts.pop()
    return parts


def _geneRows(b):
    genes = [x for x in rb.unique(b["GeneID"]) if not pd.isna(x)]
    g = b["GeneID"].to_numpy(dtype=object)
    rows = {gene: [] for gene in genes}
    for r, x in enumerate(g):
        if not pd.isna(x): rows[x].append(r + 1)
    return {gene: np.array(v, dtype=np.int64) for gene, v in rows.items()}


def _emptyDesign():
    return pd.DataFrame({"GeneID": pd.Series([], dtype=object), "level": pd.Series([], dtype=object), "case": pd.Series([], dtype=object), "lfc": pd.Series([], dtype=float), "isoform": pd.Series([], dtype=object)})


_DEFAULT_DE = dict(DTE=dict(prop=0.05), DTU=dict(prop=0.025), DTUswap=dict(prop=0.025), DTEDTU=dict(prop=0.05))


def makeDesign(baseline, group, de=_DEFAULT_DE):
    r"""Draw the differential design of a simulation.

    Chooses which genes change in each non-reference group, and how. The levels are drawn
    independently, as simAbundance does, so a gene can be DTE in one group and unchanged in another.
    Within a level, the cases are filled in the order of names(de): round(prop * E) genes, with E
    the number of genes eligible for the case, are drawn from the eligible genes not yet used in
    that level. Asking for more genes than are left is an error. A usage case (DTU, DTUswap) acts on
    the reference after the centring of the expression effects of the gene in the other levels (see
    simTPM); a row that would change nothing there (for example a DTUswap of two isoforms made
    equal) gets another gene, drawn from the eligible genes not yet used in that level. A design
    without such rows is unchanged by this step.

    Parameters
    ----------
    baseline
        Baseline data frame (TranscriptID, GeneID, Baseline), as for simTPM().
    group
        Factor (or vector) of sample groups; the first level is the reference.
    de
        A list with one element per case, each a list with prop proportion of the genes eligible for
        the case that take it, in [0, 1]; lfc size of the log2 effect (default 1); dist distribution
        of the effect (default "null"): "null" \pmlfc with equal probability, "uniform" U(-lfc,
        lfc), "normal" N(0, \mathrm{sd} = \mathrm{lfc}). list() gives an empty design.

    Returns
    -------
    A data frame with one row per differential gene and non-reference level: GeneID, level, case,
    lfc, and isoform (the TranscriptIDs the case acts on, joined by ";"; NA for DTE).

    Details
    -------
    With B_t the baseline of the transcripts of a gene and l the log2 effect, the built-in cases are
    (caseNames() lists them)

    DTE
              every isoform is multiplied by 2^l: the gene changes, the isoform usage does not. Eligible: an expressed gene.

    DTU
              for a random expressed isoform a with usage u_a, the odds of the usage are multiplied by 2^l, u_a' = u_a 2^l / (1 - u_a + u_a 2^l), and the other isoforms are rescaled to share 1 - u_a': the usage changes, the gene total does not. Eligible: at least two expressed isoforms.

    DTUswap
              the two most abundant isoforms a and b swap their abundances: the usage changes, the gene total does not. The effect is not drawn; lfc is the implied \log_2(B_b / B_a), the change of a (lfc and dist of the spec are ignored), and isoform is "<a>;<b>". Eligible: the two most abundant isoforms are expressed and differ. In the default de, DTU and DTUswap share the DTU proportion (0.025 each).

    DTEDTU
              a random expressed isoform a is multiplied by 2^l: both the gene total and the usage change. Eligible: at least two expressed isoforms.

    Further cases can be added with registerCase().

    See Also
    --------
    simTPM(), registerCase()

    Notes
    -----
    Text of the R help page. In Python, arguments and list elements have "_" for R's "."; R's x$y is
    x.y (or x["y"]) for lists and x["y"] for data frames, which keep R's column names; NULL, TRUE
    and FALSE are None, True and False; matrices with row and column names are pandas DataFrames.
    """
    from .simulate import _checkBaseline
    b = _checkBaseline(baseline)
    if rb.isNA(group).any(): raise stop("group must not contain NA")
    group = rb.asFactor(group)
    de = _checkSpec(de)
    rows = _geneRows(b)
    genes = list(rows)
    B = b["Baseline"].to_numpy(dtype=float)
    elig = {cs: np.array([rb.isTRUE(_getCase(cs)["eligible"](B[i - 1])) for i in rows.values()], dtype=bool) for cs in de}

    out = [_emptyDesign()]
    tx = b["TranscriptID"].to_numpy(dtype=object)
    for lev in rb.levels(group)[1:]:
        free = np.ones(len(genes), dtype=bool)
        for cs in de:
            sp = de[cs]
            n = int(round(rb.num(sp["prop"]) * int(elig[cs].sum())))
            cand = np.flatnonzero(elig[cs] & free) + 1
            if n > cand.size:
                raise stop("level '", lev, "': ", n, " '", cs, "' genes are needed but only ", cand.size, " eligible genes are left")
            if n == 0: continue
            pick = cand[sample_int(cand.size, n) - 1]
            free[pick - 1] = False
            cs_fun = _getCase(cs)
            iso = np.full(n, None, dtype=object)
            if cs_fun["isoform"] is not None:
                a = [cs_fun["isoform"](B[rows[genes[g - 1]] - 1]) for g in pick]
                iso = np.array([";".join(tx[rows[genes[pick[j] - 1]] - 1][np.asarray(a[j]).reshape(-1) - 1]) for j in range(n)], dtype=object)
            lfc = _drawLFC(n, rb.num(sp["lfc"]), sp["dist"]) if cs_fun["size"] is None else np.array([cs_fun["size"](B[rows[genes[pick[j] - 1]] - 1], a[j]) for j in range(n)], dtype=float)
            out.append(pd.DataFrame({"GeneID": np.array([genes[g - 1] for g in pick], dtype=object), "level": lev, "case": cs, "lfc": np.asarray(lfc, dtype=float), "isoform": iso}))
    d = pd.concat(out, ignore_index=True)
    d["lfc"] = d["lfc"].astype(float)
    return _redrawNull(b, group, d, rows, elig)


def _redrawNull(b, group, d, rows, elig):
    genes = list(rows)
    B = b["Baseline"].to_numpy(dtype=float)
    tx = b["TranscriptID"].to_numpy(dtype=object)
    d = d.copy()
    ref = None
    for r in range(len(d)):
        cs = _getCase(d["case"][r])
        if cs["centre"] is True: continue
        if ref is None: ref = _centredLevels(b, group, d, rows)[:, 0]
        tried = []
        while True:
            i = rows[d["GeneID"][r]]
            a = _isoIndex(tx[i - 1], d["isoform"][r])
            lfc = d["lfc"][r] if cs["size"] is None else cs["size"](ref[i - 1], a)
            if not np.all(np.asarray(cs["effect"](ref[i - 1], lfc, a)) == ref[i - 1]): break
            tried.append(d["GeneID"][r])
            used = set(d["GeneID"][d["level"] == d["level"][r]]) | set(tried)
            cand = np.flatnonzero(elig[d["case"][r]] & np.array([g not in used for g in genes], dtype=bool)) + 1
            if not cand.size:
                raise stop("level '", d["level"][r], "': no eligible gene is left for '", d["case"][r], "' that changes against the reference level after the centring of the expression effects")
            g = int(cand[sample_int(cand.size, 1) - 1][0])
            d.at[r, "GeneID"] = genes[g - 1]
            j = rows[genes[g - 1]]
            if cs["isoform"] is not None:
                a = cs["isoform"](B[j - 1])
                d.at[r, "isoform"] = ";".join(tx[j - 1][np.asarray(a).reshape(-1) - 1])
            if cs["size"] is not None: d.at[r, "lfc"] = float(cs["size"](B[j - 1], a))
    return d


def _checkDesign(d, b, group, rows):
    d = pd.DataFrame(d).copy()
    need = ["GeneID", "level", "case", "lfc"]
    if not all(c in d.columns for c in need):
        raise stop("a design must have columns ", ", ".join(need), " (and isoform)")
    if "isoform" not in d.columns: d["isoform"] = None
    d = d[need + ["isoform"]].reset_index(drop=True)
    for v in ["GeneID", "case", "isoform"]:
        if isinstance(d[v].dtype, pd.CategoricalDtype):
            d[v] = [None if pd.isna(x) else x for x in d[v].astype(object)]
    d["level"] = [rb.asCharacter(x) for x in d["level"]]
    if any(x not in rb.levels(group)[1:] for x in d["level"]):
        raise stop("design levels must be non-reference levels of group: ", ", ".join(rb.levels(group)[1:]))
    if any(x not in rows for x in d["GeneID"]): raise stop("design genes must be genes of the baseline")
    if d[["GeneID", "level"]].duplicated().any():
        raise stop("a gene can have at most one design row per level")
    lfc = d["lfc"].astype(object) if isinstance(d["lfc"].dtype, pd.CategoricalDtype) else d["lfc"]
    d["lfc"] = pd.to_numeric(lfc, errors="coerce").astype(float)
    B = b["Baseline"].to_numpy(dtype=float)
    tx = b["TranscriptID"].to_numpy(dtype=object)
    cases = {cs: _getCase(cs) for cs in rb.unique(d["case"])}
    for r in range(len(d)):
        cs = cases[d["case"][r]]
        i = rows[d["GeneID"][r]]
        if not rb.isTRUE(cs["eligible"](B[i - 1])):
            raise stop("gene ", d["GeneID"][r], " is not eligible for '", d["case"][r], "'")
        if cs["isoform"] is not None:
            iso = d["isoform"][r]
            a = rb.match(_strsplit(iso, ";") if isinstance(iso, str) else [None], tx[i - 1])
            if not a.size or (a == 0).any() or np.unique(a).size != a.size or np.any(B[i - 1][a - 1] <= 0):
                raise stop("'", d["case"][r], "' of gene ", d["GeneID"][r], " needs distinct expressed isoforms of the gene")
            if cs["size"] is not None: d.loc[r, "lfc"] = cs["size"](B[i - 1], a)
    if np.any(~np.isfinite(d["lfc"].to_numpy(dtype=float))): raise stop("design lfc must be finite numbers")
    return d.reset_index(drop=True)


def _isoIndex(tx_i, isoform):
    if not isinstance(isoform, str): return None
    a = rb.match(_strsplit(isoform, ";"), tx_i)
    return int(a[0]) if a.size == 1 else a


def _centredLevels(b, group, d, rows):
    B = b["Baseline"].to_numpy(dtype=float)
    tx = b["TranscriptID"].to_numpy(dtype=object)
    L = len(group.categories)
    m = np.repeat(B.reshape(-1, 1), L, axis=1)
    lev = rb.match(d["level"], rb.levels(group))
    for r in range(len(d)):
        cs = _getCase(d["case"][r])
        if cs["centre"] is not True: continue
        i = rows[d["GeneID"][r]]
        m[i - 1, lev[r] - 1] = cs["effect"](B[i - 1], d["lfc"][r], _isoIndex(tx[i - 1], d["isoform"][r]))
    x = B > 0
    E = rb.log2(m[x, :] / B[x].reshape(-1, 1))
    m[x, :] = B[x].reshape(-1, 1) * rb.rpow(2, E - ((E.max(axis=1) + E.min(axis=1)) / 2).reshape(-1, 1))
    return m


def _applyDesign(b, group, d, rows):
    tx = b["TranscriptID"].to_numpy(dtype=object)
    d = d.copy()
    gi = [rows[g] for g in d["GeneID"]]
    lev = rb.match(d["level"], rb.levels(group))
    cases = {cs: _getCase(cs) for cs in rb.unique(d["case"])}
    iso = [_isoIndex(tx[gi[r] - 1], d["isoform"][r]) for r in range(len(d))]
    centre = np.array([cases[cs]["centre"] is True for cs in d["case"]], dtype=bool)
    m = _centredLevels(b, group, d, rows)
    for r in np.flatnonzero(~centre):
        i = gi[r]
        cs = cases[d["case"][r]]
        if cs["size"] is not None: d.loc[r, "lfc"] = cs["size"](m[i - 1, 0], iso[r])
        m[i - 1, lev[r] - 1] = cs["effect"](m[i - 1, 0], d["lfc"][r], iso[r])
    for r in range(len(d)):
        i = gi[r]
        if np.all(m[i - 1, lev[r] - 1] == m[i - 1, 0]):
            raise stop("the '", d["case"][r], "' of gene ", d["GeneID"][r], " in level ", d["level"][r], " changes nothing against the reference level", "" if centre[r] else " after the centring of the gene's expression effects")
    return dict(m=m, design=d)
