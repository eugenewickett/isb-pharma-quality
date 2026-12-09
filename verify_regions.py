import numpy as np

# ---------- inputs: one dict per panel of nov2026_regions.pdf (H = 1 throughout)
PANELS = {
    "a_generic":     dict(b=0.8, cS=0.05, L=0.8, KR=1.4, KS=1.4, rhoR=1.0, rhoS=1.0,  thR_max=0.30, thS_max=0.06),
    "b_paracetamol": dict(b=0.8, cS=0.05, L=0.8, KR=3.0, KS=3.0, rhoR=0.8, rhoS=0.85, thR_max=0.16, thS_max=0.08),
    "c_cough_syrup": dict(b=0.8, cS=0.20, L=0.8, KR=3.0, KS=3.0, rhoR=0.2, rhoS=0.85, thR_max=1.00, thS_max=0.12),
}

def pricing(a1, a2, b):
    """Pricing equilibrium for net intercepts (a1, a2). Returns margins m, quantities q, gross profits P."""
    if a1 < a2:                                  # relabel so the first argument is the stronger supplier
        m, q, P = pricing(a2, a1, b)
        return m[::-1], q[::-1], P[::-1]
    beta = 2 - b**2
    if a1 <= 0:                                  # (N) no trade
        return (0.0, 0.0), (0.0, 0.0), (0.0, 0.0)
    if a2 <= b*a1/2:                             # (M) monopoly
        return (a1/2, 0.0), (a1/4, 0.0), (a1**2/8, 0.0)
    if a2 <= b*a1/beta:                          # (X) limit pricing, weaker supplier prices at cost
        m1 = a1 - a2/b; q1 = a2/(2*b)
        return (m1, 0.0), (q1, 0.0), (m1*q1, 0.0)
    N1, N2 = beta*a1 - b*a2, beta*a2 - b*a1      # (D) dual sourcing
    m = (N1/(4 - b**2), N2/(4 - b**2))
    q = (N1/(2*(1 - b**2)*(4 - b**2)), N2/(2*(1 - b**2)*(4 - b**2)))
    return m, q, (m[0]*q[0], m[1]*q[1])

def Pi(a, a_rival, b):
    return pricing(a, a_rival, b)[2][0]

def model(thR, p):
    """Thresholds and on-path prices at retailer inspection probability thR."""
    b, cS, L = p["b"], p["cS"], p["L"]
    piR = thR * p["rhoR"] * p["KR"]
    aH, aL = 1 - cS, 1 - piR*(1 - L)
    TL = (Pi(aL, aL, b) - Pi(aH, aL, b)) / (1 - L)     # LL iff piS <= TL
    TH = (Pi(aL, aH, b) - Pi(aH, aH, b)) / (1 - L)     # HH iff piS >= TH ; LH iff TL <= piS <= TH
    s = p["rhoS"] * p["KS"]                            # piS = thS * rhoS * KS
    mLL, qLL, _ = pricing(aL, aL, b)
    mHH, qHH, _ = pricing(aH, aH, b)
    mLH, qLH, _ = pricing(aL, aH, b)                   # index 0 = low-quality supplier, 1 = high-quality
    return dict(thR=thR, piR=piR, aL=aL, aH=aH, TL=TL, TH=TH,
                thS_LL=max(TL, 0)/s, thS_HH=max(TH, 0)/s,          # the two curves in the plot
                w_LL=mLL[0], q_LL=qLL[0],                           # wholesale price w = margin + unit cost
                w_HH=cS + mHH[0], q_HH=qHH[0],
                w_L_in_LH=mLH[0], w_H_in_LH=cS + mLH[1], q_L_in_LH=qLH[0], q_H_in_LH=qLH[1])

def region(thR, thS, p):
    r = model(thR, p); piS = thS * p["rhoS"] * p["KS"]
    return "LL" if piS < r["TL"] else ("HH" if piS > r["TH"] else "LH")

if __name__ == "__main__":
    np.set_printoptions(precision=5, suppress=True)
    for name, p in PANELS.items():
        print(f"\n# {name}: {p}")
        print("# thR, thS_LL (lower curve), thS_HH (upper curve), w_LL, w_HH, w_L_in_LH, w_H_in_LH, q_L_in_LH, q_H_in_LH")
        rows = [model(t, p) for t in np.linspace(0, p["thR_max"], 6)]
        print(np.array([[r[k] for k in ("thR","thS_LL","thS_HH","w_LL","w_HH","w_L_in_LH","w_H_in_LH","q_L_in_LH","q_H_in_LH")] for r in rows]))
    print("\nregion at current policy (0.06, 0.06):", {n: region(0.06, 0.06, p) for n, p in PANELS.items() if n != "a_generic"})
