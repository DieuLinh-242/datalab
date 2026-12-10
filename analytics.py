import concurrent.futures
import json
import math
import sys
import threading


def mean(vals):
    return sum(vals) / len(vals)


def sd(vals):
    if len(vals) < 2:
        return None
    m = mean(vals)
    return math.sqrt(sum((v - m) ** 2 for v in vals) / (len(vals) - 1))


def cor(a, b):
    ma = mean(a)
    mb = mean(b)
    s = 0.0
    x = 0.0
    y = 0.0
    for va, vb in zip(a, b):
        da = va - ma
        db = vb - mb
        s += da * db
        x += da * da
        y += db * db
    denom = math.sqrt(x * y)
    return s / denom if denom > 0 else 0.0


def ranks(vals):
    indexed = sorted((v, i) for i, v in enumerate(vals))
    out = [0.0] * len(vals)
    i = 0
    while i < len(indexed):
        j = i
        while j + 1 < len(indexed) and indexed[j + 1][0] == indexed[i][0]:
            j += 1
        avg_rank = (i + j) / 2.0 + 1.0
        for t in range(i, j + 1):
            out[indexed[t][1]] = avg_rank
        i = j + 1
    return out


def _betacf(x, a, b):
    tiny = 1e-30
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < tiny:
        d = tiny
    d = 1.0 / d
    h = d
    for m in range(1, 200):
        m2 = 2 * m
        u = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + u * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + u / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        h *= d * c
        u = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + u * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + u / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        q = d * c
        h *= q
        if abs(q - 1.0) < 1e-9:
            break
    return h


def betainc(x, a, b):
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log(1.0 - x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(x, a, b) / a
    return 1.0 - bt * _betacf(1.0 - x, b, a) / b


def p_value(r, n):
    if n <= 2:
        return 1.0
    if abs(r) >= 1.0:
        return 0.0
    df = n - 2
    t = r * math.sqrt(df / (1.0 - r * r))
    return betainc(df / (df + t * t), df / 2.0, 0.5)


def ols(X, y):
    n = len(y)
    if n == 0 or not X or len(X) != n:
        raise ValueError("Invalid X/y dimensions")
    k = len(X[0]) + 1
    if n <= k:
        raise ValueError("Not enough observations for OLS")

    A = [[0.0] * (k + 1) for _ in range(k)]
    for row, target in zip(X, y):
        v = [1.0, *row]
        for i in range(k):
            vi = v[i]
            ai = A[i]
            for j in range(k):
                ai[j] += vi * v[j]
            ai[k] += vi * target

    for i in range(k):
        p = max(range(i, k), key=lambda r: abs(A[r][i]))
        A[i], A[p] = A[p], A[i]
        piv = A[i][i]
        if abs(piv) < 1e-12:
            raise ValueError("Singular matrix in OLS")
        for r in range(k):
            if r != i:
                f = A[r][i] / piv
                for j in range(i, k + 1):
                    A[r][j] -= f * A[i][j]

    w = [A[i][k] / A[i][i] for i in range(k)]
    pred = [w[0] + sum(w[j + 1] * row[j] for j in range(len(row))) for row in X]
    ym = mean(y)
    sse = sum((yv - pv) ** 2 for yv, pv in zip(y, pred))
    sst = sum((yv - ym) ** 2 for yv in y)
    r2 = 1.0 - sse / sst if sst > 0 else 0.0
    adj = 1.0 - (1.0 - r2) * (n - 1) / (n - k)
    rmse = math.sqrt(sse / n)
    mae = sum(abs(yv - pv) for yv, pv in zip(y, pred)) / n
    return {
        "w": w,
        "pred": pred,
        "r2": r2,
        "adj": adj,
        "rmse": rmse,
        "mae": mae,
    }


def analyze_tab3(payload, pool):
    age = [float(v) for v in payload["age"]]
    bmi = [float(v) for v in payload["bmi"]]
    chol = [float(v) for v in payload["chol"]]

    x1 = [[v] for v in age]
    x2 = [[v] for v in bmi]
    x3 = [[a, b] for a, b in zip(age, bmi)]

    f1 = pool.submit(ols, x1, chol)
    f2 = pool.submit(ols, x2, chol)
    f3 = pool.submit(ols, x3, chol)
    series = [age, bmi, chol]
    f_cor = pool.submit(lambda: [[cor(a, b) for b in series] for a in series])

    return {
        "engine": "python",
        "m1": f1.result(),
        "m2": f2.result(),
        "m3": f3.result(),
        "corr": f_cor.result(),
    }


def analyze_tab4(payload, pool):
    years = [int(v) for v in payload["years"]]
    gdp = [float(v) for v in payload["gdp"]]
    inf = [float(v) for v in payload["inf"]]
    n = len(years)

    f_ols = pool.submit(ols, [[v] for v in inf], gdp)
    f_rp = pool.submit(cor, inf, gdp)
    f_rs = pool.submit(lambda: cor(ranks(inf), ranks(gdp)))

    no_spike_idx = [i for i, y in enumerate(years) if y not in (2008, 2011)]
    f_rn = pool.submit(
        cor,
        [inf[i] for i in no_spike_idx],
        [gdp[i] for i in no_spike_idx],
    )
    f_rl = pool.submit(cor, inf[:-1], gdp[1:])
    f_rl2 = pool.submit(cor, gdp[:-1], inf[1:])

    rp = f_rp.result()
    rs = f_rs.result()
    rn = f_rn.result()
    rl = f_rl.result()
    rl2 = f_rl2.result()

    tests = [
        ["Pearson, cùng năm", rp, n, p_value(rp, n)],
        ["Spearman (xếp hạng)", rs, n, p_value(rs, n)],
        ["Pearson, bỏ 2008 và 2011", rn, n - 2, p_value(rn, n - 2)],
        ["Lạm phát (t−1) → GDP (t)", rl, n - 1, p_value(rl, n - 1)],
        ["GDP (t−1) → lạm phát (t)", rl2, n - 1, p_value(rl2, n - 1)],
    ]

    return {
        "engine": "python",
        "o": f_ols.result(),
        "rp": rp,
        "rs": rs,
        "rn": rn,
        "rl": rl,
        "rl2": rl2,
        "tests": tests,
    }


def analyze_tab2(payload, pool):
    sessions = payload["sessions"]
    if not sessions:
        raise ValueError("Empty sessions")
    pk = payload.get("priceKey", "c")
    if pk not in ("o", "h", "l", "c", "m"):
        pk = "c"

    pr = [float(s[pk]) for s in sessions]
    rets = [
        float(s["chg"])
        for s in sessions
        if s.get("chg") is not None and math.isfinite(float(s["chg"]))
    ]
    rgs = [float(s["rg"]) for s in sessions]

    f_pmean = pool.submit(mean, pr)
    f_psd = pool.submit(sd, pr)
    f_rmean = pool.submit(lambda: mean(rets) if rets else None)
    f_rsd = pool.submit(lambda: sd(rets) if len(rets) > 1 else None)
    f_rgmean = pool.submit(mean, rgs)

    o0 = float(sessions[0]["o"])
    cn = float(sessions[-1]["c"])
    up = sum(1 for s in sessions if float(s["c"]) > float(s["o"]))
    dn = sum(1 for s in sessions if float(s["c"]) < float(s["o"]))

    return {
        "engine": "python",
        "count": len(sessions),
        "openStart": o0,
        "closeEnd": cn,
        "highMax": max(float(s["h"]) for s in sessions),
        "lowMin": min(float(s["l"]) for s in sessions),
        "priceMean": f_pmean.result(),
        "priceSd": f_psd.result(),
        "periodReturnPct": (cn / o0 - 1.0) * 100.0 if o0 != 0 else None,
        "retMean": f_rmean.result(),
        "retSd": f_rsd.result(),
        "upCount": up,
        "downCount": dn,
        "rangeMean": f_rgmean.result(),
    }


def dispatch(req, pool):
    task = req.get("task", "ols")
    if task == "ols":
        res = ols(req["X"], req["y"])
        res["engine"] = "python"
        return res
    if task == "tab2":
        return analyze_tab2(req, pool)
    if task == "tab3":
        return analyze_tab3(req, pool)
    if task == "tab4":
        return analyze_tab4(req, pool)
    raise ValueError(f"Unknown task: {task}")


def run_worker():
    write_lock = threading.Lock()
    with (
        concurrent.futures.ThreadPoolExecutor(max_workers=4) as req_pool,
        concurrent.futures.ThreadPoolExecutor(max_workers=6) as calc_pool,
    ):
        def handle_line(raw):
            req_id = None
            try:
                req = json.loads(raw)
                req_id = req.get("id")
                result = dispatch(req, calc_pool)
                out = {"id": req_id, "ok": True, "result": result}
            except Exception as exc:
                out = {"id": req_id, "ok": False, "error": str(exc)}
            payload = json.dumps(out, allow_nan=False) + "\n"
            with write_lock:
                sys.stdout.write(payload)
                sys.stdout.flush()

        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            req_pool.submit(handle_line, line)


def main():
    if "--worker" in sys.argv:
        run_worker()
        return

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        if not sys.stdin.isatty():
            raw = sys.stdin.read().strip()
            if raw:
                req = json.loads(raw)
                print(json.dumps(dispatch(req, pool), allow_nan=False))
                return

        # Chạy thử độc lập với dữ liệu mẫu Tab 3 khi gọi trực tiếp: python3 analytics.py
        sample_age = [46, 20, 52, 30, 57, 25, 28, 36, 22, 43, 57, 33, 22, 63, 40, 48, 28, 49]
        sample_bmi = [25.4, 20.6, 26.2, 22.6, 25.4, 23.1, 22.7, 24.9, 19.8, 25.3, 23.2, 21.8, 20.9, 26.7, 26.4, 21.2, 21.2, 22.8]
        sample_chol = [3.5, 1.9, 4.0, 2.6, 4.5, 3.0, 2.9, 3.8, 2.1, 3.8, 4.1, 3.0, 2.5, 4.6, 3.2, 4.2, 2.3, 4.0]
        demo = analyze_tab3({"age": sample_age, "bmi": sample_bmi, "chol": sample_chol}, pool)
        print(json.dumps(demo, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
