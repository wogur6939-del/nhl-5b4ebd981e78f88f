"""자가 발전: 실전 성적으로 시장별 패턴을 스스로 교체한다 (현재 패턴 vs 후보 패턴).
predict_job 이 후보 패턴 전부의 확률을 경기마다 pred_log.json / pred_log_full.json 에 남기고, 끝난 경기의 결과와 맞춰 본다.

교체 규칙 (모두 만족해야 한다. 후보가 여러 개라 '뽑기 운'이 섞이므로 t 기준을 일반적인 2 보다 엄격하게 잡았다)
 - 현재 패턴과 후보가 함께 예측한, 결과가 나온 경기가 MIN_N(200) 이상
 - 후보의 평균 로그손실이 현재 패턴보다 MIN_GAIN(0.003) 이상 낮음
 - 경기별 차이의 평균 / 표준오차(t값) 가 MIN_T(2.5) 이상
 - 같은 (모델, 시장)은 COOLDOWN_DAYS(14)일에 한 번만 교체하고, 교체 뒤에는 '교체 이후 경기'만으로 다시 비교한다
교체하면 data/model_cfg.json 의 해당 칸을 바꾸고 data/evolution.json 의 기록(log)에 이유와 숫자를 남긴다.
data/model_cfg.json 의 "auto_switch": false 로 두면 교체하지 않고 '교체 가능'이라고만 표시한다.
교체 대상은 후보 하나(로지스틱 시드 하나 / LightGBM 시드 하나 / 튜닝 LightGBM) 이다. 지표는 빼거나 더하지 않는다."""
import datetime as dt
import numpy as np
import common as C

MIN_N = 200
MIN_GAIN = 0.003
MIN_T = 2.5
COOLDOWN_DAYS = 14
KEEP_LOG = 50
MK_KO = {"2way": "승패", "3way": "정규시간", "team25": "팀득점 2.5", "team35": "팀득점 3.5", "dog15": "약팀 +1.5"}
VAR_KO = {"early": "라인업 확정 전", "full": "라인업 확정 후"}


def members(c):
    """현재 패턴(c)이 평균 내는 후보 이름들 (predict_job.chosen_members 와 같다)"""
    if c["kind"] == "lgbm_tuned":
        return ["lgbm_tuned"]
    pre = "logit_s" if c["kind"] == "logit" else "lgbm_s"
    return [pre + s for s in c["seeds"]]


def cfg_of(cand):
    """후보 이름 -> model_cfg 칸"""
    if cand == "lgbm_tuned":
        return {"kind": "lgbm_tuned"}
    kind, seed = cand.rsplit("_s", 1)
    return {"kind": "logit" if kind == "logit" else "lgbm_default", "seeds": [seed]}


def describe(cands):
    names = []
    for n in cands:
        if n == "lgbm_tuned":
            names.append("튜닝 LightGBM")
        else:
            kind, seed = n.rsplit("_s", 1)
            names.append(("로지스틱" if kind == "logit" else "LightGBM") + " 시드 " + seed)
    if len(names) > 1 and all(x.startswith("로지스틱") for x in names):
        return "로지스틱 시드 " + "·".join(x.rsplit(" ", 1)[1] for x in names) + " 평균"
    if len(names) > 1 and all(x.startswith("LightGBM") for x in names):
        return "LightGBM 시드 " + "·".join(x.rsplit(" ", 1)[1] for x in names) + " 평균"
    return " + ".join(names)


def _outcome(mk, side, r, goals_ex_so):
    hg, ag = goals_ex_so(r)
    if mk == "2way":
        return float(r["winner"] == r["home"])
    if mk == "3way":
        return 0 if r["gf"] > r["ga"] else (1 if r["gf"] == r["ga"] else 2)
    if mk in ("team25", "team35"):
        line = 2.5 if mk == "team25" else 3.5
        return float((hg if side == "home" else ag) > line)
    return float(((ag - hg) < 2) if side == "weak_home" else ((hg - ag) < 2))


def _loss(mk, y, pr):
    pr = np.array(pr, float)
    if mk == "3way":
        pr = np.clip(pr, 1e-6, 1)
        return float(-np.log(pr[int(y)] / pr.sum()))
    q = float(np.clip(pr[0], 1e-6, 1 - 1e-6))
    return float(-(y * np.log(q) + (1 - y) * np.log(1 - q)))


def collect(log, res, goals_ex_so):
    """{(모델, 시장): {후보: {(경기, 쪽): 확률}}} 와 {(경기, 쪽, 시장): 정답}, {경기: 날짜} (결과가 나온 경기만)"""
    probs, truth, day = {}, {}, {}
    for gid, e in log.items():
        r = res.get(int(gid))
        if not r:
            continue
        day[gid] = r["day"]
        for x in e["c"]:
            mk, side = x["mk"], x["side"]
            probs.setdefault((x["var"], mk), {}).setdefault(x["cand"], {})[(gid, side)] = x["p"]
            if (gid, side, mk) not in truth:
                truth[(gid, side, mk)] = _outcome(mk, side, r, goals_ex_so)
    return probs, truth, day


def compare(var, mk, champ, per, truth, day, since=None):
    """현재 패턴(champ 후보 목록)과 각 후보의 경기별 로그손실 차이(현재 - 후보, 양수면 후보가 좋음)"""
    if not all(m in per for m in champ):
        return None, {}
    units = set(per[champ[0]])
    for m in champ[1:]:
        units &= set(per[m])
    cl = {}
    for u in units:
        if since and day[u[0]] < since:
            continue
        p = np.mean([np.array(per[m][u], float) for m in champ], axis=0)
        cl[u] = _loss(mk, truth[(u[0], u[1], mk)], p)
    out = {}
    for cand, d in per.items():
        if cand in champ:
            continue
        g = {}
        for u, lc in cl.items():
            if u in d:
                g.setdefault(u[0], []).append(lc - _loss(mk, truth[(u[0], u[1], mk)], d[u]))
        if not g:
            continue
        x = np.array([np.mean(v) for v in g.values()])             # 경기 단위(팀 득점 시장은 홈·원정 두 줄을 한 경기로 묶는다)
        n = len(x)
        se = float(x.std(ddof=1) / np.sqrt(n)) if n > 1 else float("inf")
        out[cand] = {"n": n, "gain": float(x.mean()), "t": float(x.mean() / se) if se > 0 else 0.0}
    n_champ = len({u[0] for u in cl})
    return n_champ, out


def run(res, goals_ex_so, now=None, write=True, log=print):
    """pred_log 로 시장별 비교를 하고 조건이 맞으면 model_cfg 를 바꾼다. 반환: evolution.json 내용"""
    now = now or dt.datetime.now(C.UTC)
    cfg = C.read_json("model_cfg.json") or {}
    lg = C.read_json("pred_log.json") or {}
    for gid, e in (C.read_json("pred_log_full.json") or {}).items():
        lg[gid] = {"c": list((lg.get(gid) or {}).get("c", [])) + e["c"]}
    probs, truth, day = collect(lg, res, goals_ex_so)
    old = C.read_json("evolution.json") or {}
    hist = list(old.get("log") or [])
    auto = bool(cfg.get("auto_switch", True))
    rows = {}
    changed = False
    for var in ("early", "full"):
        for mk in MK_KO:
            c = (cfg.get(var) or {}).get(mk)
            per = probs.get((var, mk))
            if not c or not per:
                continue
            champ = members(c)
            last = next((h for h in reversed(hist) if h["var"] == var and h["mk"] == mk), None)
            since = last["day"] if last else None
            n_champ, res_c = compare(var, mk, champ, per, truth, day, since)
            row = {"var": var, "mk": mk, "champion": describe(champ), "n": n_champ or 0, "need": MIN_N}
            if res_c:
                best = max(res_c.items(), key=lambda kv: kv[1]["gain"])
                row["best"] = {"cand": describe([best[0]]), "gain": round(best[1]["gain"], 4), "t": round(best[1]["t"], 2), "n": best[1]["n"]}
            ok = [(k, v) for k, v in res_c.items() if v["n"] >= MIN_N and v["gain"] >= MIN_GAIN and v["t"] >= MIN_T]
            cool = last is not None and (now - C.parse_utc(last["at"])).days < COOLDOWN_DAYS
            if (n_champ or 0) < MIN_N:
                row["state"] = "wait"                                  # 아직 경기가 모자란다
            elif not ok:
                row["state"] = "keep"                                  # 현재 패턴 유지
            elif cool or not auto:
                row["state"] = "ready"                                 # 교체 조건은 맞지만 쿨다운 중이거나 자동 교체가 꺼져 있다
            else:
                cand, v = max(ok, key=lambda kv: kv[1]["gain"])
                new = cfg_of(cand)
                cfg[var][mk] = new
                changed = True
                hist.append({"at": now.astimezone(C.UTC).isoformat(timespec="seconds"), "day": now.astimezone(C.UTC).date().isoformat(),
                             "var": var, "mk": mk, "from": describe(champ), "to": describe([cand]),
                             "gain": round(v["gain"], 4), "t": round(v["t"], 2), "n": v["n"]})
                row["state"] = "switched"
                row["champion"] = describe([cand])
                log("자가 교체: %s/%s %s -> %s (이득 %.4f, t %.2f, %d경기)" % (var, mk, describe(champ), describe([cand]), v["gain"], v["t"], v["n"]))
            rows["%s/%s" % (var, mk)] = row
    out = {"generated_at": now.astimezone(C.KST).isoformat(timespec="seconds"), "auto_switch": auto,
           "rules": {"min_n": MIN_N, "min_gain": MIN_GAIN, "min_t": MIN_T, "cooldown_days": COOLDOWN_DAYS},
           "markets": rows, "log": hist[-KEEP_LOG:]}
    if write:
        if changed:
            C.write_json_safe("model_cfg.json", cfg)
        C.write_json_safe("evolution.json", out)
    return out
