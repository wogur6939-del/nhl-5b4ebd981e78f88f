"""선수 기록에 '최근 경기일수록 큰 비중'을 주는 방식 비교 실험 (한 번 돌려 보는 용도: 예측과 페이지에는 쓰이지 않는다)
 feats : 2021-01-13 부터 어제까지 모든 경기의 라인업 지표를 방식별로 계산 -> data/decay_lu.csv.gz   (표준 라이브러리만)
 eval  : 학습 표의 라인업 지표를 방식별 값으로 바꿔서, 2025-26(2025)·2026-27(2026) 시즌을 '그 이전 시즌만'으로 학습한 모델로 예측해 점수를 비교 -> data/decay_eval.json

방식 이름: none = 지금 방식(감쇠 없음, 2021년부터 단순 누적) / hN = 선수가 N경기 뛰면 옛 기록 비중이 절반이 되는 감쇠
지표 계산식은 lineup_live.lu_feats 그대로(보정값 +4/+1/+20, 경기수 +10)이고, 경기수·포인트·골·슈팅 누적에만 감쇠를 곱한다."""
import os, sys, json, time, gzip, csv, datetime as dt
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import common as C, lineup_live as L

HALF = [None, 20, 40, 80, 160, 320]
ORDER = ["table", "none", "h20", "h40", "h80", "h160", "h320"]
OUT_LU = "decay_lu.csv.gz"
OUT_EV = "decay_eval.json"


def vname(h):
    return "none" if h is None else "h%d" % h


# ---------------------------------------------------------------- 1) 방식별 라인업 지표 계산
def feats(log=print):
    now = dt.datetime.now(C.UTC)
    end = dt.date.fromisoformat(C.hockey_day(now)) - dt.timedelta(days=1)
    start = dt.date.fromisoformat(L.FIRST_DAY)
    days = L.sched_days(C.get_json, start, end)
    order = sorted(days)
    hists = {vname(h): {"lam": 1.0 if h is None else 0.5 ** (1.0 / h), "p": {}} for h in HALF}
    rows, n_games, stopped, through = [], 0, None, None
    i = 0
    while i < len(order) and not stopped:
        chunk = order[i:i + 7]
        ids = [g["id"] for d in chunk for g in days[d] if g["state"] in L.DONE]
        boxes = L.fetch_boxes(C.get_json, ids)
        for d in chunk:
            gs = days[d]
            if any(g["state"] in L.BLOCK for g in gs):
                stopped = "%s 에 아직 안 끝난 경기" % d; break
            parsed = []
            for g in gs:
                if g["state"] not in L.DONE:
                    continue
                r = boxes.get(g["id"])
                if r is None or isinstance(r, Exception):
                    stopped = "%s 박스스코어 실패 %s" % (d, g["id"]); break
                parsed.append(r)
            if stopped:
                break
            for nm, hv in hists.items():
                for b in parsed:                                   # 그 날 이전 기록으로 먼저 계산
                    f = {s: L.lu_feats(hv["p"], [(p[0], p[1]) for p in b["players"][s]]) for s in ("home", "away")}
                    rows.append([b["id"], nm] + [round(f["home"][k], 7) for k in L.FEATS] + [round(f["away"][k], 7) for k in L.FEATS])
                lam = hv["lam"]
                for b in parsed:                                   # 그 다음 기록을 갱신 (옛 기록에 lam 을 곱하고 새 경기를 더한다)
                    for s in ("home", "away"):
                        for pid, pos, pts, gl, sg in b["players"][s]:
                            e = hv["p"].setdefault(str(pid), [0.0, 0.0, 0.0, 0.0, ""])
                            e[0] = e[0] * lam + 1; e[1] = e[1] * lam + pts; e[2] = e[2] * lam + gl; e[3] = e[3] * lam + sg
                            if pos:
                                e[4] = pos
            n_games += len(parsed); through = d
        i += 7
        log("%s 까지 %d경기" % (through, n_games))
    path = os.path.join(C.DATA, OUT_LU)
    with gzip.open(path, "wt", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["game_id", "variant"] + ["h_" + k for k in L.FEATS] + ["a_" + k for k in L.FEATS])
        w.writerows(rows)
    log("저장 %s: %d행, 경기 %d, 마지막 %s, 멈춘 이유 %s" % (OUT_LU, len(rows), n_games, through, stopped))
    return {"n_games": n_games, "through": through, "stopped": stopped}


# ---------------------------------------------------------------- 2) 점수 비교
def _metrics(mk, y, p, np, M):
    if mk == "2way":
        conf, ok = np.abs(p - 0.5), ((p > 0.5) == y)
    elif mk == "3way":
        conf, ok = p.max(1), (p.argmax(1) == y)
    else:
        conf, ok = p, (y == 1)
    k = max(1, int(round(0.2 * len(y))))
    idx = np.argsort(-conf)[:k]
    return {"ll": round(M.logloss(y, p), 5), "acc": round(M.hit(y, p), 4), "top20": round(float(ok[idx].mean()), 4), "n": int(len(y)), "k": k}


def evaluate(seasons=(2025, 2026), log=print):
    import numpy as np, pandas as pd
    import predict_job as J, model_core as M
    t0 = J.load_table()
    fv = pd.read_csv(os.path.join(C.DATA, OUT_LU))
    pats = C.read_json("patterns.json"); cfg = C.read_json("model_cfg.json")["full"]
    names = [v for v in ORDER if v == "table" or v in set(fv["variant"])]
    res = {"at": dt.datetime.now(C.UTC).isoformat(timespec="seconds"), "seasons": list(seasons), "table_games": int(len(t0)),
           "variants": {}, "check": {}}
    # 같은 계산(none)이 표와 같은 값인가
    sub = fv[fv["variant"] == "none"].drop_duplicates("game_id").set_index("game_id")
    res["check"]["games_in_lu"] = int(len(sub))
    both = t0[t0["game_id"].isin(sub.index)]
    for ft in L.FEATS[:2] + L.FEATS[3:4]:
        col = "h_" + ft
        d = (both[col].to_numpy(float) - sub.loc[both["game_id"], col].to_numpy(float))
        d = d[~np.isnan(d)]
        res["check"][col] = {"n": int(len(d)), "max": round(float(np.abs(d).max()), 6) if len(d) else None,
                             "exact_share": round(float((np.abs(d) < 1e-5).mean()), 4) if len(d) else None}
    for v in names:
        t = t0.copy()
        if v != "table":
            sub = fv[fv["variant"] == v].drop_duplicates("game_id").set_index("game_id")
            for ft in L.FEATS:
                for s in ("h_", "a_"):
                    m = t["game_id"].map(sub[s + ft])
                    t[s + ft] = m.where(m.notna(), t[s + ft])        # 계산하지 못한 경기는 표 값을 그대로 둔다
                t["d_" + ft] = t["h_" + ft] - t["a_" + ft]
        out = {}
        for cs in seasons:
            te = t[(t["season"] == cs)].dropna(subset=["home_goals", "away_goals"]).reset_index(drop=True)
            if len(te) < 50:
                continue
            for mk in J.MARKETS:
                P = pats["full/" + mk]; c = cfg[mk]
                cands = J.pattern_list(P, c); mem = J.chosen_members(c)
                ps, meta = J.fit_pred(cands, list(cands), mk, t, te, season_cut=cs, strict=False)
                y = M.make_y(te, mk)
                ok = ~np.isnan(y)
                p_ch = np.mean([ps[n] for n in mem], axis=0)
                r = {"chosen": _metrics(mk, y[ok], p_ch[ok], np, M)}
                lls = [M.logloss(y[ok], p[ok]) for p in ps.values()]
                accs = [M.hit(y[ok], p[ok]) for p in ps.values()]
                r["cands"] = {"n": len(ps), "ll": round(float(np.mean(lls)), 5), "acc": round(float(np.mean(accs)), 4)}
                out["%s/%d" % (mk, cs)] = r
        res["variants"][v] = out
        log("%s 완료" % v)
    # 요약: 표(table) 대비 로그손실 차이 평균 (음수 = 더 좋음)
    base = res["variants"].get("table", {})
    summ = {}
    for v, out in res["variants"].items():
        ch, cd, ac, tp = [], [], [], []
        for k, r in out.items():
            if k in base:
                ch.append(r["chosen"]["ll"] - base[k]["chosen"]["ll"]); cd.append(r["cands"]["ll"] - base[k]["cands"]["ll"])
                ac.append(r["cands"]["acc"] - base[k]["cands"]["acc"]); tp.append(r["chosen"]["top20"] - base[k]["chosen"]["top20"])
        if ch:
            summ[v] = {"d_ll_chosen": round(float(np.mean(ch)), 5), "d_ll_cands": round(float(np.mean(cd)), 5),
                       "d_acc_cands": round(float(np.mean(ac)), 4), "d_top20_chosen": round(float(np.mean(tp)), 4)}
    res["summary"] = summ
    C.write_json_safe(OUT_EV, res)
    log(json.dumps(summ, ensure_ascii=False))
    return res


def main(argv):
    mode = argv[1] if len(argv) > 1 else "feats"
    if mode == "feats":
        feats()
    elif mode == "eval":
        evaluate()
    else:
        print("mode: feats | eval"); return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
