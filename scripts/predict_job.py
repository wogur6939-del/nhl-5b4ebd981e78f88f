"""하루 몇 번 실행(predict.yml). 일정 -> 경기 전 지표 계산 -> 시장별 패턴으로 확률 -> data/model_preds.json.
 1) MoneyPuck 선수/슈팅 zip 받기 (2시즌)       2) NHL 결과 갱신(data/results.json)
 3) 학습 표(data/train_base.csv.gz + data/accum.csv) 로 패턴 학습   4) 내일·모레(+오늘 남은 경기) 예측
 5) 끝난 경기는 정답과 함께 accum.csv 에 붙여서 다음 학습에 쓴다(자가 발전)   6) 모든 후보 패턴의 예측을 pred_log 에 남긴다(실전 성적 비교용)
실패하면 기존 model_preds.json 을 그대로 둔다."""
import os, sys, io, json, time, zipfile, tempfile, datetime as dt, urllib.request, warnings
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import common as C, model_core as M, features_live as F, results_live as R, lineup_live as L, evolve as E

DATA = C.DATA
MP_SHOTS = "https://peter-tanner.com/moneypuck/downloads/shots_%d.zip"
MP_SK = "https://peter-tanner.com/moneypuck/downloads/seasonPlayersSummary/skaters/%d.zip"
UA = {"User-Agent": "Mozilla/5.0 (research; personal NHL model)", "Accept-Encoding": "identity"}
MARKETS = ["2way", "3way", "team25", "team35", "dog15"]
GOAL_MARKETS = ("team25", "team35", "dog15")
KEY = {"2way": "two", "3way": "three", "team25": "t25", "team35": "t35", "dog15": "dog"}
CUT_Q = 0.8       # 확신 상위 20% 를 '픽'으로 표시


# ---------------------------------------------------------------- 받기
def download(url, path, tries=3):
    err = None
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=300) as r, open(path, "wb") as f:
                f.write(r.read())
            with zipfile.ZipFile(path) as z:
                if not any(n.lower().endswith(".csv") for n in z.namelist()):
                    raise RuntimeError("zip 안에 csv 없음")
            return
        except Exception as e:  # noqa
            err = e; time.sleep(5 * (i + 1))
    raise RuntimeError("내려받기 실패 %s (%s)" % (url, err))


def moneypuck_zips(tmp, seasons):
    out = []
    for y in seasons:
        sk, sh = os.path.join(tmp, "sk%d.zip" % y), os.path.join(tmp, "sh%d.zip" % y)
        download(MP_SK % y, sk); download(MP_SHOTS % y, sh)
        out.append((y, sk, sh))
    return out


# ---------------------------------------------------------------- 결과 캐시
def load_results():
    return {int(r["id"]): r for r in (C.read_json("results.json") or [])}


def update_results(res, today):
    start = dt.date.fromisoformat(max([r["day"] for r in res.values()] or ["2023-09-25"])) - dt.timedelta(days=10)
    new = R.fetch_results(C.get_json, start, today, sleep=lambda: time.sleep(0.4))
    res.update(new)
    keep = today.replace(year=today.year - 4)
    res = {k: v for k, v in res.items() if v["day"] >= keep.isoformat()}
    C.write_json_safe("results.json", sorted(res.values(), key=lambda r: (r["day"], r["id"])))
    return res


def goals_ex_so(r):
    """MoneyPuck 방식 득점: 슛아웃 득점(승자 +1)은 뺀다. 연장 득점은 포함."""
    hs = r["gf"] + (1 if r["end"] == "OT" and r["winner"] == r["home"] else 0)
    as_ = r["ga"] + (1 if r["end"] == "OT" and r["winner"] == r["away"] else 0)
    return hs, as_


def result_row(r):
    hg, ag = goals_ex_so(r)
    y3 = 0 if r["gf"] > r["ga"] else (1 if r["gf"] == r["ga"] else 2)
    return {"home_goals": hg, "away_goals": ag, "y_2way": float(r["winner"] == r["home"]), "y_3way": float(y3)}


# ---------------------------------------------------------------- 학습 표
def load_table():
    t = pd.read_csv(os.path.join(DATA, "train_base.csv.gz"))
    p = os.path.join(DATA, "accum.csv")
    if os.path.exists(p):
        a = pd.read_csv(p)
        if len(a):
            t = pd.concat([t, a.reindex(columns=t.columns)], ignore_index=True)
    t["date"] = pd.to_datetime(t["date"])
    return t.drop_duplicates("game_id", keep="last").sort_values(["date", "game_id"]).reset_index(drop=True)


# ---------------------------------------------------------------- 패턴 학습/예측
def pattern_list(P, c):
    """후보 목록(이름 -> (kind, params, feats)). c 가 고른 패턴이 'chosen'."""
    cand = {}
    for s, fs in P["seeds"].items():
        cand["logit_s" + s] = ("logit", {"C": M.C_REG}, fs)
        cand["lgbm_s" + s] = ("lgbm", M.LGB_DEFAULT, fs)
    if P.get("models") and P.get("tuned_features"):
        cand["lgbm_tuned"] = ("lgbm", P["models"]["lgbm"]["tuned"], P["tuned_features"])
    return cand


def chosen_members(c):
    """c = {'kind':'logit'|'lgbm_default'|'lgbm_tuned','seeds':[...]} -> 후보 이름 목록 (평균 낼 것들)"""
    if c["kind"] == "lgbm_tuned":
        return ["lgbm_tuned"]
    pre = "logit_s" if c["kind"] == "logit" else "lgbm_s"
    return [pre + s for s in c["seeds"]]


def fit_pred(cands, names, market, train, games, season_cut=None, strict=True):
    """names 의 후보들을 train 으로 학습해 games 에 대한 평균 확률. season_cut 이 있으면 train 에서 그 시즌 미만만 사용."""
    gm = train.dropna(subset=["home_goals", "away_goals"]).reset_index(drop=True) if market in GOAL_MARKETS else train
    y = M.make_y(gm, market); sea = M.season_of(gm, market)
    ok = ~np.isnan(y)
    if season_cut is not None:
        ok &= sea < season_cut
    ps, meta = {}, None
    for n in names:
        kind, params, feats = cands[n]
        if not strict and not all(f in games.columns and f in gm.columns for f in feats if f != "h_is_home"):
            continue          # 아직 클라우드에서 계산하지 못하는 지표가 필요한 후보는 건너뜀
        X, _ = M.build_rows(gm, market, feats)
        mod = M.fit(kind, params, X[ok], y[ok])
        Xg, meta = M.build_rows(games, market, feats)
        ps[n] = M.predict(mod, Xg)
    return ps, meta


def oos_scores(cands, names, market, train, cur_season):
    """현재 시즌 경기를 '그 이전 시즌만으로 학습한 모델'로 예측해 시장별 '확신 점수' 배열을 만든다
    (승패: |p-0.5|, 3way: 가장 큰 확률, 나머지: 확률). 경기가 50개 미만이면 None."""
    te = train[train["season"] == cur_season].reset_index(drop=True)
    if len(te) < 50:
        return None
    ps, meta = fit_pred(cands, names, market, train, te, season_cut=cur_season)
    p = np.mean(list(ps.values()), axis=0)
    if market == "3way":
        return p.max(1)
    if market == "2way":
        return np.abs(p - 0.5)
    return p


def oos_cuts(cands, names, market, train, cur_season):
    """확신 상위 20% 기준선(픽으로 표시하는 문턱)."""
    s = oos_scores(cands, names, market, train, cur_season)
    return None if s is None else float(np.quantile(s, CUT_Q))


QS_N = 200       # 확신 점수 분포를 0.5% 간격 200칸(201개 값)으로 저장 -> '그 시장의 시험 분포에서 상위 몇 %인가' 계산용


def oos_dist(cands, names, market, train, cur_season):
    """(기준선, 분포 격자). 기준선은 oos_cuts 와 같은 값이다. 경기가 모자라면 (None, None)."""
    s = oos_scores(cands, names, market, train, cur_season)
    if s is None:
        return None, None
    qs = [round(float(x), 5) for x in np.quantile(s, np.linspace(0, 1, QS_N + 1))]
    return float(np.quantile(s, CUT_Q)), qs


def to_game_m(games, preds, cuts, pick_label):
    """시장별 확률 -> 페이지 형식 {id: {m, picks}}"""
    out = {g.game_id: {"m": {}, "picks": []} for g in games.itertuples()}
    teams = {g.game_id: (g.home, g.away) for g in games.itertuples()}
    for mk, (p, meta) in preds.items():
        k = KEY[mk]
        ids = meta["game_id"].to_numpy(); side = meta["side"].to_numpy()
        for i, gid in enumerate(ids):
            h, a = teams[gid]; o = out[gid]
            pi = p[i]
            if mk == "2way":
                o["m"]["two"] = {"p_home": round(float(pi), 4)}
                if cuts.get(mk) is not None and abs(pi - .5) >= cuts[mk]:
                    o["picks"].append({"mk": "two", "key": "home" if pi >= .5 else "away", "label": (h if pi >= .5 else a) + " 승"})
            elif mk == "3way":
                o["m"]["three"] = [round(float(x), 4) for x in pi]
                if cuts.get(mk) is not None and pi.max() >= cuts[mk]:
                    j = int(pi.argmax()); key = ["home", "draw", "away"][j]
                    o["picks"].append({"mk": "three", "key": key, "label": [h + " 정규승", "무승부", a + " 정규승"][j]})
            elif mk in ("team25", "team35"):
                d = o["m"].setdefault(k, {})
                d["home" if side[i] == "home" else "away"] = round(float(pi), 4)
                if cuts.get(mk) is not None and pi >= cuts[mk] and pi > .5:
                    tm = h if side[i] == "home" else a
                    o["picks"].append({"mk": k, "key": "home" if side[i] == "home" else "away", "label": "%s %s 초과" % (tm, "2.5" if mk == "team25" else "3.5")})
            else:
                tm = h if side[i] == "weak_home" else a
                o["m"]["dog"] = {"team": tm, "p": round(float(pi), 4)}
                if cuts.get(mk) is not None and pi >= cuts[mk]:
                    o["picks"].append({"mk": "dog", "key": "dog", "label": tm + " +1.5"})
    return out


def predict_games(upcoming, tg, base, rd, results_rows, table, pats, cfg, variant="early", cur_season=2026):
    """upcoming: DataFrame(game_id, date, home, away). 반환 ({id:{m,picks}}, 후보별 확률 로그, 쓴 지표 표)"""
    games_res = R.to_games(results_rows)
    # 결과 기반 지표(날짜별)
    st_parts = []
    fut = []
    for day, grp in upcoming.groupby(upcoming["date"].dt.date):
        todays = [{"id": int(r.game_id), "day": day, "season": int(str(r.game_id)[:4]), "home": r.home, "away": r.away} for r in grp.itertuples()]
        sf = [{"home": f["home"], "away": f["away"], "ny_day": f["ny_day"]} for f in fut]
        st_parts.append(R.features_for_day(day, todays, games_res, sched_future=sf))
        # 이미 일정에 있는 경기는 다음 날짜 계산에서 '직전 경기'로 쓴다 (뉴욕 날짜는 날짜와 같다고 본다: 저녁 경기)
        fut += [{"home": t["home"], "away": t["away"], "ny_day": day} for t in todays]
    st = pd.concat(st_parts, ignore_index=True)
    feats = F.game_features(upcoming, tg, base, rd, st=st, season=cur_season)
    games = upcoming.merge(feats, on="game_id", how="left")
    preds, cuts, log, qs = {}, {}, [], {}
    for mk in MARKETS:
        P = pats[f"{variant}/{mk}"]; c = cfg[variant][mk]
        cands = pattern_list(P, c)
        mem = chosen_members(c)
        ps, meta = fit_pred(cands, mem, mk, table, games)
        preds[mk] = (np.mean(list(ps.values()), axis=0), meta)
        cuts[mk], qs[mk] = oos_dist(cands, mem, mk, table, cur_season)
        # 모든 후보 패턴의 확률도 기록 (실전 성적 비교용)
        allp, _ = fit_pred(cands, list(cands), mk, table, games, strict=False)
        for n, p in allp.items():
            for i, gid in enumerate(meta["game_id"]):
                log.append({"id": int(gid), "mk": mk, "var": variant, "cand": n, "side": meta["side"].iloc[i],
                            "p": [round(float(x), 4) for x in np.atleast_1d(p[i])]})
    return to_game_m(upcoming, preds, cuts, None), log, games, cuts, qs


# ---------------------------------------------------------------- 자가 발전: 끝난 경기를 학습 표에 붙이기 / 후보 성적표
FEATURE_COLS = None


def settle_pending(res, today=None):
    """pending.json 의 경기 중 결과가 나온 것을 정답과 함께 accum.csv 에 붙인다.
    라인업 확정 후 모델이 쓰는 지표(선수 명단 합산, 전날 경기, 상대 슈팅 허용)는 '실제 출전 명단'으로 계산해 같이 붙인다:
    lineup_job 이 만든 lu_actual.json 이 아직 없으면 최대 4일까지 기다린다."""
    pend = C.read_json("pending.json") or {}
    if not pend:
        return 0
    today = today or dt.datetime.now(C.UTC).date()
    p = os.path.join(DATA, "accum.csv")
    have = set(pd.read_csv(p)["game_id"].astype(int)) if os.path.exists(p) else set()
    base_cols = list(pd.read_csv(os.path.join(DATA, "train_base.csv.gz"), nrows=1).columns)
    lu = C.read_json("lu_actual.json") or {}
    sog = (C.read_json("player_hist.json") or {}).get("sog", {})
    res_rows = list(res.values())
    rows, keep = [], {}
    for gid, feats in pend.items():
        r = res.get(int(gid))
        if r is None:
            keep[gid] = feats; continue
        if int(gid) in have:
            continue
        la = lu.get(str(gid))
        if la is None and (today - dt.date.fromisoformat(r["day"])).days < 4:
            keep[gid] = feats; continue                       # 실제 명단 지표가 올 때까지 기다림
        row = dict(feats); row.update(result_row(r)); row["game_id"] = int(gid); row.setdefault("season", int(str(gid)[:4]))
        row["home_reg_gd"] = r["gf"] - r["ga"]
        if la:
            row.update(L.flat(la["h"], la["a"], names=L.FEATS))
        ex = L.extra_feats(r["home"], r["away"], r["day"], r["season"], res_rows, sog)
        row.update(L.flat(ex["home"], ex["away"], names=L.EXTRA))
        rows.append(row)
    if rows:
        df = pd.DataFrame(rows).reindex(columns=base_cols)
        df.to_csv(p, mode="a", header=not os.path.exists(p), index=False, float_format="%.7g")
    C.write_json_safe("pending.json", keep)
    return len(rows)


def pattern_board(res):
    """pred_log(후보별 확률) 와 결과로 후보 패턴별 실전 성적을 계산해 pattern_board.json 에 저장."""
    log = C.read_json("pred_log.json") or {}
    for gid, e in (C.read_json("pred_log_full.json") or {}).items():       # 라인업 확정 후 모델 후보들(lineup_job 이 기록)
        log[gid] = {"c": list((log.get(gid) or {}).get("c", [])) + e["c"]}
    board = {}
    for gid, e in log.items():
        r = res.get(int(gid))
        if not r:
            continue
        hg, ag = goals_ex_so(r)
        for x in e["c"]:
            mk, side, p = x["mk"], x["side"], x["p"]
            if mk == "2way": y = float(r["winner"] == r["home"])
            elif mk == "3way": y = 0 if r["gf"] > r["ga"] else (1 if r["gf"] == r["ga"] else 2)
            elif mk in ("team25", "team35"):
                L = 2.5 if mk == "team25" else 3.5; y = float((hg if side == "home" else ag) > L)
            else: y = float(((ag - hg) < 2) if side == "weak_home" else ((hg - ag) < 2))
            pr = np.array(p, float)
            if mk == "3way":
                pr = np.clip(pr, 1e-6, 1); ll = -np.log(pr[int(y)] / pr.sum()); hit = float(pr.argmax() == int(y))
            else:
                q = float(np.clip(pr[0], 1e-6, 1 - 1e-6)); ll = -(y * np.log(q) + (1 - y) * np.log(1 - q)); hit = float((q > .5) == bool(y))
            b = board.setdefault(mk, {}).setdefault(x["var"] + "/" + x["cand"], {"n": 0, "hit": 0.0, "ll": 0.0})
            b["n"] += 1; b["hit"] += hit; b["ll"] += ll
    for mk in board:
        for k, b in board[mk].items():
            if b["n"]:
                b["hit"] = round(b["hit"] / b["n"], 4); b["ll"] = round(b["ll"] / b["n"], 4)
    C.write_json_safe("pattern_board.json", {"generated_at": dt.datetime.now(C.KST).isoformat(timespec="seconds"), "markets": board,
                                             "rule": "패턴 교체는 evolve.py 가 맡는다: 시장별 실전 200경기 이상, 후보의 로그손실이 현재 패턴보다 0.003 이상 낮고 t값 2.5 이상일 때만 스스로 바꾼다(14일에 한 번, 기록은 evolution.json)"})


# ---------------------------------------------------------------- 실행
def kst_date(utc_iso):
    return dt.datetime.fromisoformat(utc_iso.replace("Z", "+00:00")).astimezone(C.KST).date()


def upcoming_games(now, window_days=3):
    """미국 경기일 기준 오늘·내일·모레(window_days 일) 안의 아직 시작 전 경기 (페이지의 5일->3일 창과 같다)."""
    day = C.hockey_day(now)
    last = (dt.date.fromisoformat(day) + dt.timedelta(days=window_days - 1)).isoformat()
    j, _ = C.get_json(R.SCHED % day)
    out = []
    for wk in j.get("gameWeek", []):
        if not (day <= wk.get("date", "") <= last):
            continue
        for g in wk.get("games", []):
            if g.get("gameState") in ("FUT", "PRE") and g.get("gameType") in (2, 3):
                out.append({"game_id": int(g["id"]), "date": wk["date"], "home": R.norm(g["homeTeam"]["abbrev"]), "away": R.norm(g["awayTeam"]["abbrev"])})
    df = pd.DataFrame(out, columns=["game_id", "date", "home", "away"]).drop_duplicates("game_id")
    if len(df):
        df["date"] = pd.to_datetime(df["date"])
    return df


def main(now=None):
    now = now or dt.datetime.now(C.UTC)
    pats = C.read_json("patterns.json"); cfg = C.read_json("model_cfg.json")
    up = upcoming_games(now)
    today = now.astimezone(C.UTC).date()
    res = update_results(load_results(), today)
    settled = settle_pending(res)
    pattern_board(res)
    try:
        E.run(res, goals_ex_so)                                   # 실전 성적으로 패턴 스스로 교체(조건이 맞을 때만)
        cfg = C.read_json("model_cfg.json")
    except Exception as ex:  # noqa
        print("자가 교체 점검 실패(건너뜀):", repr(ex))
    if up.empty:
        print("예측할 경기 없음 (정산 %d경기)" % settled); return 0
    season = int(str(up["game_id"].iloc[0])[:4])
    with tempfile.TemporaryDirectory() as tmp:
        zips = moneypuck_zips(tmp, [season - 1, season])
        tg = F.load_tg(zips)
    tg, base, rd = F.prep_tg(tg)
    table = load_table()
    out, log, games, cuts, qs = predict_games(up, tg, base, rd, list(res.values()), table, pats, cfg, variant="early", cur_season=season)
    old = C.read_json("model_preds.json") or {"games": {}}
    gs = old.get("games", {})
    for gid, o in out.items():
        gs[str(gid)] = {"m": o["m"], "picks": o["picks"], "full": (gs.get(str(gid)) or {}).get("full"),
                        "updated_at": now.astimezone(C.KST).isoformat(timespec="seconds")}
    cutoff = (today - dt.timedelta(days=6)).isoformat()
    gs = {k: v for k, v in gs.items() if v.get("updated_at", "9") >= cutoff}
    C.write_json_safe("model_preds.json", {"generated_at": now.astimezone(C.KST).isoformat(timespec="seconds"),
                                           "mp_through": str(tg["date"].max().date()), "variant": "early", "games": gs,
                                           "cuts": {k: v for k, v in cuts.items()}})
    if qs and all(v for v in qs.values()):          # 하루 1픽 순위 매기기용 시험 분포 (페이지 데이터가 아니라 서버 계산용)
        C.write_json_safe("qs_early.json", {"at": now.astimezone(C.KST).isoformat(timespec="seconds"), "qs": qs})
    # pending(정답 대기 학습 행) / 후보 로그
    pend = C.read_json("pending.json") or {}
    base_cols = set(pd.read_csv(os.path.join(DATA, "train_base.csv.gz"), nrows=1).columns)
    for r in games.itertuples(index=False):
        d = r._asdict()
        pend[str(d["game_id"])] = {k: (None if (isinstance(v, float) and np.isnan(v)) else (v.isoformat()[:10] if hasattr(v, "isoformat") else v))
                                   for k, v in d.items() if k in base_cols}
    C.write_json_safe("pending.json", pend)
    lg = C.read_json("pred_log.json") or {}
    by = {}
    for x in log:
        by.setdefault(str(x["id"]), []).append({k: x[k] for k in ("mk", "var", "cand", "side", "p")})
    for gid, c in by.items():
        lg[gid] = {"at": now.astimezone(C.KST).isoformat(timespec="seconds"), "c": c}
    C.write_json_safe("pred_log.json", lg)
    print("예측 %d경기, 정산 %d경기, MoneyPuck 최신 %s" % (len(out), settled, tg["date"].max().date()))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as e:  # noqa
        print("예측 실패(기존 파일 유지):", repr(e)); sys.exit(1)
