"""lineup.yml 에서 실행. 라인업 확정 후 모델(full)을 클라우드에서 계산한다.
 run     : 경기 시작 7시간 전부터 경기가 끝날 때까지 3분마다 반복(최대 48분, 끝나면 다시 이어서 실행 요청). 없으면 한 번만 보고 끝.
           반복할 때마다 점수도 받아 live 브랜치(live_scores.json)에 올린다. 페이지가 1분마다 읽는 파일이고, main 이 아니라서 사이트 재배포가 일어나지 않는다.
 collect : (표준 라이브러리만) 선수 이력 따라잡기 -> 오늘·내일·모레 경기의 명단 수집 -> 바뀐 경기가 있으면 need=true
 predict : (pandas 등 설치 후) 바뀐 경기만 새 명단으로 라인업 지표를 다시 계산해 확률·픽을 data/full_preds.json 에 쓴다

명단 출처와 우선순위 (팀별):  NHL 공식 확정 명단  >  Daily Faceoff 기자 라인업  >  직전 경기 명단
 - 경기 시작 7시간 전부터만 '확정'(초록)으로 본다. 그 전에는 직전 경기 명단으로 계산한 '예상'일 뿐이다.
 - 두 팀 모두 공식 명단 또는 기자 라인업이면 확정, 한 팀이라도 직전 경기 명단이면 예상.
 - 명단이 바뀌면(기자 -> 공식, 기자 수정 등) 그 명단으로 지표를 다시 계산해 곧바로 바꾼다. 경기가 시작되면 멈춘다.
 - 기자 라인업이 실제 출전과 너무 어긋나면(쌓인 기록이 30팀 이상이고 18명 중 평균 15명 미만) '확정'에 쓰지 않고 예상으로만 둔다. 기록은 계속 쌓아 다시 맞아지면 자동으로 되돌아온다.
실패해도 기존 파일은 그대로 둔다."""
import os, sys, json, time, hashlib, subprocess, datetime as dt
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import common as C, lineup_live as L, board as B

CONFIRM_H = 7            # 경기 시작 몇 시간 전부터 확정으로 보나
NHL_POLL_MIN = 180       # 시작 3시간 전부터 공식 명단을 확인(처음 뜨는 시각을 재기 위해 일찍 본다)
DFO_EVERY_MIN = 20       # 기자 라인업 페이지는 팀당 20분에 한 번만
BUDGET = 1500            # 이력 따라잡기 최대 25분
DFO_MIN_N = 30           # 기자 라인업이 실제와 얼마나 맞았는지 이만큼 쌓인 뒤부터 점검한다
DFO_MIN_OVERLAP = 15.0   # 평균 이 숫자(18명 중)보다 적게 맞으면 기자 라인업은 '예상'으로만 쓴다


def iso(now):
    return now.astimezone(C.KST).isoformat(timespec="seconds")


def sig_of(r):
    """두 팀의 (출처, 명단)이 같으면 같은 값."""
    s = json.dumps([[r[x]["src"], sorted(p[0] for p in r[x]["pids"])] for x in ("home", "away")])
    return hashlib.sha1(s.encode()).hexdigest()[:12]


def dfo_trusted(acc):
    """기자 라인업을 '확정'에 써도 되나: 쌓인 기록이 모자라면 믿고, 충분히 쌓였는데 많이 어긋나면 믿지 않는다(어긋남이 줄면 자동으로 다시 믿는다)."""
    d = (acc or {}).get("dfo") or {}
    if (d.get("n") or 0) < DFO_MIN_N or d.get("mean_overlap") is None:
        return True
    return d["mean_overlap"] >= DFO_MIN_OVERLAP


def with_pos(hist, pids):
    return [[p, (hist["p"].get(str(p)) or [0, 0, 0, 0, ""])[4]] for p in pids]


# ---------------------------------------------------------------- collect
def collect(now, get_json=C.get_json, get_text=L.get_text, budget=BUDGET, log=print):
    status = {"at": iso(now), "errors": []}
    hist = L.load_hist()
    # 1) 이력 따라잡기
    try:
        stats, lu, boxes = L.catch_up(hist, now, get_json, budget=budget, log=log)
        status["catch_up"] = stats
    except Exception as e:  # noqa
        status["errors"].append("이력 따라잡기 실패: %r" % e); stats, lu, boxes = None, {}, []
    L.save_hist(hist)
    # 라인업 지표 (정산용, 최근 21일) / 표와 대조(처음 한 번)
    if lu:
        old = C.read_json("lu_actual.json") or {}
        old.update({str(k): {"day": v["day"], "h": v["home"], "a": v["away"]} for k, v in lu.items()})
        cut = (now.astimezone(C.UTC).date() - dt.timedelta(days=21)).isoformat()
        C.write_json_safe("lu_actual.json", {k: v for k, v in old.items() if v["day"] >= cut})
        if C.read_json("lu_check.json") is None and len(lu) >= 200:
            try:
                C.write_json_safe("lu_check.json", L.lu_check(lu))
            except Exception as e:  # noqa
                status["errors"].append("lu_check 실패: %r" % e)
    # 2) 이번 주 경기 + 명단 수집
    state = C.read_json("lineup_state.json") or {}
    state.setdefault("games", {}); state.setdefault("dfo", {})
    llog = C.read_json("lineup_log.json") or {}
    try:
        games = L.window_games(now, get_json)
    except Exception as e:  # noqa
        status["errors"].append("일정 실패: %r" % e); games = []
    if boxes:
        score_actual(llog, boxes)
    nxt = {}
    for g in sorted(games, key=lambda g: g["start"]):
        if g["state"] in ("FUT", "PRE"):
            for t in (g["home"], g["away"]):
                nxt.setdefault(t, g["id"])
    names_cache, dfo_stat = {}, {}
    acc0 = C.read_json("lineup_accuracy.json") or {}
    dfo_ok = dfo_trusted(acc0)
    status["dfo_trust"] = {"ok": dfo_ok, "n": (acc0.get("dfo") or {}).get("n", 0), "mean_overlap": (acc0.get("dfo") or {}).get("mean_overlap")}
    for g in games:
        gid = str(g["id"])
        start = C.parse_utc(g["start"])
        mins = (start - now).total_seconds() / 60
        e = state["games"].get(gid) or {"id": g["id"], "day": g["day"], "home": g["home"], "away": g["away"], "start": g["start"]}
        e["state"] = g["state"]
        state["games"][gid] = e
        if g["state"] not in ("FUT", "PRE"):
            continue                                   # 시작 뒤에는 명단을 더 바꾸지 않는다
        in_win = mins <= CONFIRM_H * 60
        lg = llog.setdefault(gid, {"start": g["start"], "home": {}, "away": {}})
        nl = None
        if mins <= NHL_POLL_MIN:
            try:
                nl = L.nhl_lineup(get_json, g["id"])
            except Exception as ex:  # noqa
                status["errors"].append("공식 명단 %s 실패: %r" % (gid, ex))
        r = {}
        for side in ("home", "away"):
            team = g[side]
            lgs = lg[side]
            prev = hist["last"].get(team)
            if prev and "prev" not in lgs:
                lgs["prev"] = list(prev)
            official = nl[side] if nl and nl.get(side) else None
            if official:
                lgs.setdefault("nhl", {"seen": iso(now), "min": round(mins), "pids": [p[0] for p in official]})
                r[side] = {"src": "nhl", "pids": [[p[0], p[1]] for p in official], "at": lgs["nhl"]["seen"]}
                continue
            d = None
            if in_win and nxt.get(team) == g["id"]:
                d = dfo_for(state, team, now, get_json, get_text, names_cache, dfo_stat)
            if d and d.get("pids") and L.dfo_fresh(d, g["start"]):
                lgs["dfo"] = {"src": d["src"], "at": d["at"], "min": round((start - C.parse_utc(d["at"])).total_seconds() / 60),
                              "pids": [p[0] for p in d["pids"]]}                 # 믿지 않는 때에도 기록은 계속 쌓아 정확도를 다시 잰다
                if dfo_ok:
                    r[side] = {"src": "dfo", "pids": d["pids"], "at": d["at"], "dfo_src": d["src"]}
            if side not in r and prev:
                r[side] = {"src": "prev", "pids": with_pos(hist, prev), "at": None}
        if len(r) == 2:
            conf = bool(in_win and all(r[s]["src"] in ("nhl", "dfo") for s in r))
            sg = sig_of(r)
            if e.get("sig") != sg or e.get("confirmed") != conf:
                e["at"] = iso(now)                         # 명단이 바뀐 시각 (바뀐 것이 없으면 그대로 두어 불필요한 저장을 피한다)
            e["r"] = r; e["confirmed"] = conf; e["sig"] = sg
    status["dfo"] = {k: v for k, v in dfo_stat.items() if not k.startswith("_")}
    keep_from = (now.astimezone(C.UTC).date() - dt.timedelta(days=8)).isoformat()
    state["games"] = {k: v for k, v in state["games"].items() if v["day"] >= keep_from}
    llog = {k: v for k, v in llog.items() if v["start"][:10] >= keep_from or "scored" not in v}
    C.write_json_safe("lineup_state.json", state)
    C.write_json_safe("lineup_log.json", llog)
    # 3) 새로 계산할 경기
    todo = todo_games(state, C.read_json("full_preds.json") or {}, C.read_json("pending.json") or {})
    status["todo"] = todo
    oldst = C.read_json("lineup_status.json") or {}
    if {k: v for k, v in oldst.items() if k != "at"} != {k: v for k, v in status.items() if k != "at"}:
        C.write_json_safe("lineup_status.json", status)
    return todo, status


def dfo_for(state, team, now, get_json, get_text, names_cache, stat):
    """팀의 기자 라인업(Daily Faceoff). 20분 안에 이미 받았으면 저장된 것을 쓴다. 이름은 NHL 선수 id 로 맞춘다."""
    slug = L.DFO_SLUG.get(team)
    if not slug:
        return None
    c = state["dfo"].get(team) or {}
    last = C.parse_utc(c["fetched"]) if c.get("fetched") else None
    if stat.get("_fails", 0) >= 2:
        return c                                            # 이번 실행에서 연속 실패: 저장된 값만 쓴다
    if last is None or (now - last).total_seconds() >= DFO_EVERY_MIN * 60:
        try:
            d = L.parse_dfo(get_text(L.DFO_URL % slug, L.DFO_UA))
            new = {"fetched": now.astimezone(C.UTC).isoformat(timespec="seconds"), "src": d["src"], "at": d["at"], "pids": None, "bad": []}
            if d["at"] == c.get("at") and c.get("pids"):
                new["pids"], new["bad"] = c["pids"], c.get("bad", [])
            elif not d["src"].startswith("Last Game"):
                if team not in names_cache:
                    names_cache[team] = L.team_names(get_json, team)
                pids, bad = L.match_dfo(d, names_cache[team])
                new["pids"] = [[p[0], p[1]] for p in pids] if pids else None
                new["bad"] = bad
            state["dfo"][team] = c = new
            stat[team] = {"ok": True, "src": d["src"], "at": d["at"], "matched": bool(new["pids"]), "bad": new["bad"][:4]}
        except Exception as e:  # noqa
            stat[team] = {"ok": False, "err": str(e)[:160]}
            stat["_fails"] = stat.get("_fails", 0) + 1
    return c


def score_actual(llog, boxes):
    """끝난 경기의 실제 출전 명단과 각 출처 명단이 몇 명 겹쳤는지 센다(기자 라인업이 실제와 얼마나 맞는지 쌓아 둔다)."""
    acc = C.read_json("lineup_accuracy.json") or {"prev": {"n": 0, "sum": 0}, "dfo": {"n": 0, "sum": 0}, "nhl": {"n": 0, "sum": 0}}
    for b in boxes:
        lg = llog.get(str(b["id"]))
        if not lg or lg.get("scored"):
            continue
        for side in ("home", "away"):
            act = {p[0] for p in b["players"][side]}
            for k in ("prev", "dfo", "nhl"):
                v = lg[side].get(k)
                pids = v if isinstance(v, list) else (v or {}).get("pids")
                if pids:
                    acc[k]["n"] += 1; acc[k]["sum"] += len(act & set(pids))
        lg["scored"] = True
    for k in acc:
        acc[k]["mean_overlap"] = round(acc[k]["sum"] / acc[k]["n"], 3) if acc[k]["n"] else None
    C.write_json_safe("lineup_accuracy.json", acc)


def todo_games(state, fp, pend):
    """명단(출처 포함)이 지난번 계산과 달라졌고, 지표(pending)가 준비된 시작 전 경기"""
    old = (fp.get("games") or {})
    out = []
    for gid, e in state["games"].items():
        if e.get("state") not in ("FUT", "PRE") or "sig" not in e or gid not in pend:
            continue
        o = old.get(gid)
        if not o or o.get("sig") != e["sig"] or o.get("confirmed") != e["confirmed"]:
            out.append(gid)
    return sorted(out)


# ---------------------------------------------------------------- predict
def predict(now):
    import numpy as np, pandas as pd
    import predict_job as J
    state = C.read_json("lineup_state.json") or {"games": {}}
    fp = C.read_json("full_preds.json") or {"games": {}}
    pend = C.read_json("pending.json") or {}
    todo = todo_games(state, fp, pend)
    if not todo:
        print("새로 계산할 경기 없음"); return 0
    pats = C.read_json("patterns.json"); cfg = C.read_json("model_cfg.json")
    if "full" not in cfg:
        print("model_cfg.json 에 full 설정이 없음"); return 1
    hist = L.load_hist()
    res = list((C.read_json("results.json") or []))
    games_all = state["games"]
    rows = []
    for gid in todo:
        e = games_all[gid]
        base = {k: (np.nan if v is None else v) for k, v in pend[gid].items()}
        row = dict(base)
        row.update({"game_id": int(gid), "date": e["day"], "home": e["home"], "away": e["away"]})
        r = e["r"]
        lh = L.lu_feats(hist["p"], [tuple(p) for p in r["home"]["pids"]])
        la = L.lu_feats(hist["p"], [tuple(p) for p in r["away"]["pids"]])
        fut = [(x["day"], x["home"], x["away"]) for k, x in games_all.items() if x["day"] < e["day"]]
        ex = L.extra_feats(e["home"], e["away"], e["day"], int(gid[:4]), res, hist["sog"], fut=fut)
        row.update(L.flat(lh, la)); row.update(L.flat(ex["home"], ex["away"], names=L.EXTRA))
        rows.append(row)
    games = pd.DataFrame(rows)
    for c in games.columns:
        if c not in ("date", "home", "away"):
            games[c] = pd.to_numeric(games[c], errors="coerce")
    games["date"] = pd.to_datetime(games["date"])
    season = int(str(games["game_id"].iloc[0])[:4])
    table = J.load_table()
    fc = C.read_json("full_cuts.json") or {}
    fq = C.read_json("qs_full.json") or {}
    stale = (not fc.get("cuts")) or (now - C.parse_utc(fc["at"])).total_seconds() > 20 * 3600 or not fq.get("qs")
    cuts = fc.get("cuts") or {}
    qs_old = fq.get("qs") or {}
    preds, newcuts, log, newqs = {}, {}, [], {}
    confirmed = {int(g): bool(games_all[g]["confirmed"]) for g in todo}
    for mk in J.MARKETS:
        P = pats["full/" + mk]; c = cfg["full"][mk]
        cands = J.pattern_list(P, c); mem = J.chosen_members(c)
        ps, meta = J.fit_pred(cands, mem, mk, table, games)
        preds[mk] = (np.mean(list(ps.values()), axis=0), meta)
        if stale or cuts.get(mk) is None:
            newcuts[mk], newqs[mk] = J.oos_dist(cands, mem, mk, table, season)
        else:
            newcuts[mk], newqs[mk] = cuts[mk], qs_old.get(mk)
        if any(confirmed.values()):
            allp, _ = J.fit_pred(cands, list(cands), mk, table, games, strict=False)
            for n, p in allp.items():
                for i, gid in enumerate(meta["game_id"]):
                    if confirmed[int(gid)]:
                        log.append({"id": int(gid), "mk": mk, "var": "full", "cand": n, "side": meta["side"].iloc[i],
                                    "p": [round(float(x), 4) for x in np.atleast_1d(p[i])]})
    out = J.to_game_m(games, preds, newcuts, None)
    if stale:
        C.write_json_safe("full_cuts.json", {"at": now.astimezone(C.UTC).isoformat(timespec="seconds"), "cuts": newcuts})
        if newqs and all(v for v in newqs.values()):          # 하루 1픽 순위 매기기용 시험 분포
            C.write_json_safe("qs_full.json", {"at": iso(now), "qs": newqs})
    gs = fp.get("games") or {}
    for gid in todo:
        e = games_all[gid]; o = out[int(gid)]
        gs[gid] = {"m": o["m"], "picks": o["picks"], "confirmed": e["confirmed"],
                   "src": {"home": e["r"]["home"]["src"], "away": e["r"]["away"]["src"]}, "at": e["at"], "sig": e["sig"]}
    cut = (now.astimezone(C.UTC).date() - dt.timedelta(days=6)).isoformat()
    gs = {k: v for k, v in gs.items() if k in games_all and games_all[k]["day"] >= cut}
    C.write_json_safe("full_preds.json", {"generated_at": iso(now), "games": gs})
    if log:
        lg = C.read_json("pred_log_full.json") or {}
        by = {}
        for x in log:
            by.setdefault(str(x["id"]), []).append({k: x[k] for k in ("mk", "var", "cand", "side", "p")})
        for gid, c in by.items():
            lg[gid] = {"at": iso(now), "c": c}
        C.write_json_safe("pred_log_full.json", lg)
    print("라인업 지표 새로 계산: %d경기 (확정 %d)" % (len(todo), sum(confirmed.values())))
    return 0


# ---------------------------------------------------------------- 연속 실행 (GitHub 예약 실행은 1시간에 한 번꼴로 밀리므로, 경기 시간대에는 한 번 켜서 몇 분 간격으로 계속 확인한다)
LOOP_MIN = 48            # 한 번 켜서 최대 48분 동안 반복
LOOP_EVERY = 180         # 반복 간격(초)


LIVE_MAX_H = 6           # 진행 중인 경기는 시작 뒤 이 시간까지만 쫓는다(점수가 멈춘 채 남은 경기에 매달리지 않기 위해)


def active(state, now):
    """반복해서 볼 경기가 있나: (1) 확정 시간대(시작 7시간 전 ~ 시작 5분 뒤)의 시작 전 경기, (2) 진행 중인 경기(점수를 계속 받아야 함)"""
    for e in state.get("games", {}).values():
        m = (C.parse_utc(e["start"]) - now).total_seconds() / 60
        if e.get("state") in ("FUT", "PRE"):
            if -5 <= m <= (CONFIRM_H + 0.5) * 60:
                return True
        elif e.get("state") in ("LIVE", "CRIT") and m >= -LIVE_MAX_H * 60:
            return True
    return False


def ensure_deps():
    try:
        import pandas, numpy, sklearn, lightgbm  # noqa
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pandas", "numpy", "scikit-learn", "lightgbm"], check=True)


def sh(*cmd):
    return subprocess.run(cmd, cwd=os.path.dirname(C.DATA), capture_output=True, text=True)


def push(msg):
    """data 아래 바뀐 파일을 저장소에 올린다 (Actions 안에서만). 올렸으면 True."""
    if not os.environ.get("GITHUB_ACTIONS"):
        return False
    sh("git", "config", "user.name", "nhl-bot"); sh("git", "config", "user.email", "nhl-bot@users.noreply.github.com")
    sh("git", "add", "data")
    if sh("git", "diff", "--cached", "--quiet").returncode == 0:
        return False
    sh("git", "commit", "-m", msg)
    for _ in range(4):
        if sh("git", "pull", "--rebase").returncode == 0 and sh("git", "push").returncode == 0:
            return True
        time.sleep(7)
    print("저장소에 올리지 못함"); return False


def dispatch(workflow):
    if os.environ.get("GITHUB_ACTIONS"):
        r = sh("gh", "workflow", "run", workflow, "--ref", "main")
        print("실행 요청", workflow, "->", r.returncode, (r.stderr or "")[:120])


def watched():
    """페이지에 보이는 값이 바뀌는지 보기 위한 요약: (경기, 확정 여부, 출처, 명단 서명)"""
    fp = (C.read_json("full_preds.json") or {}).get("games") or {}
    return json.dumps({k: [v.get("confirmed"), v.get("src"), v.get("sig")] for k, v in fp.items() if v.get("confirmed")}, sort_keys=True)


def sync():
    """다른 워크플로가 올린 최신 파일을 받아온다 (Actions 안에서만)"""
    if os.environ.get("GITHUB_ACTIONS"):
        sh("git", "pull", "--rebase", "--autostash", "-q")


def sh_in(cmd, text=None):
    env = dict(os.environ, GIT_AUTHOR_NAME="nhl-bot", GIT_AUTHOR_EMAIL="nhl-bot@users.noreply.github.com",
               GIT_COMMITTER_NAME="nhl-bot", GIT_COMMITTER_EMAIL="nhl-bot@users.noreply.github.com")
    return subprocess.run(cmd, cwd=os.path.dirname(C.DATA), input=text, capture_output=True, text=True, env=env)


def push_live(text):
    """점수 파일을 저장소의 live 브랜치에 올린다 (Actions 안에서만). 올릴 때마다 부모 없는 새 기록을 만들어 덮어쓰므로
    저장소가 커지지 않고, main 브랜치는 건드리지 않아 GitHub Pages 재배포도 일어나지 않는다. 올렸으면 True."""
    if not os.environ.get("GITHUB_ACTIONS"):
        return False
    blob = sh_in(["git", "hash-object", "-w", "--stdin"], text)
    if blob.returncode != 0:
        print("live: hash-object 실패", blob.stderr[:120]); return False
    tree = sh_in(["git", "mktree"], "100644 blob %s\tlive_scores.json\n" % blob.stdout.strip())
    if tree.returncode != 0:
        print("live: mktree 실패", tree.stderr[:120]); return False
    com = sh_in(["git", "commit-tree", tree.stdout.strip(), "-m", "live"])
    if com.returncode != 0:
        print("live: commit-tree 실패", com.stderr[:120]); return False
    for i in range(3):
        r = sh_in(["git", "push", "-f", "origin", "%s:refs/heads/live" % com.stdout.strip()])
        if r.returncode == 0:
            return True
        time.sleep(3)
    print("live: push 실패", (r.stderr or "")[:160]); return False


def baseline_sig(sc):
    """저장소(main)의 live_scores.json 에 이미 반영된 시작·종료 경기 요약 (지금 받은 점수에 있는 경기만 비교)."""
    ids = {str(x["id"]) for x in sc}
    old = [x for x in ((C.read_json("live_scores.json") or {}).get("games") or []) if str(x.get("id")) in ids]
    return B.scores_sig(old)


def score_tick(ctx, now, fetch=None):
    """점수를 받아 live 브랜치에 올린다. 시작·종료한 경기 집합이 바뀌면 update.yml 을 깨워 기록·순위·하루 1픽을 갱신한다(5분 간격 이상)."""
    if fetch is None:
        import run as R
        fetch = R.fetch_scores
    try:
        sc = fetch(C.hockey_day(now))
    except Exception as e:  # noqa
        print("점수 받기 실패(건너뜀):", repr(e)); return
    if not sc:
        return
    body = json.dumps(sc, sort_keys=True)
    last = ctx.get("pushed_at")
    if body != ctx.get("body") or last is None or (now - last).total_seconds() >= 600:
        if push_live(json.dumps({"generated_at": iso(now), "games": sc}, ensure_ascii=False)):
            ctx["body"], ctx["pushed_at"] = body, now
    sig = B.scores_sig(sc)
    ctx["sig"] = sig
    if "disp_sig" not in ctx:
        ctx["disp_sig"], ctx["disp_at"] = baseline_sig(sc), None
    if sig != ctx["disp_sig"] and sig != "|":
        if ctx["disp_at"] is None or (now - ctx["disp_at"]).total_seconds() >= 300:
            dispatch("update.yml"); ctx["disp_sig"], ctx["disp_at"] = sig, now


def flush_tick(ctx, now):
    """반복을 마치기 전에, 아직 update.yml 에 알리지 못한 점수 변화(마지막 경기 종료 등)가 있으면 알린다."""
    if ctx.get("sig") and ctx.get("sig") != ctx.get("disp_sig") and ctx["sig"] != "|":
        dispatch("update.yml"); ctx["disp_sig"], ctx["disp_at"] = ctx["sig"], now


def run_loop():
    t0 = time.time()
    tick = {}
    last_seen = watched()
    fails = 0
    first = True
    while True:
        now = dt.datetime.now(C.UTC)
        try:
            if not first:
                sync()
            first = False
            todo, status = collect(now)
            for er in status["errors"]:
                print("주의:", er)
            if todo:
                ensure_deps()
                predict(now)
            push("lineup update")
            score_tick(tick, now)
            w = watched()
            if w != last_seen:                  # 확정 경기가 생기거나 명단이 바뀜 -> 페이지 파일도 곧바로 갱신
                dispatch("update.yml"); last_seen = w
            fails = 0
        except Exception as e:  # noqa
            fails += 1
            print("반복 중 오류(%d회째):" % fails, repr(e))
            if fails >= 3:
                print("연속 오류로 종료"); return 1
        state = C.read_json("lineup_state.json") or {"games": {}}
        if not active(state, dt.datetime.now(C.UTC)):
            flush_tick(tick, dt.datetime.now(C.UTC))
            print("반복할 경기 없음 -> 종료"); return 0
        if time.time() - t0 > LOOP_MIN * 60:
            flush_tick(tick, dt.datetime.now(C.UTC))
            print("시간 제한 -> 다음 실행을 이어서 요청"); dispatch("lineup.yml"); return 0
        time.sleep(LOOP_EVERY)


def main(argv):
    now = dt.datetime.now(C.UTC)
    mode = argv[1] if len(argv) > 1 else "collect"
    if mode == "collect":
        todo, status = collect(now)
        for er in status["errors"]:
            print("주의:", er)
        print("계산할 경기:", todo)
        out = os.environ.get("GITHUB_OUTPUT")
        if out:
            with open(out, "a") as f:
                f.write("need=%s\n" % ("true" if todo else "false"))
        return 0
    if mode == "run":
        return run_loop()
    return predict(now)


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv))
    except Exception as e:  # noqa
        print("라인업 작업 실패(기존 파일 유지):", repr(e)); sys.exit(1)
