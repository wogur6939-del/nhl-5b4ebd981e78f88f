"""순위·최근 6경기·휴식일(B2B)·하루 1픽·끝난 경기 기록에 쓰는 계산 모음. 표준 라이브러리만 쓴다(update.yml 에서 실행).
 - 끝난 정규시즌 경기 = results.json(3시간마다 갱신) + 기록(history_stats.json)에 들어간 끝난 경기 + 지금 받은 점수 (id 로 중복 제거)
 - 순위: 승점 -> 승점률 -> ROW(연장 이전 승 + 연장 승) -> 득실차 순. 지역(디비전)별과 전체.
 - 휴식일: 각 경기의 팀별 '직전 경기 이후 쉰 날 수'. 어제 경기가 있으면 B2B, 사흘 연속이면 B2B2B.
 - 경기당 AI 픽 1개: 그 경기의 시장별 후보 중, 그 시장의 시험 분포에서 가장 높은 곳에 있는 것. 그 경기가 시작되면 고정한다. 강팀 팀득점 2.5 오버는 후보에서 뺀다.
계산이 실패해도 run.py 가 기존 파일을 그대로 두도록, 여기서는 순수 함수만 둔다."""
import bisect, datetime as dt

DIV = {
    "Atlantic": ["BOS", "BUF", "DET", "FLA", "MTL", "OTT", "TBL", "TOR"],
    "Metropolitan": ["CAR", "CBJ", "NJD", "NYI", "NYR", "PHI", "PIT", "WSH"],
    "Central": ["CHI", "COL", "DAL", "MIN", "NSH", "STL", "UTA", "WPG"],
    "Pacific": ["ANA", "CGY", "EDM", "LAK", "SJS", "SEA", "VAN", "VGK"],
}
TEAM_DIV = {t: d for d, ts in DIV.items() for t in ts}
FORM_N = 6
MK_NAME = {"two": "2way", "three": "3way", "t25": "team25", "t35": "team35", "dog": "dog15"}
BASE = {"two": .52, "three": .40, "t25": .603, "t35": .62, "dog": .667}   # run.py 의 시장별 기준선과 같은 값(분포 파일이 없을 때만 씀)


# ---------------------------------------------------------------- 끝난 경기 모으기
def final_from_result(r):
    """results.json 한 줄 -> 화면에 보이는 최종 점수. 이 파일은 연장·슛아웃 승자의 점수에서 1점을 뺀 값(정규시간 동점)으로 저장돼 있다."""
    ext = r.get("end") in ("OT", "SO")
    hs = r["gf"] + (1 if ext and r["winner"] == r["home"] else 0)
    as_ = r["ga"] + (1 if ext and r["winner"] == r["away"] else 0)
    return {"id": str(r["id"]), "day": r.get("day") or r.get("ny_day"), "home": r["home"], "away": r["away"],
            "hs": hs, "as": as_, "end": r.get("end") or "REG"}


def final_from_score(x, day):
    """점수 API 한 줄(끝난 경기) -> 같은 형식. 정규시즌이 아니면 None."""
    gt = x.get("gameType")
    if gt is not None and gt != 2:
        return None
    gs = x.get("gameState")
    if gs not in ("FINAL", "OFF"):
        return None
    h, a = x["homeTeam"]["score"], x["awayTeam"]["score"]
    if h == a:
        return None
    end = (x.get("gameOutcome") or {}).get("lastPeriodType") or "REG"
    return {"id": str(x["id"]), "day": day, "home": x["homeTeam"]["abbrev"], "away": x["awayTeam"]["abbrev"], "hs": h, "as": a, "end": end}


def collect_finals(results, hist, scores=None, scores_day=None):
    """끝난 정규시즌 경기 목록(시즌 최신 것만). 같은 id 는 한 번만(results > 기록 > 방금 받은 점수 순으로 먼저 온 것을 씀)."""
    rs = [r for r in (results or []) if r.get("type") == 2]
    if not rs:
        return []
    season = max(r["season"] for r in rs)
    out, seen = [], set()
    for r in rs:
        if r["season"] != season:
            continue
        f = final_from_result(r)
        seen.add(f["id"]); out.append(f)
    for g in ((hist or {}).get("log") or {}).get("games") or []:
        if str(g["id"]) in seen or g.get("hs") is None or not g.get("home"):
            continue
        if not str(g["id"]).startswith(str(season)):
            continue
        seen.add(str(g["id"]))
        out.append({"id": str(g["id"]), "day": g["date"], "home": g["home"], "away": g["away"], "hs": g["hs"], "as": g["as"], "end": g.get("end") or "REG"})
    for x in scores or []:
        f = final_from_score(x, scores_day)
        if f and f["id"] not in seen and f["id"].startswith(str(season)):
            seen.add(f["id"]); out.append(f)
    out.sort(key=lambda f: (f["day"] or "", f["id"]))
    return out


# ---------------------------------------------------------------- 순위
def sort_key(t):
    return (-t["pts"], -t["pct"], -t["row"], -t["gd"], -t["gf"], t["team"])


def standings(finals, now_iso=None):
    T = {t: {"team": t, "div": d, "gp": 0, "w": 0, "l": 0, "otl": 0, "row": 0, "gf": 0, "ga": 0, "_f": []}
         for t, d in TEAM_DIV.items()}
    for f in finals:
        h, a = T.get(f["home"]), T.get(f["away"])
        if not h or not a or f["hs"] == f["as"]:
            continue
        hw = f["hs"] > f["as"]
        ext = f["end"] in ("OT", "SO")
        for t, win, gf, ga in ((h, hw, f["hs"], f["as"]), (a, not hw, f["as"], f["hs"])):
            t["gp"] += 1; t["gf"] += gf; t["ga"] += ga
            if win:
                t["w"] += 1
                if f["end"] in ("REG", "OT"):
                    t["row"] += 1
            elif ext:
                t["otl"] += 1
            else:
                t["l"] += 1
            t["_f"].append("W" if win else "L")
    rows = []
    for t in T.values():
        t["pts"] = 2 * t["w"] + t["otl"]
        t["pct"] = round(t["pts"] / (2 * t["gp"]), 4) if t["gp"] else 0.0
        t["gd"] = t["gf"] - t["ga"]
        t["form"] = "".join(t.pop("_f")[-FORM_N:])
        rows.append(t)
    rows.sort(key=sort_key)
    for i, t in enumerate(rows):
        t["rank"] = i + 1
    for d in DIV:
        for j, t in enumerate([x for x in rows if x["div"] == d]):
            t["drank"] = j + 1
    return {"generated_at": now_iso, "n_games": len(finals), "teams": rows}


# ---------------------------------------------------------------- 휴식일 / B2B
def _d(s):
    return dt.date.fromisoformat(s[:10])


def team_days(finals, pred_games):
    """팀별 경기를 한 날짜(미국 경기일) 집합. 끝난 경기 + 앞으로 잡힌 경기."""
    days = {}
    for f in finals:
        if f.get("day"):
            for t in (f["home"], f["away"]):
                days.setdefault(t, set()).add(_d(f["day"]))
    for g in pred_games:
        if g.get("date"):
            for t in (g["home"], g["away"]):
                days.setdefault(t, set()).add(_d(g["date"]))
    return days


def rest_of(days, team, date):
    """{'days': 쉰 날 수, 'streak': 연속 경기일 수(오늘 포함)}. 직전 경기가 없으면 None."""
    ds = days.get(team) or set()
    prev = [x for x in ds if x < date]
    if not prev:
        return None
    streak, d = 1, date - dt.timedelta(days=1)
    while d in ds:
        streak += 1; d -= dt.timedelta(days=1)
    return {"days": (date - max(prev)).days - 1, "streak": streak}


def attach_rest(pred_games, finals):
    """각 경기에 g['rest'] = {'home': {...}|None, 'away': {...}|None}. 바뀐 게 있으면 True."""
    days = team_days(finals, pred_games)
    changed = False
    for g in pred_games:
        if not g.get("date"):
            continue
        d = _d(g["date"])
        r = {"home": rest_of(days, g["home"], d), "away": rest_of(days, g["away"], d)}
        if g.get("rest") != r:
            g["rest"] = r; changed = True
    return changed


# ---------------------------------------------------------------- 끝난 경기 기록(history 에 점수·팀 정보 붙이기)
def final_fields(g, x):
    """settle 에서 쓰는: 끝난 경기의 점수·종료 방식·시작 시각·약팀 이름."""
    lp = (x.get("gameOutcome") or {}).get("lastPeriodType") or "REG"
    return {"home": g["home"], "away": g["away"], "hs": x["homeTeam"]["score"], "as": x["awayTeam"]["score"],
            "end": lp, "start_kst": g.get("start_kst"), "dog": ((g.get("m") or {}).get("dog") or {}).get("team")}


def backfill_history(hist, results, model_preds=None):
    """기록에 점수·팀·종료 방식이 없는 경기(전에 저장된 것)를 results.json 으로 채운다. 바뀐 게 있으면 True."""
    by = {str(r["id"]): r for r in (results or [])}
    mp = ((model_preds or {}).get("games")) or {}
    changed = False
    for g in ((hist or {}).get("log") or {}).get("games") or []:
        if g.get("hs") is None:
            r = by.get(str(g["id"]))
            if r:
                f = final_from_result(r)
                g.update({"home": f["home"], "away": f["away"], "hs": f["hs"], "as": f["as"], "end": f["end"]})
                changed = True
        if g.get("dog") is None and "dog:dog" in (g.get("outcome") or {}):
            dg = (((mp.get(str(g["id"])) or {}).get("m") or {}).get("dog") or {}).get("team")
            if dg:
                g["dog"] = dg; changed = True
    return changed


# ---------------------------------------------------------------- 경기당 1픽
def percentile(score, qs):
    """score 가 시험 분포 격자(qs, 작은 값부터 201개)에서 몇 % 지점인가 (0~1). 분포 맨 위를 넘으면 1.0."""
    if not qs:
        return None
    n = len(qs) - 1
    if score <= qs[0]:
        return 0.0
    if score >= qs[-1]:
        return 1.0
    i = bisect.bisect_right(qs, score)          # qs[i-1] <= score < qs[i]
    lo, hi = qs[i - 1], qs[i]
    frac = (score - lo) / (hi - lo) if hi > lo else 0.0
    return round((i - 1 + frac) / n, 4)


def pick_score(m, mk, key):
    """픽의 (확신 점수, 그 선택이 맞을 확률). 점수는 시험 분포를 만들 때와 같은 정의."""
    if mk == "two":
        ph = m["two"]["p_home"]
        return abs(ph - .5), (ph if key == "home" else 1 - ph)
    if mk == "three":
        p = m["three"][{"home": 0, "draw": 1, "away": 2}[key]]
        return p, p
    if mk in ("t25", "t35"):
        p = m[mk][key]
        return p, p
    p = m["dog"]["p"]
    return p, p


def all_candidates(g, qs_early, qs_full):
    """한 경기에서 AI 가 고를 수 있는 픽 전부(확정 후 모델이 있으면 그 값). 경기당 1픽을 정하려고 모든 시장의 '우리가 내는 방향' 하나씩을 모은다.
    - 승패: 이길 확률이 높은 쪽만.  정규시간: 가장 확률이 높은 칸만.  팀 득점: 팀별 '오버'만(언더는 시장에 없다), 그것도 확률이 50% 를 넘을 때만.
    - 막는 것: 강팀(승리 확률이 높은 쪽)의 팀 득점 2.5 오버 -> 확률이 원래 높아 기준점이 안 나온다.
      (약팀 3.5 언더는 후보에 아예 없다. 나중에 언더를 넣더라도 여기서 약팀 3.5 언더를 빼야 한다.)"""
    full = g.get("full")
    if full and full.get("m"):
        m, picks, var, qs = full["m"], full.get("picks") or [], "full", qs_full
    else:
        m, picks, var, qs = g.get("m"), g.get("picks") or [], "early", qs_early
    if not m:
        return []
    h, a = g["home"], g["away"]
    official = {(p["mk"], p["key"]) for p in picks}           # 모델이 '확신 상위 20%'로 낸 픽
    ph = m["two"]["p_home"]
    strong = "home" if ph >= .5 else "away"
    raw = [("two", strong, (h if strong == "home" else a) + " 승")]
    th = m.get("three")
    if th:
        j = max(range(3), key=lambda i: th[i])
        raw.append(("three", ["home", "draw", "away"][j], [h + " 정규승", "무승부", a + " 정규승"][j]))
    for side, tm in (("home", h), ("away", a)):
        if m.get("t25") and side != strong and m["t25"][side] > .5:      # 모델의 공식 픽 규칙과 같다: 오버는 확률이 50% 를 넘을 때만
            raw.append(("t25", side, "%s 2.5 초과" % tm))
        if m.get("t35") and m["t35"][side] > .5:
            raw.append(("t35", side, "%s 3.5 초과" % tm))
    if m.get("dog"):
        raw.append(("dog", "dog", "%s +1.5" % m["dog"]["team"]))
    out = []
    for mk, key, label in raw:
        try:
            score, prob = pick_score(m, mk, key)
        except (KeyError, TypeError, IndexError):
            continue
        grid = (qs or {}).get(MK_NAME.get(mk))
        pct = percentile(score, grid)
        over = round(score - grid[-1], 5) if grid else None
        out.append({"gid": str(g["id"]), "match": "%s @ %s" % (a, h), "mk": mk, "key": key, "label": label,
                    "p": round(prob, 4), "pct": pct, "over": over, "top": (mk, key) in official,
                    "basis": "percentile" if pct is not None else "base", "variant": var,
                    "base_margin": round(prob - BASE.get(mk, .5), 4)})
    return out


def rank_key(c):
    """높을수록 먼저. 분포가 있으면 백분위(같으면 분포 맨 위를 넘은 정도), 없으면 기준선 대비 확률."""
    if c["pct"] is not None:
        return (1, c["pct"], c["over"] if c["over"] is not None else 0.0, c["p"])
    return (0, c["base_margin"], 0.0, c["p"])


KEEP = ("gid", "match", "mk", "key", "label", "p", "pct", "top", "basis", "variant")


def update_picks(store, pred_games, now, qs_early, qs_full, odds_fn=None):
    """store = {'games': {경기 id: 픽}}. 경기마다 AI 픽 1개(가장 확신이 높은 후보)를 정하고, 그 경기가 시작되면 고정한다. 바뀌었으면 True."""
    games = store.setdefault("games", {})
    store["v"] = 2
    changed = False
    if not store.get("since"):                         # 이 기능을 시작한 시각: 그 전에 이미 시작한 경기는 기록하지 않는다
        store["since"] = now.astimezone(dt.timezone(dt.timedelta(hours=9))).isoformat(timespec="seconds"); changed = True
    since = dt.datetime.fromisoformat(store["since"])
    live_ids = set()
    for g in pred_games:
        if not g.get("start_kst"):
            continue
        gid = str(g["id"]); live_ids.add(gid)
        e = games.get(gid)
        if e and e.get("status") == "frozen":
            continue
        start = dt.datetime.fromisoformat(g["start_kst"])
        if start < since and not e:
            continue
        cands = all_candidates(g, qs_early, qs_full)
        if not cands:
            continue
        best = max(cands, key=rank_key)
        frozen = now >= start
        new = {k: best[k] for k in KEEP}
        new.update({"kd": g["start_kst"][:10], "start": g["start_kst"], "status": "frozen" if frozen else "open",
                    "odds": odds_fn(g, best["mk"], best["key"]) if odds_fn else None})
        if frozen:
            new["frozen_at"] = now.astimezone(dt.timezone(dt.timedelta(hours=9))).isoformat(timespec="seconds")
        if e:
            if {k: v for k, v in e.items() if k != "frozen_at"} == {k: v for k, v in new.items() if k != "frozen_at"}:
                continue
        games[gid] = new
        changed = True
    for gid, e in games.items():                       # 열린 채로 남았는데 경기 목록에서 사라졌고 시작 시각도 지난 경기: 놓친 것
        if e.get("status") == "open" and gid not in live_ids and dt.datetime.fromisoformat(e["start"]) < now:
            e["status"] = "missed"; changed = True
    return changed


def settle_picks(store, hist):
    """고정된 픽에 결과(win/lose)를 붙인다. 바뀌었으면 True."""
    by = {str(g["id"]): g for g in ((hist or {}).get("log") or {}).get("games") or []}
    changed = False
    for gid, e in (store.get("games") or {}).items():
        if e.get("status") != "frozen" or e.get("res"):
            continue
        g = by.get(str(gid))
        if not g:
            continue
        v = (g.get("outcome") or {}).get("%s:%s" % (e["mk"], e["key"]))
        if v is not None:
            e["res"] = "win" if v else "lose"; changed = True
    return changed


# ---------------------------------------------------------------- 점수 변화 감지(라인업 반복 실행에서 쓴다)
def scores_sig(sc):
    """점수 목록의 '화면에 큰 변화' 요약: 시작한 경기 id 와 끝난 경기 id. 이게 바뀌면 update.yml 을 깨워 기록·순위를 갱신한다."""
    started = sorted(str(x["id"]) for x in sc or [] if x.get("gameState") not in ("FUT", "PRE", None))
    final = sorted(str(x["id"]) for x in sc or [] if x.get("gameState") in ("FINAL", "OFF"))
    return "%s|%s" % (",".join(started), ",".join(final))
