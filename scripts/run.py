"""10분마다 실행. 오늘 경기 일정을 보고 할 일만 한다.
 - 하루가 바뀌면: 어제 경기 채점(기록) -> 오늘 일정으로 predictions 새로 만들기
 - 경기 시간대: NHL 점수를 받아 live_scores.json 갱신, 끝난 경기 채점
 - 배당: 하루 2번만(아침 1회, 첫 경기 1~2시간 전 1회), 남은 한도 50 미만이면 멈춤
일정을 못 받으면 아무 파일도 건드리지 않고 오류로 끝난다(기존 데이터 유지)."""
import os, sys, datetime as dt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C
import predict as P
import board as B
import bet_engine as BE

SCHED = "https://api-web.nhle.com/v1/schedule/%s"
SCORE = "https://api-web.nhle.com/v1/score/%s"
ODDS = ("https://api.the-odds-api.com/v4/sports/icehockey_nhl/odds/?regions=us&markets=h2h,spreads,totals"
        "&oddsFormat=decimal&dateFormat=iso&apiKey=%s")
EVODDS = ("https://api.the-odds-api.com/v4/sports/icehockey_nhl/events/%s/odds?regions=us&markets=team_totals"
          "&oddsFormat=decimal&dateFormat=iso&apiKey=%s")
MIN = dt.timedelta(minutes=1)


# ---------- 일정 / 점수 ----------
DAYS = 3          # 오늘 포함 앞으로 보여 줄 경기일 수 (오늘 + 내일 + 모레)


def fetch_schedule(day, n=DAYS):
    """day 부터 n 개 경기일의 일정. 한 번 호출로 일주일치가 온다."""
    j, _ = C.get_json(SCHED % day)
    end = (dt.date.fromisoformat(day) + dt.timedelta(days=n - 1)).isoformat()
    games = []
    for wk in j.get("gameWeek", []):
        d = wk.get("date")
        if not d or d < day or d > end:
            continue
        for g in wk.get("games", []):
            games.append({"id": str(g["id"]), "date": d, "start_utc": g["startTimeUTC"],
                          "home": g["homeTeam"]["abbrev"], "away": g["awayTeam"]["abbrev"]})
    return games


def fetch_scores(day):
    j, _ = C.get_json(SCORE % day)
    out = []
    for g in j.get("games", []):
        out.append({"id": g["id"], "gameState": g.get("gameState"), "gameType": g.get("gameType"), "startTimeUTC": g.get("startTimeUTC"),
                    "awayTeam": {"abbrev": g["awayTeam"]["abbrev"], "score": g["awayTeam"].get("score", 0)},
                    "homeTeam": {"abbrev": g["homeTeam"]["abbrev"], "score": g["homeTeam"].get("score", 0)},
                    "period": g.get("period"), "periodDescriptor": g.get("periodDescriptor"),
                    "clock": g.get("clock"), "gameOutcome": g.get("gameOutcome")})
    return out


def is_final(g):
    return g.get("gameState") in ("FINAL", "OFF")


# ---------- 예측 파일 ----------
def skeleton(day, sched):
    return [{"id": g["id"], "date": g.get("date") or day, "start_kst": C.kst_iso(g["start_utc"]), "home": g["home"], "away": g["away"],
             "m": None, "picks": [], "full": None, "odds": None} for g in sched]


def build_predictions(day, sched, now):
    games = skeleton(day, sched)
    got = P.run(day, games)
    return {"date": day, "generated_at": now.astimezone(C.KST).isoformat(timespec="seconds"),
            "model": {"name": "최종 모델 v1" if got else "예측 준비 중"}, "games": got or games}


def attach_model(pred):
    """predict_job 이 만든 data/model_preds.json 의 확률·픽을 경기에 붙인다 (경기 id 로 맞춤). 바뀌면 True.
    라인업 확정 후 모델(full)은 lineup_job 이 만든 data/full_preds.json 에서 '확정'인 것만 붙인다(예상 명단 계산값은 붙이지 않음)."""
    mp = C.read_json("model_preds.json") or {}
    gs = mp.get("games") or {}
    fp = (C.read_json("full_preds.json") or {}).get("games") or {}
    changed = False
    for g in pred["games"]:
        x = gs.get(str(g["id"]))
        if not x or not x.get("m"):
            continue
        full = x.get("full")
        f = fp.get(str(g["id"]))
        if f and f.get("confirmed") and f.get("m"):
            full = {"m": f["m"], "picks": f.get("picks") or [], "src": f.get("src"), "at": f.get("at")}
        for k, v in (("m", x.get("m")), ("picks", x.get("picks")), ("full", full)):
            if g.get(k) != v:
                g[k] = v
                changed = True
    if pred.get("model", {}).get("name") != "최종 모델 v1" and gs:
        pred["model"] = {"name": "최종 모델 v1"}
        changed = True
    return changed


def sync_missing(pred, sched, day):
    have = {g["id"] for g in pred["games"]}
    add = [g for g in skeleton(day, sched) if g["id"] not in have]
    pred["games"].extend(add)
    return bool(add)


def valid_pred(o):
    if not isinstance(o, dict) or not isinstance(o.get("games"), list) or not o.get("date"):
        return "predictions 형식 오류"
    return None


# ---------- 채점 ----------
def outcome_of(g, x):
    a, h = x["awayTeam"]["score"], x["homeTeam"]["score"]
    lp = (x.get("gameOutcome") or {}).get("lastPeriodType", "REG")
    reg = lp == "REG"
    ha = h - 1 if lp == "SO" and h > a else h   # 슛아웃 득점은 득점 계산에서 뺀다
    aa = a - 1 if lp == "SO" and a > h else a
    o = {"two:home": h > a, "two:away": a > h, "three:home": reg and h > a, "three:away": reg and a > h,
         "three:draw": not reg, "t25:home": ha > 2.5, "t25:away": aa > 2.5, "t35:home": ha > 3.5, "t35:away": aa > 3.5}
    dog = ((g.get("m") or {}).get("dog") or {}).get("team")
    if dog:
        o["dog:dog"] = (ha + 1.5 > aa) if dog == g["home"] else (aa + 1.5 > ha)
    return o


def pick_odds(g, mk, key):
    o = g.get("odds") or {}
    if mk == "two" and o.get("two"):
        return o["two"].get(key)
    if mk == "dog" and o.get("dog"):
        d = o["dog"]
        if d.get("odds") is not None:
            return d["odds"]
        team = ((g.get("m") or {}).get("dog") or {}).get("team")
        return d.get("home" if team == g.get("home") else "away") if team else None
    if mk in ("t25", "t35") and o.get(mk):
        return o[mk].get(key)
    return None


def new_hist():
    return {"generated_at": None,
            "log": {"summary": {"note": "기록이 쌓이는 중입니다. 경기 전에 저장한 AI 픽을 경기 결과와 맞춰 봅니다."}, "games": []}}


BASE = {"two": .52, "three": .40, "t25": .603, "t35": .62, "dog": .667}   # 시장별 기준선(시험 때 본 값)


def mark_top(ai, n=2):
    """AI 픽이 3개 이상이면 '시장 기준선 대비 확률이 가장 높은 2개'에 top 표시."""
    if len(ai) <= n:
        return
    rank = sorted(ai, key=lambda p: (p.get("p") or 0) - BASE.get(p["mk"], .5), reverse=True)
    for p in rank[:n]:
        p["top"] = True


def settle(pred, hist, scores):
    """끝난 경기를 기록에 넣는다(이미 있으면 건너뜀). 바뀌었으면 True."""
    log = hist["log"]
    done = {g["id"] for g in log["games"]}
    by_id = {str(x["id"]): x for x in scores}
    changed = False
    for g in pred["games"]:
        x = by_id.get(g["id"])
        if not x or not is_final(x) or g["id"] in done:
            continue
        out = outcome_of(g, x)
        picks = (g.get("full") or {}).get("picks") or g.get("picks") or []
        ai = []
        for p in picks:
            k = "%s:%s" % (p["mk"], p["key"])
            odds = pick_odds(g, p["mk"], p["key"])
            if k in out:
                ai.append({"mk": p["mk"], "key": p["key"], "label": p["label"], "p": p.get("p"),
                           "odds": odds, "res": "win" if out[k] else "lose"})
        mark_top(ai)
        log["games"].append({"id": g["id"], "date": g["date"], "match": "%s @ %s" % (g["away"], g["home"]),
                             "ai": ai, "outcome": out, **B.final_fields(g, x)})
        changed = True
    if changed:
        log["summary"]["n_games"] = len(log["games"])
        res = [p["res"] for gg in log["games"] for p in gg["ai"]]
        log["summary"]["hit_model"] = (res.count("win") / len(res)) if res else None
    return changed


# ---------- 배당 ----------
def _avg(xs):
    return round(sum(xs) / len(xs), 2) if xs else None


def consensus(ev):
    """여러 북메이커 값을 평균. two=승패, dog=+1.5 핸디캡(홈/원정 각각), total=경기 총득점 기준선."""
    h, a = [], []
    dh, da = [], []
    tot = {}
    for b in ev.get("bookmakers", []):
        for m in b.get("markets", []):
            k = m.get("key")
            outs = m.get("outcomes", [])
            if k == "h2h":
                pr = {o.get("name"): o.get("price") for o in outs}
                ho, ao = pr.get(ev.get("home_team")), pr.get(ev.get("away_team"))
                if ho and ao and ho > 1 and ao > 1:
                    h.append(ho)
                    a.append(ao)
            elif k == "spreads":
                for o in outs:
                    if o.get("point") == 1.5 and (o.get("price") or 0) > 1:
                        (dh if o.get("name") == ev.get("home_team") else da).append(o["price"])
            elif k == "totals":
                ov = {o.get("name"): o for o in outs}
                o_, u_ = ov.get("Over"), ov.get("Under")
                if o_ and u_ and o_.get("point") == u_.get("point") and (o_.get("price") or 0) > 1 and (u_.get("price") or 0) > 1:
                    tot.setdefault(o_["point"], []).append((o_["price"], u_["price"]))
    out = {"two": (_avg(h), _avg(a), len(h)) if h else None, "dog": None, "total": None}
    if dh or da:
        out["dog"] = {"home": _avg(dh), "away": _avg(da), "odds": None, "line": 1.5}
    if tot:
        pt = max(tot, key=lambda x: len(tot[x]))
        v = tot[pt]
        out["total"] = {"line": pt, "over": _avg([x[0] for x in v]), "under": _avg([x[1] for x in v])}
    return out


def odds_due(state, first_start, now):
    """하루 2번(호출 한도 때문에 더 늘리지 않는다).
    "roll": 일자가 바뀐 뒤 첫 업데이트 때 기본 배당만(내일·모레 경기 배당이 올라와 있으면 같이 들어옴).
    "pre" : 그 날 첫 경기 4시간 전부터(놓쳤으면 그 뒤 처음 실행 때) 기본 배당 + 오늘 경기 팀 득점 배당.
    이미 받았거나 해당 없으면 None. pre 를 받으면 roll 도 받은 것으로 친다."""
    if state.get("odds_pre"):
        return None
    if now >= first_start - 240 * MIN:
        return "pre"
    if state.get("odds_roll") or state.get("odds_calls"):   # 옛 형식(하루 1번)으로 받아 둔 날도 roll 로 친다
        return None
    return "roll"


def team_totals(ev):
    """경기별 팀 득점 기준선과 오버/언더 평균. 홈/원정 각각 가장 많은 북메이커가 낸 기준선을 쓴다."""
    acc = {"home": {}, "away": {}}
    for b in ev.get("bookmakers", []):
        for m in b.get("markets", []):
            if m.get("key") != "team_totals":
                continue
            bk = {}
            for o in m.get("outcomes", []):
                side = "home" if o.get("description") == ev.get("home_team") else "away" if o.get("description") == ev.get("away_team") else None
                if side and o.get("point") is not None and (o.get("price") or 0) > 1 and o.get("name") in ("Over", "Under"):
                    bk.setdefault((side, o["point"]), {})[o["name"]] = o["price"]
            for (side, pt), v in bk.items():
                if "Over" in v and "Under" in v:
                    acc[side].setdefault(pt, []).append((v["Over"], v["Under"]))
    out = {}
    for side, d in acc.items():
        if d:
            pt = max(d, key=lambda x: len(d[x]))
            out[side] = {"line": pt, "over": _avg([x[0] for x in d[pt]]), "under": _avg([x[1] for x in d[pt]])}
    return out or None


def tt_slot(tt, line):
    """우리 시장(팀 2.5 / 3.5 초과) 칸 채우기: 기준선이 정확히 맞을 때만."""
    if not tt:
        return None
    r = {side: (tt[side]["over"] if side in tt and tt[side]["line"] == line else None) for side in ("home", "away")}
    return r if any(v is not None for v in r.values()) else None


def fetch_odds(pred, state, now, key, kind="pre"):
    """kind="roll": 기본 배당만(3). kind="pre": 기본 배당(3) + 오늘 경기 팀 득점 배당(경기당 1)."""
    j, hdr = C.get_json(ODDS % key)
    left = hdr.get("x-requests-remaining")
    if left is not None:
        try:
            state["quota_left"] = int(float(left))
        except ValueError:
            pass
    by = {}                                           # (홈, 원정) -> [(시작시각, 배당)]
    for ev in j:
        c = consensus(ev)
        h, a = C.tricode(ev.get("home_team", "")), C.tricode(ev.get("away_team", ""))
        if c["two"] and h and a and ev.get("commence_time"):
            c["id"] = ev.get("id")
            by.setdefault((h, a), []).append((C.parse_utc(ev["commence_time"]), c))

    def find(g):
        st = dt.datetime.fromisoformat(g["start_kst"]).astimezone(C.UTC)
        cand = [(abs((t - st).total_seconds()), c) for t, c in by.get((g["home"], g["away"]), [])]
        cand = [x for x in cand if x[0] <= 3 * 3600]
        return min(cand, key=lambda x: x[0])[1] if cand else None

    t = now.astimezone(C.KST).isoformat(timespec="seconds")
    n = 0
    found = {}
    for g in pred["games"]:
        c = find(g)
        if c:
            found[g["id"]] = c
            two = c["two"]
            g["odds"] = {"book": "평균 %d곳" % two[2], "t": t, "two": {"home": two[0], "away": two[1]},
                         "three": None, "t25": None, "t35": None, "dog": c["dog"], "total": c["total"]}
            n += 1
    stamp = now.astimezone(C.UTC).isoformat(timespec="seconds")
    state["odds_calls"].append(stamp)
    state["odds_roll"] = state.get("odds_roll") or stamp      # pre 를 먼저 받았으면 roll 은 건너뛴 것
    if kind != "pre":
        return n
    state["odds_pre"] = stamp
    # 팀 득점 배당: 경기별 호출(경기당 1칸). 아직 시작 안 한 경기만, 한도가 50 아래로 내려가면 멈춘다.
    todo = [(g, found[g["id"]]) for g in pred["games"]
            if g["id"] in found and g["date"] == pred["date"] and found[g["id"]].get("id")
            and dt.datetime.fromisoformat(g["start_kst"]) > now]      # 오늘 경기만(미래 날짜는 한도 때문에 제외)
    tt_n = 0
    state["tt_error"] = None
    for g, c in todo:
        ql = state.get("quota_left")
        if ql is not None and ql - 1 < 50:
            break
        try:
            j2, h2 = C.get_json(EVODDS % (c["id"], key))
        except Exception as e:  # noqa
            state["tt_error"] = str(e)[:120]
            break
        left = h2.get("x-requests-remaining")
        if left is not None:
            try:
                state["quota_left"] = int(float(left))
            except ValueError:
                pass
        tt = team_totals(j2)
        if tt:
            g["odds"]["tt"] = tt
            g["odds"]["t25"] = tt_slot(tt, 2.5)
            g["odds"]["t35"] = tt_slot(tt, 3.5)
            tt_n += 1
    state["tt_games"] = tt_n
    return n


# ---------- 순위 · 휴식일 · 하루 1픽 ----------
def board_update(pred, hist, scores_now, day, now, changed, log):
    """results.json·기록·방금 받은 점수로 순위(standings.json), 휴식일(경기별 rest), 경기별 AI 픽(ai_picks.json), 기록의 점수 칸을 갱신한다."""
    results = C.read_json("results.json") or []
    if B.backfill_history(hist, results, C.read_json("model_preds.json")):
        changed["history"] = True
    finals = B.collect_finals(results, hist, scores_now, day)
    iso = now.astimezone(C.KST).isoformat(timespec="seconds")
    if finals:
        st = B.standings(finals, iso)
        old = C.read_json("standings.json") or {}
        if old.get("teams") != st["teams"]:
            C.write_json_safe("standings.json", st)
            log.append("순위 갱신(끝난 경기 %d)" % len(finals))
    if B.attach_rest(pred["games"], finals):
        changed["pred"] = True
    store = C.read_json("ai_picks.json") or {"v": 2, "generated_at": None, "games": {}}
    qe = (C.read_json("qs_early.json") or {}).get("qs")
    qf = (C.read_json("qs_full.json") or {}).get("qs")
    ch = B.update_picks(store, pred["games"], now, qe, qf, pick_odds)
    ch = B.settle_picks(store, hist) or ch
    if ch:
        store["generated_at"] = iso
        C.write_json_safe("ai_picks.json", store)
        log.append("경기별 픽 갱신")
    # AI 묶음 베팅(가상 자금): 정산 + 첫 경기 60분 전에 그 날 베팅 결정
    bm = C.read_json("bet_model.json")
    if bm:
        try:
            ch2, led = BE.step(pred, hist, now.astimezone(C.KST), bm, C.read_json("bet_ledger.json"), C.get_json, log)
            if ch2:
                led["generated_at"] = iso
                C.write_json_safe("bet_ledger.json", led)
        except Exception as e:  # noqa
            log.append("AI 베팅 건너뜀: %r" % (e,))


# ---------- 메인 ----------
def main(now=None, key=None):
    now = now or dt.datetime.now(C.UTC)
    key = key if key is not None else os.environ.get("ODDS_API_KEY", "")
    day = C.hockey_day(now)
    state = C.read_json("state.json", {})
    if state.get("day") != day:
        state = {"day": day, "odds_calls": [], "quota_left": state.get("quota_left"), "all_final": False}
    sched_all = fetch_schedule(day)                 # 실패하면 여기서 중단(아무것도 쓰지 않음)
    sched = [g for g in sched_all if g["date"] == day]
    pred = C.read_json("predictions.json")
    hist = C.read_json("history_stats.json") or new_hist()
    changed = {}
    log = []

    if not pred or not pred.get("games") and not pred.get("date"):
        pred = build_predictions(day, sched_all, now)
        changed["pred"] = True
        log.append("오늘(%s) 경기 %d개(앞으로 %d일치 %d개)로 predictions 새로 만듦" % (day, len(sched), DAYS, len(sched_all)))
    else:
        # 지난 날짜 경기: 채점해서 기록에 넣고 목록에서 뺀다
        old = [g for g in pred["games"] if g.get("date") and g["date"] < day]
        if old:
            by_date = {}
            for g in old:
                by_date.setdefault(g["date"], []).append(g)
            drop = set()
            for d, gl in sorted(by_date.items()):
                try:
                    sc = fetch_scores(d)
                    if settle({"games": gl}, hist, sc):
                        changed["history"] = True
                    done = {str(x["id"]) for x in sc if is_final(x)}
                except Exception as e:  # noqa
                    log.append("%s 채점 건너뜀: %s" % (d, e))
                    continue
                drop |= {g["id"] for g in gl if g["id"] in done or d < (dt.date.fromisoformat(day) - dt.timedelta(days=2)).isoformat()}
            if drop:
                pred["games"] = [g for g in pred["games"] if g["id"] not in drop]
                changed["pred"] = True
        if pred.get("date") != day:
            pred["date"] = day
            changed["pred"] = True
            log.append("오늘(%s) 경기 %d개(앞으로 %d일치 %d개)로 이어서 갱신" % (day, len(sched), DAYS, len(sched_all)))
            if state.get("day") == day:
                pass
        ids = {g["id"] for g in sched_all}                # 일정에서 사라진(연기·취소) 경기는 뺀다
        keep = [g for g in pred["games"] if g["id"] in ids or (g.get("date") or day) < day]
        if len(keep) != len(pred["games"]):
            pred["games"] = keep
            changed["pred"] = True
        if sync_missing(pred, sched_all, day):
            changed["pred"] = True
        # 예정 경기의 시작 시각이 바뀌었으면 맞춘다
        st = {g["id"]: g for g in sched_all}
        for g in pred["games"]:
            x = st.get(g["id"])
            if x and C.kst_iso(x["start_utc"]) != g.get("start_kst"):
                g["start_kst"] = C.kst_iso(x["start_utc"])
                changed["pred"] = True

    if attach_model(pred):
        changed["pred"] = True

    scores_now = []
    starts = sorted(C.parse_utc(g["start_utc"]) for g in sched)
    if starts:
        first, last = starts[0], starts[-1]
        # 점수
        if first - 15 * MIN <= now <= last + 4 * 60 * MIN and not state.get("all_final"):
            sc = fetch_scores(day)
            if sc:
                scores_now = sc
                lv = {"generated_at": now.astimezone(C.KST).isoformat(timespec="seconds"), "games": sc}
                C.write_json_safe("live_scores.json", lv,
                                  lambda o: None if o["games"] else "점수 목록이 비어 있음")
                if settle(pred, hist, sc):
                    changed["history"] = True
                state["all_final"] = all(is_final(x) for x in sc) and len(sc) >= len(sched)
                changed["pred"] = True               # generated_at 갱신
                log.append("점수 %d경기 갱신" % len(sc))
        # 배당
        ql = state.get("quota_left")
        kind = odds_due(state, first, now) if key and now < last else None
        if kind and not (ql is not None and ql < 50):
            try:
                n = fetch_odds(pred, state, now, key, kind)
                changed["pred"] = True
                log.append("배당 %d경기 갱신 (%s, 남은 한도 %s)" % (n, "일자 변경 후" if kind == "roll" else "첫 경기 4시간 전", state.get("quota_left")))
            except Exception as e:  # noqa
                log.append("배당 실패(기존 값 유지): %s" % e)
        if state.get("quota_left") is not None:
            pred["odds_quota_left"] = state["quota_left"]
        if P.refresh(pred, now):
            changed["pred"] = True

    # 순위·휴식일·하루 1픽·끝난 경기 정보: 실패해도 위의 핵심 작업에는 영향이 없다
    try:
        board_update(pred, hist, scores_now, day, now, changed, log)
    except Exception as e:  # noqa
        log.append("보조 계산 실패(건너뜀): %r" % (e,))

    if changed.get("pred"):
        if starts and first - 180 * MIN <= now <= last + 6 * 60 * MIN or "오늘" in " ".join(log):
            pred["generated_at"] = now.astimezone(C.KST).isoformat(timespec="seconds")
        C.write_json_safe("predictions.json", pred, valid_pred)
    if changed.get("history"):
        hist["generated_at"] = now.astimezone(C.KST).isoformat(timespec="seconds")
        C.write_json_safe("history_stats.json", hist)
    C.write_json_safe("state.json", state)
    # 처음 실행: 페이지가 읽는 파일이 없으면 빈 파일을 만든다
    if C.read_json("history_stats.json") is None:
        C.write_json_safe("history_stats.json", hist)
    if C.read_json("live_scores.json") is None:
        C.write_json_safe("live_scores.json", {"generated_at": "2000-01-01T00:00:00+09:00", "games": []})
    print(" | ".join(log) or "할 일 없음 (%s, 경기 %d개)" % (day, len(sched)))


if __name__ == "__main__":
    try:
        main()
    except Exception as e:  # noqa
        print("실패, 기존 데이터를 유지합니다: %s" % e)
        sys.exit(1)
