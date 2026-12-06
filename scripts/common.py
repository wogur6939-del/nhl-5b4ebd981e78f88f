"""공통 도구: 요청, 안전한 저장, 하키 날짜, 팀 이름 변환. 표준 라이브러리만 쓴다."""
import json, os, time, unicodedata, urllib.request, datetime as dt

KST = dt.timezone(dt.timedelta(hours=9))
UTC = dt.timezone.utc
DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
UA = {"User-Agent": "nhl-board/1.0"}


def get_json(url, headers=None, tries=3):
    """(본문, 응답헤더) 를 돌려준다. 끝내 실패하면 RuntimeError."""
    last = None
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers={**UA, **(headers or {})})
            with urllib.request.urlopen(req, timeout=20) as r:
                return json.loads(r.read().decode("utf-8")), {k.lower(): v for k, v in r.headers.items()}
        except Exception as e:  # noqa
            last = e
            time.sleep(2 * (i + 1))
    raise RuntimeError("요청 실패: %s (%s)" % (url.split("?")[0], last))


def hockey_day(now):
    """미국 저녁 경기가 한국 시간 아침에 열리므로, UTC 10시를 하루의 경계로 삼는다."""
    return (now.astimezone(UTC) - dt.timedelta(hours=10)).date().isoformat()


def read_json(name, default=None):
    p = os.path.join(DATA, name)
    try:
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    except (FileNotFoundError, ValueError):
        return default


def write_json_safe(name, obj, validate=None):
    """검증을 통과했을 때만, 임시 파일을 거쳐 교체한다. 실패하면 기존 파일은 그대로 둔다."""
    if validate:
        err = validate(obj)
        if err:
            raise ValueError("%s 저장 거부: %s" % (name, err))
    text = json.dumps(obj, ensure_ascii=False, indent=1)
    p = os.path.join(DATA, name)
    os.makedirs(DATA, exist_ok=True)
    try:
        with open(p, encoding="utf-8") as f:
            if f.read() == text:
                return False
    except FileNotFoundError:
        pass
    tmp = p + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
    os.replace(tmp, p)
    return True


def kst_iso(utc_iso):
    d = dt.datetime.fromisoformat(utc_iso.replace("Z", "+00:00"))
    return d.astimezone(KST).isoformat(timespec="seconds")


def parse_utc(utc_iso):
    return dt.datetime.fromisoformat(utc_iso.replace("Z", "+00:00"))


def _norm(s):
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()
    return " ".join(s.replace(".", "").split())


_T = {"ANA": "Anaheim Ducks", "BOS": "Boston Bruins", "BUF": "Buffalo Sabres", "CGY": "Calgary Flames",
      "CAR": "Carolina Hurricanes", "CHI": "Chicago Blackhawks", "COL": "Colorado Avalanche",
      "CBJ": "Columbus Blue Jackets", "DAL": "Dallas Stars", "DET": "Detroit Red Wings",
      "EDM": "Edmonton Oilers", "FLA": "Florida Panthers", "LAK": "Los Angeles Kings",
      "MIN": "Minnesota Wild", "MTL": "Montreal Canadiens", "NSH": "Nashville Predators",
      "NJD": "New Jersey Devils", "NYI": "New York Islanders", "NYR": "New York Rangers",
      "OTT": "Ottawa Senators", "PHI": "Philadelphia Flyers", "PIT": "Pittsburgh Penguins",
      "SJS": "San Jose Sharks", "SEA": "Seattle Kraken", "STL": "St Louis Blues",
      "TBL": "Tampa Bay Lightning", "TOR": "Toronto Maple Leafs", "UTA": "Utah Mammoth",
      "VAN": "Vancouver Canucks", "VGK": "Vegas Golden Knights", "WSH": "Washington Capitals",
      "WPG": "Winnipeg Jets", "ARI": "Arizona Coyotes"}
NAME2TRI = {_norm(v): k for k, v in _T.items()}
NAME2TRI[_norm("Utah Hockey Club")] = "UTA"


def tricode(team_name):
    return NAME2TRI.get(_norm(team_name))
