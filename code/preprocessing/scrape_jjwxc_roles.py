#!/usr/bin/env python3
"""Scrape lead roles from each novel's JJWXC page.

The analysis uses the final labels in data/final_roles.csv, which come from 
a combination of automatic labels and manual cross-checking, but this script is 
kept for reference.

For each novel in data/{bg,bl}_metadata.csv we resolve its jjwxc novelid (by title+author
search), fetch onebook.php, and parse the character relation widget:

    <span class="role_icon_out"><img alt="主角" class="role_icon"></span>
    <span class="role_pic_frame">
      <span class="role_pic"><span class="role_pic_1">          <- gender code
        <img alt="视角" class="main_view_img">                  <- POV marker
        <div class="character_name ...">魏无羡（魏婴）</div>
      </span></span></span>
    <span><img src=".../relation_right_to_left.png" class="relation_icon"></span>
    <span class="role_pic_frame">... 蓝忘机（蓝湛） ...</span>

Role assignment
---------------
BG: the gender code alone decides it (role_pic_1=男, role_pic_2=女), so
    male_lead/female_lead comes straight off the page.

BL: both leads are 男, so direction comes from the arrow, which points
    攻 -> 受 (checked on 天官赐福, 魔道祖师, 死亡万花筒, 剑名不奈何):
        relation_right_to_left  =>  the RIGHT character is 攻
        relation_left_to_right  =>  the LEFT  character is 攻

Authors misuse the arrow (全世界都在等我们分手 points it the wrong way), so
each BL assignment is checked against other signals, in priority order:

    1. explicit （攻）/（受） in the character name
    2. a 文案 CP string, e.g. "清冷学霸受X…总裁攻"
    3. the arrow
    4. corroboration: 文章类型 主受/主攻 with the 视角 POV marker; the CP name
       in 其它 (攻 first, e.g. 忘羡, 花怜); 攻/受 descriptors near a name in
       the synopsis

Disagreements are flagged for manual review, as is a CP string whose sides
cannot be tied to a character name (`synopsis_cp_untied`). BG gender icons are
also sometimes reversed on the page (白日梦我 tags 沈倦 as 女).

Pages are cached under $WEBNOVELS_TEXT_DIR/jjwxc/. Only search.php needs a
session cookie, read from $JJWXC_COOKIE or a JJWXC_COOKIE= line in .env.

Writes output/jjwxc_roles/characters.csv (one row per character) and
flags.csv (novels needing a manual check).

    python code/preprocessing/scrape_jjwxc_roles.py              # all bg+bl novels
    python code/preprocessing/scrape_jjwxc_roles.py --genre bl --limit 10
    python code/preprocessing/scrape_jjwxc_roles.py --parse-only # re-parse the cache, no network
"""

import argparse
import json
import os
import random
import re
import sys
import time
import urllib.parse
from pathlib import Path

import pandas as pd
import requests
from bs4 import BeautifulSoup

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fw_core import BASE, TEXT_DIR, load_novels  # noqa: E402

CACHE     = TEXT_DIR / 'jjwxc'
PAGES     = CACHE / 'pages'
IDMAP_FP  = CACHE / 'novelid_map.json'
OUTDIR    = BASE / 'output' / 'jjwxc_roles'

UA = ('Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 '
      '(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36')
MIN_DELAY, MAX_DELAY = 2.0, 3.5
# Search backends rate-limit sooner than novel pages (jjwxc after ~100
# lookups; DuckDuckGo answers HTTP 202), so searches are spaced further apart.
SEARCH_DELAY = 25.0
# Stop searching after this many consecutive titles refused by every backend.
THROTTLE_LIMIT = 8
MAX_RETRIES = 3

GENDER = {'1': '男', '2': '女', '3': '其他', '0': '未知'}


# ---------------------------------------------------------------------------
# Fetching
# ---------------------------------------------------------------------------

LOGIN_WALL = 'my.jjwxc.net/login.php'


def load_cookie():
    """Session cookie from $JJWXC_COOKIE, or a JJWXC_COOKIE= line in .env."""
    ck = os.environ.get('JJWXC_COOKIE', '').strip()
    if ck:
        return ck
    env = BASE / '.env'
    if env.exists():
        for line in env.read_text().splitlines():
            if line.strip().startswith('JJWXC_COOKIE='):
                return line.split('=', 1)[1].strip().strip('"\'')
    return ''


class Fetcher:
    """Rate-limited, retrying, disk-cached GET returning gb18030-decoded text."""

    def __init__(self, dry_run=False, cookie=''):
        """Open a session, with the cookie attached if there is one."""
        self.s = requests.Session()
        self.s.headers.update({'User-Agent': UA})
        if cookie:
            self.s.headers['Cookie'] = cookie
            self.s.headers['Referer'] = 'http://www.jjwxc.net/'
        self.has_cookie = bool(cookie)
        self.dry_run = dry_run
        self.n_requests = 0
        self.login_walls = 0
        self.throttled = 0

    def _sleep(self):
        """Wait for the default delay between requests."""
        time.sleep(random.uniform(MIN_DELAY, MAX_DELAY))

    def get(self, url, delay=None, retries=MAX_RETRIES, encoding='gb18030'):
        """GET with a pre-request delay (`delay` overrides the default pacing).

        Rate-limit responses (jjwxc's short login redirect, DuckDuckGo's HTTP
        202) return None at once; a later --only-missing pass retries them.
        """
        if self.dry_run:
            raise RuntimeError(f'--parse-only but page not cached: {url}')
        for attempt in range(1, retries + 1):
            try:
                if delay is not None:
                    time.sleep(delay * random.uniform(0.8, 1.2))
                else:
                    self._sleep()
                r = self.s.get(url, timeout=30)
                self.n_requests += 1
                if r.status_code == 200:
                    text = r.content.decode(encoding, errors='replace')
                    if LOGIN_WALL in text and len(text) < 400:
                        self.login_walls += 1
                        return None          # jjwxc rate limiter; give up now
                    return text
                if r.status_code == 202:
                    self.throttled += 1
                    return None              # DuckDuckGo rate limiter
                print(f'    HTTP {r.status_code} (attempt {attempt}) {url[:90]}')
            except Exception as e:
                print(f'    {type(e).__name__}: {e} (attempt {attempt})')
            time.sleep(3 * attempt)          # backoff
        return None

    def page(self, novelid):
        """onebook.php page, from disk cache when available."""
        fp = PAGES / f'{novelid}.html'
        if fp.exists():
            return fp.read_bytes().decode('gb18030', errors='replace')
        html = self.get(f'http://www.jjwxc.net/onebook.php?novelid={novelid}')
        if html:
            fp.parent.mkdir(parents=True, exist_ok=True)
            fp.write_bytes(html.encode('gb18030', errors='replace'))
        return html


TITLE_RE  = re.compile(r'<h1[^>]*itemprop="name"[^>]*>\s*<span[^>]*>([^<]+)')
AUTHOR_RE = re.compile(r'itemprop="author"[^>]*>([^<]+)')


def page_identity(html):
    """(title, author) as the novel page itself declares them."""
    t = TITLE_RE.search(html)
    a = AUTHOR_RE.search(html)
    return (t.group(1).strip() if t else None,
            a.group(1).strip() if a else None)


def _search_jjwxc(fetcher, title, author):
    """jjwxc's own search; rate-limited to roughly 100 lookups per session."""
    kw = urllib.parse.quote(title.encode('gb18030'))
    html = fetcher.get(f'http://www.jjwxc.net/search.php?kw={kw}&t=1&p=1',
                       delay=SEARCH_DELAY, retries=1)
    if not html:
        return None
    for block in re.findall(r'<tr[^>]*>(.*?)</tr>', html, re.S):
        m = re.search(r'onebook\.php\?novelid=(\d+)', block)
        if not m:
            continue
        text = re.sub(r'<[^>]+>', ' ', block)
        if title in text and author in text:
            return m.group(1)
    return None


def _search_ddg(fetcher, title, author):
    """Fallback: DuckDuckGo site: query. Candidates are verified against
    onebook.php in resolve_novelid."""
    q = urllib.parse.quote(f'site:jjwxc.net {title} {author}')
    html = fetcher.get(f'https://html.duckduckgo.com/html/?q={q}',
                       delay=SEARCH_DELAY, retries=1, encoding='utf-8')
    if not html:
        return []
    ids = [x or y for x, y in
           re.findall(r'novelid%3D(\d+)|novelid=(\d+)', html)]
    seen, out = set(), []
    for i in ids:                       # preserve rank order, dedupe
        if i not in seen:
            seen.add(i)
            out.append(i)
    return out[:5]


def resolve_novelid(fetcher, title, author, idmap):
    """Resolve title+author -> novelid, verifying against the novel page itself.

    A candidate is accepted only if onebook.php reports exactly this title and
    author; many JJWXC titles are shared between different novels.
    """
    if title in idmap and idmap[title]:
        return idmap[title]

    candidates = []
    hit = _search_jjwxc(fetcher, title, author)
    if hit:
        candidates.append(hit)
    if not candidates:
        candidates = _search_ddg(fetcher, title, author)

    verified = None
    for nid in candidates:
        html = fetcher.page(nid)
        if not html:
            continue
        pt, pa = page_identity(html)
        if pt == title and pa == author:
            verified = nid
            break
        print(f'    rejected {nid}: page says {pt!r}/{pa!r}')

    idmap[title] = verified
    IDMAP_FP.parent.mkdir(parents=True, exist_ok=True)
    IDMAP_FP.write_text(json.dumps(idmap, ensure_ascii=False, indent=1))
    return verified


# ---------------------------------------------------------------------------
# Page parsing
# ---------------------------------------------------------------------------

NAME_ROLE_RE = re.compile(r'[（(]\s*(攻|受)\s*[)）]')


def parse_page(html):
    """Extract the character widget, synopsis and metadata from onebook.php."""
    soup = BeautifulSoup(html, 'lxml')

    intro_el = soup.find('div', id='novelintro')
    synopsis = intro_el.get_text('\n', strip=True) if intro_el else ''

    # lxml splits the page's malformed div.smallreadbody into separate
    # subtrees, so the widget is found by scanning the whole document in order.
    body = soup

    def _is_marker(tag):
        """True for a role icon, relation arrow or character frame."""
        cls = tag.get('class') or []
        if tag.name == 'img' and ('relation_icon' in cls or 'role_icon' in cls):
            return True
        return tag.name == 'span' and 'role_pic_frame' in cls

    seq, group = [], None
    for el in body.find_all(_is_marker):
        cls = el.get('class') or []
        if el.name == 'img' and 'role_icon' in cls:
            group = el.get('alt')                       # 主角 / 配角
        elif el.name == 'img' and 'relation_icon' in cls:
            src = el.get('src') or ''
            if 'right_to_left' in src:
                seq.append({'kind': 'arrow', 'dir': 'right_to_left'})
            elif 'left_to_right' in src:
                seq.append({'kind': 'arrow', 'dir': 'left_to_right'})
        else:
            name_el = el.find('div', class_='character_name')
            if not name_el:
                continue
            pic = el.find('span', class_=re.compile(r'role_pic_\d'))
            gcode = '0'
            if pic:
                gm = re.search(r'role_pic_(\d)', ' '.join(pic.get('class')))
                if gm:
                    gcode = gm.group(1)
            raw = name_el.get_text(strip=True)
            lbl = NAME_ROLE_RE.search(raw)
            seq.append({
                'kind':   'char',
                'group':  group,
                'raw':    raw,
                'name':   re.split(r'[（(]', raw)[0].strip(),
                'gender': GENDER.get(gcode, '未知'),
                'gcode':  gcode,
                'pov':    el.find('img', class_='main_view_img') is not None,
                'label':  lbl.group(1) if lbl else None,
            })

    # 其它 / 一句话简介 sit in sibling spans after the widget
    def _span_after(prefix):
        """Text following `prefix` in the first span that starts with it."""
        for sp in body.find_all('span'):
            t = sp.get_text(strip=True)
            if t.startswith(prefix):
                return t[len(prefix):].strip()
        return ''

    other = _span_after('其它：')
    oneline = _span_after('一句话简介：')

    ctype = ''
    m = re.search(r'文章类型[:：]\s*</span>\s*([^<]+)', html)
    if m:
        ctype = m.group(1).strip()

    return {'seq': seq, 'synopsis': synopsis, 'other': other,
            'oneline': oneline, 'ctype': ctype}


# ---------------------------------------------------------------------------
# Cross-check signals
# ---------------------------------------------------------------------------

CP_X_RE = re.compile(r'([一-鿿]{2,4})\s*[×xX✕✖*]\s*([一-鿿]{2,4})')


def _name_keys(ch):
    """Name plus any parenthetical alias, minus bare 攻/受 labels."""
    keys = [ch['name']]
    for a in re.findall(r'[（(]([^）)]*)[）)]', ch['raw']):
        a = a.strip()
        if a and a not in ('攻', '受'):
            keys.append(a)
    return [k for k in keys if len(k) >= 2]


def signal_explicit(a, b):
    """（攻）/（受） printed in the character names themselves."""
    if a['label'] == '攻' or b['label'] == '受':
        return a['name'], 'explicit'
    if b['label'] == '攻' or a['label'] == '受':
        return b['name'], 'explicit'
    return None, None


def signal_arrow(a, b, arrow):
    """Arrow points 攻 -> 受."""
    if arrow == 'right_to_left':
        return b['name'], 'arrow'        # right char is 攻
    if arrow == 'left_to_right':
        return a['name'], 'arrow'        # left char is 攻
    return None, None


def signal_pov_category(a, b, category):
    """文章类型 主受/主攻 tells us the role of the 视角 (POV) character.

    `category` is the 作品类型 string from the metadata, e.g.
    "原创-纯爱-近代现代-悬疑-主受". 互攻/不明 carry no constraint.
    """
    pov = a if a['pov'] else (b if b['pov'] else None)
    if pov is None:
        return None, None
    other = b if pov is a else a
    if category.endswith('主受'):
        return other['name'], 'pov+主受'   # POV is 受, so the other is 攻
    if category.endswith('主攻'):
        return pov['name'], 'pov+主攻'
    return None, None


def signal_cp_name(a, b, other):
    """CP name convention puts 攻 first (忘羡 = 蓝忘机 + 魏无羡)."""
    if not other:
        return None, None
    cp = re.split(r'[，,、\s]', other)[0].strip()
    if len(cp) != 2:
        return None, None
    ka, kb = ''.join(_name_keys(a)), ''.join(_name_keys(b))
    if cp[0] in ka and cp[1] in kb and cp[0] not in kb and cp[1] not in ka:
        return a['name'], 'cp_name'
    if cp[0] in kb and cp[1] in ka and cp[0] not in ka and cp[1] not in kb:
        return b['name'], 'cp_name'
    return None, None


# A 文案 CP string such as "清冷学霸受X酷哥哥禁欲超A科研总裁攻" states the roles:
# each side ends in 攻 or 受, separated by X/×/✕/✖, & or vs. Descriptors can
# run long (破云 has ~24 characters before 受), hence the 60-character cap.
CP_SEP = r'(?:[×xX✕✖&＆/／]|vs|VS|Vs)'
CP_ROLE_RE = re.compile(
    r'([^\s，,。！？\n]{2,60}?)(攻|受)\s*' + CP_SEP + r'\s*([^\s，,。！？\n]{2,60}?)(攻|受)')


def signal_synopsis_cp(a, b, text):
    """Explicit 受X攻 / 攻X受 descriptor string in the 文案.

    Returns (gong_name, source, untied); `untied` is True when the string
    states the roles but neither side matches a character name.
    """
    if not text:
        return None, None, False
    ka, kb = _name_keys(a), _name_keys(b)
    for lhs, lrole, rhs, rrole in CP_ROLE_RE.findall(text):
        if lrole == rrole:
            continue
        gong_side = lhs if lrole == '攻' else rhs
        shou_side = rhs if lrole == '攻' else lhs
        a_gong = any(k in gong_side for k in ka)
        b_gong = any(k in gong_side for k in kb)
        a_shou = any(k in shou_side for k in ka)
        b_shou = any(k in shou_side for k in kb)
        if (a_gong or b_shou) and not (b_gong or a_shou):
            return a['name'], 'synopsis_cp', False
        if (b_gong or a_shou) and not (a_gong or b_shou):
            return b['name'], 'synopsis_cp', False
        return None, None, True          # roles stated, names not matchable
    return None, None, False


def signal_synopsis(a, b, text):
    """A×B ordering, or 攻/受 appearing next to a character's name."""
    if not text:
        return None, None
    ka, kb = _name_keys(a), _name_keys(b)

    for left, right in CP_X_RE.findall(text):
        la = any(k in left or left in k for k in ka)
        rb = any(k in right or right in k for k in kb)
        lb = any(k in left or left in k for k in kb)
        ra = any(k in right or right in k for k in ka)
        if la and rb:
            return a['name'], 'synopsis_×'
        if lb and ra:
            return b['name'], 'synopsis_×'

    def near(keys):
        """The roles (攻, 受) mentioned within 12 characters of any key."""
        got = set()
        for k in keys:
            for m in re.finditer(re.escape(k), text):
                w = text[max(0, m.start() - 12): m.end() + 12]
                if '攻' in w:
                    got.add('攻')
                if '受' in w:
                    got.add('受')
        return got

    ga, gb = near(ka), near(kb)
    if ga == {'攻'} and gb != {'攻'}:
        return a['name'], 'synopsis_descriptor'
    if gb == {'攻'} and ga != {'攻'}:
        return b['name'], 'synopsis_descriptor'
    if ga == {'受'} and gb != {'受'}:
        return b['name'], 'synopsis_descriptor'
    if gb == {'受'} and ga != {'受'}:
        return a['name'], 'synopsis_descriptor'
    return None, None


# ---------------------------------------------------------------------------
# Assignment
# ---------------------------------------------------------------------------

def assign(rec, genre, category=''):
    """Return (assignments, flags, detail) for one novel.

    `category` comes from the metadata (作品类型), which carries the
    主受/主攻/互攻/不明 marker used by the POV cross-check.
    """
    chars = [c for c in rec['seq'] if c['kind'] == 'char']
    leads = [c for c in chars if c['group'] == '主角']
    flags, detail = [], {}

    if len(leads) != 2:
        flags.append(f'lead_count={len(leads)}')
        return {}, flags, detail

    # left/right order, and the arrow between them (if any)
    idx = [i for i, e in enumerate(rec['seq']) if e['kind'] == 'char'
           and e['group'] == '主角']
    a, b = leads[0], leads[1]
    arrow = next((e['dir'] for e in rec['seq'][idx[0] + 1: idx[1]]
                  if e['kind'] == 'arrow'), None)
    detail['arrow'] = arrow or ''
    detail['pov'] = next((c['name'] for c in leads if c['pov']), '')

    if genre == 'bg':
        g = {c['gender'] for c in leads}
        if g != {'男', '女'}:
            flags.append(f'bg_genders={sorted(g)}')
            return {}, flags, detail
        out = {c['name']: ('male_lead' if c['gender'] == '男' else 'female_lead')
               for c in leads}
        return out, flags, detail

    # ---- BL ----
    if {c['gender'] for c in leads} != {'男'}:
        flags.append(f"bl_genders={sorted({c['gender'] for c in leads})}")

    blurb = '\n'.join([rec['synopsis'], rec['oneline'], rec['other']])

    votes = {}
    for fn, args in [(signal_explicit, (a, b)),
                     (signal_arrow, (a, b, arrow)),
                     (signal_pov_category, (a, b, category)),
                     (signal_cp_name, (a, b, rec['other'])),
                     (signal_synopsis, (a, b, blurb))]:
        gong, src = fn(*args)
        if gong:
            votes[src] = gong

    # the 文案 CP string outranks everything except an explicit （攻）/（受）
    cp_gong, cp_src, cp_untied = signal_synopsis_cp(a, b, blurb)
    if cp_gong:
        votes[cp_src] = cp_gong
    if cp_untied:
        flags.append('synopsis_cp_untied')

    detail['votes'] = '; '.join(f'{k}={v}' for k, v in votes.items())

    if not votes:
        flags.append('no_signal')
        return {}, flags, detail

    # explicit label wins outright, then the 文案 CP string, then the arrow
    if 'explicit' in votes:
        gong, basis = votes['explicit'], 'explicit'
    elif 'synopsis_cp' in votes:
        gong, basis = votes['synopsis_cp'], 'synopsis_cp'
    elif 'arrow' in votes:
        gong, basis = votes['arrow'], 'arrow'
    else:
        gong, basis = None, 'corroborating_only'
        vals = list(votes.values())
        if len(set(vals)) == 1:
            gong = vals[0]
        flags.append('no_arrow')

    detail['basis'] = basis
    if gong is None:
        flags.append('unresolved')
        return {}, flags, detail

    disagree = {k: v for k, v in votes.items() if v != gong}
    if disagree:
        flags.append('disagree:' + ','.join(sorted(disagree)))
    if basis == 'arrow' and len(votes) == 1:
        flags.append('arrow_uncorroborated')

    shou = b['name'] if gong == a['name'] else a['name']
    return {gong: '攻', shou: '受'}, flags, detail


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def main():
    """Scrape or re-parse every novel and write characters.csv and flags.csv."""
    ap = argparse.ArgumentParser()
    global SEARCH_DELAY
    ap.add_argument('--genre', choices=['bg', 'bl'])
    ap.add_argument('--limit', type=int)
    ap.add_argument('--parse-only', action='store_true')
    ap.add_argument('--search-delay', type=float, default=SEARCH_DELAY,
                    help='seconds between search-backend requests')
    ap.add_argument('--only-missing', action='store_true',
                    help='retry only titles with no cached novelid')
    args = ap.parse_args()

    SEARCH_DELAY = args.search_delay
    random.seed(0)
    OUTDIR.mkdir(parents=True, exist_ok=True)
    PAGES.mkdir(parents=True, exist_ok=True)

    texts = load_novels()
    if args.genre:
        texts = texts[texts.romance_genre == args.genre]

    idmap = json.loads(IDMAP_FP.read_text()) if IDMAP_FP.exists() else {}
    if args.only_missing:
        texts = texts[[t not in idmap or not idmap[t] for t in texts.title]]
        # Drop the null entries so that they are retried.
        idmap = {k: v for k, v in idmap.items() if v}
        print(f'--only-missing: {len(texts)} unresolved titles')
    if args.limit:
        texts = texts.head(args.limit)
    cookie = load_cookie()
    print('jjwxc session cookie: ' + ('present' if cookie else 'ABSENT '
          '(search.php will hit the login wall)'))
    fetcher = Fetcher(dry_run=args.parse_only, cookie=cookie)

    char_rows, flag_rows = [], []
    consecutive_throttles = 0
    for i, r in enumerate(texts.itertuples(), 1):
        title, author, genre = r.title, r.author, r.romance_genre
        print(f'[{i}/{len(texts)}] {title} ({genre})', flush=True)

        nid = idmap.get(title)
        if nid is None and not args.parse_only:
            if consecutive_throttles >= THROTTLE_LIMIT:
                print(f'    skipped — {THROTTLE_LIMIT} consecutive throttles, '
                      'backing off (rerun --only-missing later)')
                continue
            before = fetcher.throttled + fetcher.login_walls
            nid = resolve_novelid(fetcher, title, author, idmap)
            after = fetcher.throttled + fetcher.login_walls
            # every search backend refused this title -> the limiters are hot
            consecutive_throttles = 0 if nid else consecutive_throttles + (
                1 if after > before else 0)
        if not nid:
            flag_rows.append(dict(title=title, genre=genre, novelid='',
                                  flags='novelid_not_found', detail=''))
            print('    !! novelid not found')
            continue

        html = fetcher.page(nid)
        if not html:
            flag_rows.append(dict(title=title, genre=genre, novelid=nid,
                                  flags='fetch_failed', detail=''))
            continue

        category = getattr(r, 'category', '') or ''
        rec = parse_page(html)
        roles, flags, detail = assign(rec, genre, category)

        for name, role in roles.items():
            ch = next(c for c in rec['seq']
                      if c['kind'] == 'char' and c['name'] == name)
            char_rows.append(dict(
                text_name=title, genre=genre, novelid=nid, character=name,
                raw_name=ch['raw'], gender=ch['gender'],
                relationship_role=role, is_pov=ch['pov'],
                basis=detail.get('basis', 'gender' if genre == 'bg' else ''),
                arrow=detail.get('arrow', ''), category=category))

        # supporting characters recorded too, without a role
        for c in rec['seq']:
            if c['kind'] == 'char' and c['group'] == '配角':
                char_rows.append(dict(
                    text_name=title, genre=genre, novelid=nid,
                    character=c['name'], raw_name=c['raw'], gender=c['gender'],
                    relationship_role='', is_pov=c['pov'], basis='配角',
                    arrow='', category=category))

        if flags:
            flag_rows.append(dict(
                title=title, genre=genre, novelid=nid, flags='|'.join(flags),
                detail=f"votes[{detail.get('votes','')}] arrow={detail.get('arrow','')} "
                       f"pov={detail.get('pov','')} category={category} "
                       f"other={rec['other'][:40]}"))
            print(f"    FLAG {'|'.join(flags)}")

    pd.DataFrame(char_rows).to_csv(OUTDIR / 'characters.csv', index=False)
    pd.DataFrame(flag_rows).to_csv(OUTDIR / 'flags.csv', index=False)
    print(f'\nrequests made: {fetcher.n_requests}')
    if fetcher.throttled:
        print(f'!! duckduckgo throttled {fetcher.throttled}x — rerun --only-missing later')
    if fetcher.login_walls:
        print(f'!! jjwxc search walled {fetcher.login_walls}x (rate limit, not auth) '
              '— rerun --only-missing later')
    print(f'characters: {len(char_rows)}  flagged novels: {len(flag_rows)}')
    print(f'-> {OUTDIR}/characters.csv, flags.csv')


if __name__ == '__main__':
    sys.exit(main())
