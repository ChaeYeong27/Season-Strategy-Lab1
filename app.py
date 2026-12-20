# =====================================================================
#  SEASONAL MARKETING STRATEGY SYSTEM
#  SPA 브랜드 시즌별 마케팅 · 상품 전략 시뮬레이션 (Streamlit 웹앱)
# ---------------------------------------------------------------------
#  데이터 : Kaggle - Customer Shopping Trends Dataset (shopping_trends_updated.csv)
#  실행   : streamlit run app.py
#  구성   : 비밀번호 → 왼쪽 메뉴로 5개 페이지 이동
#           HOME / 01 DATA / 02 INSIGHT / 03 PERSONA / 04 SIMULATOR
# =====================================================================

import base64
import hmac
import os

import altair as alt
import numpy as np
import pandas as pd
import requests
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------------------
#  0. 기본 설정 값
# ---------------------------------------------------------------------
PASSWORD = "kmis"                              # 과제 조건 : 접속 비밀번호
DATA_FILE = "shopping_trends_updated.csv"      # app.py 와 같은 폴더에 둔 기본 데이터
ACCENT = "#D6001C"                             # 강조색 (SPA 브랜드 세일 레드)
INK = "#111111"                                # 기본 글자색 (블랙)
GRAY = "#BDBDBD"                               # 보조 막대 색
UA = {"User-Agent": "SeasonStrategyLab/1.0 (Streamlit student project)"}

SEASONS = ["Spring", "Summer", "Fall", "Winter"]
SEASON_KO = {"Spring": "봄", "Summer": "여름", "Fall": "가을", "Winter": "겨울"}
SEASON_EMOJI = {"Spring": "🌸", "Summer": "☀️", "Fall": "🍂", "Winter": "❄️"}
SEASON_THEME = {   # 시즌 컨셉 문구 (전략 리포트 카피에 사용)
    "Spring": "가볍게 레이어드하는 새 출발 룩",
    "Summer": "시원하고 경쾌한 바캉스 룩",
    "Fall": "깊은 컬러와 소재로 완성하는 시즌 룩",
    "Winter": "따뜻함과 홀리데이 무드를 담은 룩",
}
SEASON_PHOTO = {   # 시즌 대표 사진 (위키백과 문서의 대표 이미지)
    "Spring": "Cherry blossom", "Summer": "Beach", "Fall": "Autumn leaf color", "Winter": "Snow",
}
AGE_GROUPS = ["18-29", "30-39", "40-49", "50-59", "60-70"]
AGE_KO = {"18-29": "20대", "30-39": "30대", "40-49": "40대", "50-59": "50대", "60-70": "60대+"}

# 상품 25종 : (한글명, 이모지, 위키백과 문서명)
ITEMS = {
    "Blouse": ("블라우스", "👚", "Blouse"),      "Sweater": ("스웨터", "🧶", "Sweater"),
    "Jeans": ("청바지", "👖", "Jeans"),          "Shirt": ("셔츠", "👔", "Shirt"),
    "Dress": ("원피스", "👗", "Dress"),          "Hoodie": ("후디", "🧥", "Hoodie"),
    "Pants": ("팬츠", "👖", "Trousers"),         "Shorts": ("반바지", "🩳", "Shorts"),
    "Skirt": ("스커트", "👗", "Skirt"),          "Socks": ("양말", "🧦", "Sock"),
    "T-shirt": ("티셔츠", "👕", "T-shirt"),      "Backpack": ("백팩", "🎒", "Backpack"),
    "Belt": ("벨트", "🪢", "Belt (clothing)"),   "Gloves": ("장갑", "🧤", "Glove"),
    "Handbag": ("핸드백", "👜", "Handbag"),      "Hat": ("모자", "👒", "Hat"),
    "Jewelry": ("주얼리", "💍", "Jewellery"),    "Scarf": ("스카프", "🧣", "Scarf"),
    "Sunglasses": ("선글라스", "🕶️", "Sunglasses"), "Boots": ("부츠", "👢", "Boot"),
    "Sandals": ("샌들", "👡", "Sandal"),         "Shoes": ("구두", "👞", "Shoe"),
    "Sneakers": ("스니커즈", "👟", "Sneakers"),  "Coat": ("코트", "🧥", "Coat (clothing)"),
    "Jacket": ("재킷", "🧥", "Jacket"),
}
CATEGORY_KO = {"Clothing": "의류", "Accessories": "액세서리", "Footwear": "신발", "Outerwear": "아우터"}

# 계절 적합도 (0~1) : 데이터는 합성 데이터라 계절감이 약하므로, 패션 MD의 상식(도메인 지식)으로 보정한다
#                     순서 = [봄, 여름, 가을, 겨울]
SEASON_FIT = {
    "Blouse": [.9, .7, .8, .4], "Sweater": [.6, .1, .9, 1.], "Jeans": [.9, .5, .9, .7],
    "Shirt": [.9, .8, .8, .5],  "Dress": [.8, 1., .6, .3],   "Hoodie": [.7, .2, .9, .8],
    "Pants": [.9, .6, .9, .7],  "Shorts": [.4, 1., .2, 0.],  "Skirt": [.9, .9, .6, .3],
    "Socks": [.5, .4, .7, .9],  "T-shirt": [.7, 1., .5, .2], "Backpack": [.8, .8, .8, .7],
    "Belt": [.7, .7, .7, .7],   "Gloves": [.2, 0., .6, 1.],  "Handbag": [.8, .8, .8, .8],
    "Hat": [.5, .9, .6, .8],    "Jewelry": [.8, .8, .8, .9], "Scarf": [.5, .1, .8, 1.],
    "Sunglasses": [.7, 1., .4, .3], "Boots": [.3, 0., .8, 1.], "Sandals": [.5, 1., .2, 0.],
    "Shoes": [.8, .7, .8, .7],  "Sneakers": [.9, .8, .8, .6], "Coat": [.5, 0., .8, 1.],
    "Jacket": [.9, .2, 1., .6],
}

# 색상 25종의 실제 색 (컬러 팔레트 스와치에 사용)
COLOR_HEX = {
    "Beige": "#E8D9B5", "Black": "#111111", "Blue": "#2B5BD7", "Brown": "#7B4B2A", "Charcoal": "#36454F",
    "Cyan": "#20C5D8", "Gold": "#D4AF37", "Gray": "#9E9E9E", "Green": "#2E9B4E", "Indigo": "#3F3D9E",
    "Lavender": "#B9A7E0", "Magenta": "#D0208C", "Maroon": "#7A1F2B", "Olive": "#708238", "Orange": "#F28C28",
    "Peach": "#F6B99A", "Pink": "#F4A6C1", "Purple": "#7D3C98", "Red": "#D7262E", "Silver": "#C0C0C0",
    "Teal": "#138A8A", "Turquoise": "#3FD0C9", "Violet": "#8F5BD6", "White": "#FFFFFF", "Yellow": "#F5D33B",
}

# 색상 한글 이름
COLOR_KO = {
    "Beige": "베이지", "Black": "블랙", "Blue": "블루", "Brown": "브라운", "Charcoal": "차콜", "Cyan": "시안",
    "Gold": "골드", "Gray": "그레이", "Green": "그린", "Indigo": "인디고", "Lavender": "라벤더", "Magenta": "마젠타",
    "Maroon": "버건디", "Olive": "올리브", "Orange": "오렌지", "Peach": "피치", "Pink": "핑크", "Purple": "퍼플",
    "Red": "레드", "Silver": "실버", "Teal": "틸", "Turquoise": "터콰이즈", "Violet": "바이올렛", "White": "화이트",
    "Yellow": "옐로",
}

# 룩북 스타일 키워드와 배경색 (시즌 · 페르소나 · 목표에 따라 붙는 키워드)
SEASON_STYLE = {"Spring": ["산뜻한", "로맨틱한"], "Summer": ["시원한", "활동적인"],
                "Fall": ["클래식한", "차분한"], "Winter": ["포근한", "우아한"]}
PERSONA_STYLE = {"heavy": "트렌디한", "value": "실용적인", "young": "힙한", "senior": "고급스러운"}
GOAL_STYLE = {"매출 극대화": "프리미엄", "신규 고객 확보": "캐주얼", "충성 고객 강화": "시그니처", "시즌 재고 소진": "베이직"}
SEASON_BG = {"Spring": "linear-gradient(135deg,#FDEDF2 0%,#FFF7E8 100%)",
             "Summer": "linear-gradient(135deg,#E1F3FF 0%,#FFFBE0 100%)",
             "Fall": "linear-gradient(135deg,#F6E9DA 0%,#EFE4D2 100%)",
             "Winter": "linear-gradient(135deg,#E6EBFA 0%,#F6F8FF 100%)"}

# 결제수단별 추천 혜택
PAY_BENEFIT = {
    "Credit Card": "카드사 제휴 무이자 할부 · 청구 할인",
    "Debit Card": "체크카드 결제 시 추가 적립",
    "PayPal": "간편결제(PayPal) 첫 결제 적립금",
    "Venmo": "간편결제(Venmo) 결제 시 캐시백",
    "Cash": "매장 현금 결제 고객 대상 다음 구매 쿠폰 증정",
    "Bank Transfer": "계좌이체 결제 시 추가 적립 · 빠른 환불 보장",
}

# 고객 페르소나 4종 (K-Means 군집분석 결과에 붙이는 이름과 설명)
PERSONAS = {
    "heavy": {"name": "트렌드 헤비 쇼퍼", "emoji": "🛍️", "color": ACCENT,
              "desc": "매주 신상품을 확인하고 사는 핵심 고객. 1년 구매액이 다른 고객의 3배 이상이에요.",
              "action": "신상품 선공개 · 구독 전용 혜택 · 무료배송"},
    "value": {"name": "실속 가성비 고객", "emoji": "🏷️", "color": "#111111",
              "desc": "한 번에 적게 쓰는 대중 고객. 고객 수가 가장 많아 객단가를 올리는 것이 숙제예요.",
              "action": "2+1 묶음 할인 · 액세서리 교차판매 · 간편결제 적립"},
    "young": {"name": "영 프리미엄 고객", "emoji": "✨", "color": "#C9A27E",
              "desc": "20~30대이면서 한 번에 많이 쓰는 고객. 트렌드에 민감하고 SNS 영향을 많이 받아요.",
              "action": "인플루언서 협업 · 시즌 한정판 · SNS 룩북"},
    "senior": {"name": "시니어 프리미엄 고객", "emoji": "💎", "color": "#C8C8C8",
               "desc": "50대 이상이면서 한 번에 많이 쓰는 고객. 품질과 소재, 편안함을 중요하게 여겨요.",
               "action": "소재·핏 강조 상세페이지 · 카드사 제휴 · 매장 픽업 혜택"},
}

# 브랜드 목표 4종 (시뮬레이터에서 선택)
GOALS = {
    "매출 극대화": {"emoji": "💰", "kpi": "객단가 · 총매출",
                 "action": "고단가 상품을 메인으로 걸고, 세트 구매 시 추가 혜택으로 객단가를 높여요."},
    "신규 고객 확보": {"emoji": "🧲", "kpi": "신규 가입 수 · 첫 구매 전환율",
                   "action": "첫 구매 쿠폰과 SNS 광고로 처음 오는 고객의 진입 장벽을 낮춰요."},
    "충성 고객 강화": {"emoji": "🤝", "kpi": "재구매율 · 구독 전환율",
                   "action": "구독 멤버십 전용 선공개와 적립 혜택으로 다시 찾아오게 만들어요."},
    "시즌 재고 소진": {"emoji": "📦", "kpi": "재고 회전율 · 판매 완료율",
                   "action": "시즌 오프 시점에 계절 적합도가 떨어지는 상품부터 단계적으로 할인해요."},
}


# ---------------------------------------------------------------------
#  1. 이미지 불러오기 (위키백과 대표 사진 → 실패하면 이모지로 대체)
# ---------------------------------------------------------------------
@st.cache_data(ttl=60 * 60 * 24, show_spinner=False)
def wiki_image(title, size=600):
    """위키백과 문서의 대표 사진 URL을 가져온다 (없거나 실패하면 None)"""
    try:
        r = requests.get("https://en.wikipedia.org/w/api.php", headers=UA, timeout=5, params={
            "action": "query", "titles": title, "prop": "pageimages", "piprop": "thumbnail",
            "pithumbsize": size, "format": "json", "redirects": 1})
        for page in r.json()["query"]["pages"].values():
            src = page.get("thumbnail", {}).get("source")
            if src and not src.lower().endswith(".svg.png"):
                return src
    except Exception:
        pass
    return None


def photo_html(title, emoji, cls="photo"):
    """사진이 있으면 <img>, 없으면 큰 이모지 박스를 돌려준다"""
    url = wiki_image(title)
    if url:
        return f'<div class="{cls}"><img src="{url}" alt="{title}"></div>'
    return f'<div class="{cls} noimg"><span>{emoji}</span></div>'


# ---------------------------------------------------------------------
#  1-2. 옷 일러스트 생성 (SVG) : 상품 종류 + 추천 컬러 + 시즌 패턴으로 말랑한 3D 느낌의 옷 그림을 직접 그린다
# ---------------------------------------------------------------------
def shade(hex_color, f):
    """색을 밝게(f>0) 또는 어둡게(f<0) 만든다"""
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    if f >= 0:
        r, g, b = (int(v + (255 - v) * f) for v in (r, g, b))
    else:
        r, g, b = (int(v * (1 + f)) for v in (r, g, b))
    return f"#{r:02x}{g:02x}{b:02x}"


def _pattern(season, c):
    """시즌별 원단 패턴 : 봄 = 꽃, 여름 = 스트라이프, 가을 = 체크, 겨울 = 니트 무늬"""
    light, dark = shade(c, 0.75), shade(c, -0.3)
    if season == "Spring":
        return (f'<pattern id="pt" width="26" height="26" patternUnits="userSpaceOnUse">'
                f'<g fill="{light}" opacity=".85"><circle cx="7" cy="7" r="2.6"/><circle cx="11" cy="7" r="2.6"/>'
                f'<circle cx="9" cy="3.6" r="2.6"/><circle cx="9" cy="10.4" r="2.6"/></g>'
                f'<circle cx="9" cy="7" r="1.6" fill="#F5D33B"/><circle cx="21" cy="20" r="1.4" fill="{light}"/></pattern>')
    if season == "Summer":
        return (f'<pattern id="pt" width="16" height="16" patternUnits="userSpaceOnUse">'
                f'<rect x="0" width="6" height="16" fill="{light}" opacity=".55"/></pattern>')
    if season == "Fall":
        return (f'<pattern id="pt" width="24" height="24" patternUnits="userSpaceOnUse">'
                f'<rect x="0" y="9" width="24" height="6" fill="{dark}" opacity=".28"/>'
                f'<rect x="9" y="0" width="6" height="24" fill="{dark}" opacity=".28"/>'
                f'<rect x="0" y="0" width="24" height="1.4" fill="{light}" opacity=".5"/>'
                f'<rect x="0" y="0" width="1.4" height="24" fill="{light}" opacity=".5"/></pattern>')
    return (f'<pattern id="pt" width="14" height="12" patternUnits="userSpaceOnUse">'
            f'<path d="M1 2 L7 8 L13 2" fill="none" stroke="{light}" stroke-width="1.6" opacity=".55"/></pattern>')


def garment_svg(item, color_hex, season="Spring", pattern=True, size=180):
    """상품(item)과 색(color_hex)으로 옷 일러스트 SVG 문자열을 만든다"""
    c = color_hex
    if c.upper() == "#FFFFFF":
        c = "#F7F7F7"          # 흰색은 외곽선이 보이도록 살짝 회색으로
    if c.upper() == "#111111":
        c = "#2E2E2E"          # 검은색은 입체감이 보이도록 살짝 밝게
    hi, lo, line = shade(c, 0.35), shade(c, -0.22), shade(c, -0.45)
    acc = "#E8C46A"            # 단추·버클 같은 금속 장식 색
    white = "#FBFBFB"
    use_pat = pattern and item in {"Blouse", "Shirt", "T-shirt", "Sweater", "Hoodie", "Dress", "Skirt",
                                   "Scarf", "Coat", "Jacket", "Shorts", "Pants", "Socks"}

    def cloth(d):
        """옷감 부분 : 그라데이션 + 시즌 패턴 + 외곽선"""
        # 같은 색의 굵은 둥근 테두리를 함께 그려서 모서리를 둥글고 통통하게 만든다
        s = f'<path d="{d}" fill="url(#gr)" stroke="url(#gr)" stroke-width="10" stroke-linejoin="round"/>'
        if use_pat:
            s += f'<path d="{d}" fill="url(#pt)"/>'
        # 옷감 전체에 '퍼프(볼록) 조명 효과'를 걸어서 말랑한 3D 느낌을 낸다
        return f'<g filter="url(#puff)">{s}</g>'

    def part(d, fill, stroke=None, w=2.2):
        if fill == "none":       # 선(스티치 · 끈 등)은 그대로 그린다
            return f'<path d="{d}" fill="none" stroke="{stroke or line}" stroke-width="{w}" stroke-linejoin="round" stroke-linecap="round"/>'
        # 면(칼라 · 주머니 · 신발 등)은 볼록 효과를 넣고 외곽선은 은은하게
        return (f'<path d="{d}" fill="{fill}" stroke="{fill}" stroke-width="6" stroke-linejoin="round" filter="url(#puff)"/>'
                f'<path d="{d}" fill="none" stroke="{stroke or line}" stroke-width="1.2" stroke-linejoin="round" opacity=".25"/>')

    def dot(x, y, r=4.2, fill=None):
        return f'<circle cx="{x}" cy="{y}" r="{r}" fill="{fill or hi}" stroke="{line}" stroke-width="1" filter="url(#bead)"/>'

    LONG = "M72 36 L128 36 L158 52 L172 140 Q163 147 152 143 L140 88 L140 168 Q100 176 60 168 L60 88 L48 143 Q37 147 28 140 L42 52 Z"
    g = ""
    if item == "T-shirt":
        g = cloth("M72 38 Q100 50 128 38 L166 58 L152 92 L138 86 L138 166 Q100 174 62 166 L62 86 L48 92 L34 58 Z")
        g += part("M80 40 Q100 62 120 40", "none", line, 4) + part("M80 40 Q100 62 120 40", "none", hi, 1.6)
    elif item == "Shirt":
        g = cloth(LONG)
        g += part("M84 36 L100 58 L92 68 L74 44 Z", white) + part("M116 36 L100 58 L108 68 L126 44 Z", white)
        g += part("M100 58 L100 170", "none", line, 1.6) + "".join(dot(100, y, 3.4, white) for y in (80, 102, 124, 146))
        g += part("M150 132 L170 128", "none", line, 1.6) + part("M50 132 L30 128", "none", line, 1.6)
    elif item == "Blouse":
        g = cloth("M72 36 L128 36 L162 50 Q176 70 166 86 L152 84 L146 150 L156 160 L140 168 Q100 176 60 168 L44 160 L54 150 L48 84 L34 86 Q24 70 38 50 Z")
        g += part("M76 38 Q88 56 100 50 Q112 56 124 38 Q118 64 100 62 Q82 64 76 38 Z", white)
        g += part("M90 62 L100 70 L110 62 L104 74 L100 70 L96 74 Z", shade(c, -0.35))
        g += part("M60 160 Q70 170 80 162 Q90 172 100 163 Q110 172 120 162 Q130 170 140 160", "none", line, 2)
    elif item == "Sweater":
        g = cloth("M70 34 L130 34 L162 50 L176 138 Q166 150 152 144 L142 90 L142 160 Q100 170 58 160 L58 90 L48 144 Q34 150 24 138 L38 50 Z")
        g += part("M58 150 Q100 160 142 150 L142 162 Q100 172 58 162 Z", lo)
        g += part("M80 36 Q100 54 120 36", "none", lo, 6)
        g += part("M88 70 Q80 86 88 100 Q96 116 88 132", "none", hi, 3) + part("M112 70 Q120 86 112 100 Q104 116 112 132", "none", hi, 3)
        g += part("M26 136 Q38 146 50 140", "none", lo, 5) + part("M174 136 Q162 146 150 140", "none", lo, 5)
    elif item == "Hoodie":
        g = part("M66 44 Q66 14 100 14 Q134 14 134 44 Q100 60 66 44 Z", lo)
        g += cloth("M70 36 L130 36 L162 52 L176 138 Q166 150 152 144 L142 90 L142 162 Q100 172 58 162 L58 90 L48 144 Q34 150 24 138 L38 52 Z")
        g += part("M76 36 Q100 66 124 36", "none", line, 2.2)
        g += part("M70 118 L130 118 L138 148 L62 148 Z", lo) + part("M92 50 L90 82", "none", white, 2.4) + part("M108 50 L110 82", "none", white, 2.4)
        g += dot(90, 84, 2.6, white) + dot(110, 84, 2.6, white)
    elif item == "Jacket":
        g = cloth(LONG)
        g += part("M84 36 L100 120 L116 36 Z", white)
        g += part("M84 36 L74 46 L90 84 L100 120 Z", lo) + part("M116 36 L126 46 L110 84 L100 120 Z", lo)
        g += part("M100 120 L100 168", "none", line, 1.8) + dot(108, 134, 3.6, acc) + dot(108, 152, 3.6, acc)
        g += part("M68 128 L88 128", "none", line, 2) + part("M112 128 L132 128", "none", line, 2)
    elif item == "Coat":
        g = cloth("M72 32 L128 32 L158 48 L174 142 Q164 150 152 146 L142 90 L146 186 Q100 194 54 186 L58 90 L48 146 Q36 150 26 142 L42 48 Z")
        g += part("M82 32 L100 76 L118 32 Z", white)
        g += part("M82 32 L70 44 L88 80 L100 76 Z", lo) + part("M118 32 L130 44 L112 80 L100 76 Z", lo)
        g += part("M58 110 Q100 118 142 110 L142 122 Q100 130 58 122 Z", lo) + f'<rect x="92" y="110" width="16" height="13" rx="2" fill="none" stroke="{acc}" stroke-width="3"/>'
        g += "".join(dot(x, y, 3.8, acc) for x in (88, 112) for y in (92, 140, 160))
    elif item == "Dress":
        g = cloth("M80 34 L120 34 Q124 60 128 84 L166 176 Q100 190 34 176 L72 84 Q76 60 80 34 Z")
        g += part("M80 34 Q64 36 58 54 Q66 62 76 58 Z", hi) + part("M120 34 Q136 36 142 54 Q134 62 124 58 Z", hi)
        g += part("M86 34 Q100 48 114 34", "none", line, 2) + part("M72 84 Q100 92 128 84 L130 94 Q100 102 70 94 Z", lo)
        g += part("M96 92 L100 98 L104 92 L106 104 L100 98 L94 104 Z", white)
    elif item == "Skirt":
        g = cloth("M70 62 L130 62 L168 162 Q100 178 32 162 Z")
        g += part("M68 46 L132 46 L132 62 L68 62 Z", lo) + dot(100, 54, 4, acc)
        g += "".join(part(f"M{x1} 66 L{x2} 168", "none", line, 1.4) for x1, x2 in ((85, 66), (100, 100), (115, 134)))
    elif item in ("Pants", "Jeans"):
        g = cloth("M64 40 L136 40 L148 184 L114 184 L100 92 L86 184 L52 184 Z")
        g += part("M66 32 L134 32 L134 44 L66 44 Z", lo) + dot(100, 38, 3, acc)
        g += part("M100 44 L100 84", "none", line, 1.6)
        if item == "Jeans":
            g += part("M70 50 Q80 64 92 52", "none", acc, 1.6) + part("M130 50 Q120 64 108 52", "none", acc, 1.6)
            g += part("M64 60 L60 178", "none", acc, 1.4) + part("M136 60 L140 178", "none", acc, 1.4)
        g += part("M53 176 L87 176", "none", lo, 3) + part("M113 176 L147 176", "none", lo, 3)
    elif item == "Shorts":
        g = cloth("M60 62 L140 62 L156 140 L112 146 L100 102 L88 146 L44 140 Z")
        g += part("M60 52 L140 52 L140 64 L60 64 Z", lo) + part("M100 64 L100 100", "none", line, 1.6)
        g += part("M46 132 L88 138", "none", lo, 3) + part("M154 132 L112 138", "none", lo, 3)
    elif item == "Socks":
        for dx in (-26, 20):
            g += cloth(f"M{70+dx} 34 L{98+dx} 34 L{98+dx} 118 Q{98+dx} 136 {118+dx} 140 L{136+dx} 146 Q{150+dx} 158 {134+dx} 168 L{96+dx} 168 Q{70+dx} 168 {70+dx} 140 Z")
            g += part(f"M{70+dx} 34 L{98+dx} 34 L{98+dx} 50 L{70+dx} 50 Z", lo)
            g += part(f"M{70+dx} 70 L{98+dx} 70", "none", white, 4)
    elif item == "Gloves":
        for dx, flip in ((-34, 1), (34, -1)):
            cx = 100 + dx
            g += part(f"M{cx-24} 70 Q{cx-26} 36 {cx} 34 Q{cx+26} 36 {cx+24} 70 L{cx+22} 130 L{cx-22} 130 Z", "url(#gr)")
            g += part(f"M{cx+24*flip} 86 Q{cx+42*flip} 80 {cx+40*flip} 100 Q{cx+36*flip} 112 {cx+22*flip} 112", "url(#gr)")
            g += part(f"M{cx-24} 130 L{cx+24} 130 L{cx+24} 158 L{cx-24} 158 Z", lo)
            g += "".join(part(f"M{cx-24+i*8} 132 L{cx-24+i*8} 156", "none", line, 1.2) for i in range(1, 6))
    elif item == "Scarf":
        g = cloth("M52 56 Q100 96 148 56 L156 76 Q100 122 44 76 Z")
        g += cloth("M66 86 L98 96 L90 168 L58 162 Z")
        g += "".join(part(f"M{58+i*6} {162+i*0.6} L{57+i*6} {176}", "none", line, 2) for i in range(6))
        g += part("M62 112 L94 120", "none", white, 4) + part("M60 132 L92 140", "none", white, 4)
    elif item == "Hat":
        if season in ("Summer", "Spring"):
            g = part("M20 132 Q100 92 180 132 Q100 168 20 132 Z", "url(#gr)")
            g += part("M58 124 Q56 64 100 62 Q144 64 142 124 Q100 140 58 124 Z", "url(#gr)")
            g += part("M58 112 Q100 126 142 112 L142 124 Q100 138 58 124 Z", shade(c, -0.4))
        else:
            g = part("M52 136 Q48 62 100 58 Q152 62 148 136 Z", "url(#gr)")
            g += "".join(part(f"M{x} 70 L{x} 132", "none", lo, 1.6) for x in (70, 85, 100, 115, 130))
            g += part("M46 128 L154 128 L154 156 Q100 164 46 156 Z", lo)
            g += f'<circle cx="100" cy="52" r="15" fill="{hi}" stroke="{line}" stroke-width="2"/>'
    elif item == "Belt":
        g = part("M20 92 Q100 78 180 92 L180 116 Q100 102 20 116 Z", "url(#gr)")
        g += f'<rect x="70" y="80" width="32" height="40" rx="6" fill="none" stroke="{acc}" stroke-width="6"/>'
        g += part("M86 86 L86 114", "none", acc, 4) + "".join(dot(x, 100 - (x - 100) * 0.02, 2.6, lo) for x in (130, 145, 160))
    elif item == "Backpack":
        g = part("M70 56 Q66 36 100 34 Q134 36 130 56", "none", lo, 7)
        g += part("M52 70 Q52 48 100 48 Q148 48 148 70 L148 170 Q148 180 136 180 L64 180 Q52 180 52 170 Z", "url(#gr)")
        g += part("M58 70 Q60 52 100 52 Q140 52 142 70 L142 104 Q100 116 58 104 Z", lo)
        g += part("M70 126 L130 126 L130 168 L70 168 Z", hi) + dot(100, 108, 4, acc)
    elif item == "Handbag":
        g = part("M66 90 Q66 40 100 40 Q134 40 134 90", "none", lo, 7)
        g += part("M46 88 L154 88 L166 176 Q100 186 34 176 Z", "url(#gr)")
        g += part("M46 88 L154 88 L148 124 Q100 136 52 124 Z", lo) + part("M92 120 L108 120 L108 136 L92 136 Z", acc, shade(acc, -0.4))
    elif item == "Jewelry":
        g = part("M40 40 Q100 140 160 40", "none", "#D4AF37", 3)
        g += "".join(f'<circle cx="{40 + t * 120}" cy="{40 + 200 * t * (1 - t)}" r="3.2" fill="#F3DC8A" stroke="#B8932E" stroke-width="1"/>'
                     for t in [i / 16 for i in range(17)])
        g += part("M100 94 L122 120 L100 160 L78 120 Z", "url(#gr)") + part("M100 94 L110 120 L100 160 L90 120 Z", hi, line, 1.2)
        g += part("M78 120 L122 120", "none", line, 1.2)
    elif item == "Sunglasses":
        g = part("M14 88 L36 84", "none", line, 5) + part("M186 88 L164 84", "none", line, 5)
        for x in (30, 108):
            g += part(f"M{x} 82 Q{x} 74 {x+10} 74 L{x+52} 74 Q{x+62} 74 {x+62} 84 Q{x+60} 128 {x+30} 128 Q{x} 128 {x} 82 Z",
                      shade(c, -0.35), shade(c, -0.6), 4)
            g += part(f"M{x+12} 84 L{x+30} 84", "none", "#FFFFFF", 3).replace('stroke-width="3"', 'stroke-width="3" opacity=".6"')
        g += part("M92 84 Q100 76 108 84", "none", shade(c, -0.6), 4)
    elif item == "Sneakers":
        g = part("M30 150 L30 120 Q32 92 70 88 L100 70 Q124 66 130 92 L166 118 Q180 126 178 150 Z", "url(#gr)")
        g += part("M26 146 L182 146 Q184 166 170 168 L36 168 Q24 166 26 146 Z", white)
        g += "".join(part(f"M{86+i*9} {84-i*2} L{100+i*9} {96-i*2}", "none", white, 2.6) for i in range(4))
        g += part("M60 130 Q100 110 150 132", "none", white, 4)
    elif item == "Shoes":
        g = part("M34 148 Q30 118 60 112 L110 104 Q150 102 170 132 Q178 148 166 150 Z", "url(#gr)")
        g += part("M28 148 L172 148 Q176 162 164 164 L40 164 Q28 162 28 148 Z", shade(c, -0.5))
        g += part("M70 116 Q96 104 122 110", "none", hi, 3) + part("M92 108 L114 108 L112 120 L94 120 Z", lo)
    elif item == "Boots":
        g = part("M60 30 L110 30 L112 120 Q150 124 166 146 L166 160 L56 160 L56 120 Z", "url(#gr)")
        g += part("M54 158 L168 158 L168 172 L54 172 Z", shade(c, -0.5)) + part("M56 172 L78 172 L78 182 L58 182 Z", shade(c, -0.5))
        g += part("M60 30 L110 30 L110 46 L60 46 Z", lo) + part("M104 50 L104 116", "none", line, 1.6)
    elif item == "Sandals":
        g = part("M26 150 Q24 136 44 134 L160 130 Q182 132 180 148 Q178 162 160 162 L44 164 Q26 164 26 150 Z", shade(c, -0.15))
        g += part("M28 152 L178 150 L176 164 Q100 174 30 166 Z", shade(c, -0.5))
        g += part("M60 136 Q76 92 100 92 Q124 92 140 132", "none", c, 9) + part("M60 136 Q76 92 100 92 Q124 92 140 132", "none", line, 1.4)
        g += part("M82 134 L118 98", "none", c, 7) + dot(100, 94, 5, acc)
    else:
        g = cloth(LONG)

    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 200 200" width="{size}" height="{size}">'
           f'<defs><linearGradient id="gr" x1="0" y1="0" x2="0.35" y2="1">'
           f'<stop offset="0" stop-color="{hi}"/><stop offset=".55" stop-color="{c}"/><stop offset="1" stop-color="{lo}"/>'
           f'</linearGradient>{_pattern(season, c)}'
           f'<filter id="sh" x="-20%" y="-20%" width="140%" height="140%">'
           f'<feDropShadow dx="0" dy="6" stdDeviation="5" flood-color="#000" flood-opacity=".16"/></filter>'
           # puff : 모양의 가장자리를 흐리게 만든 뒤 조명을 비춰 쿠션처럼 볼록하게 보이게 하는 필터
           f'<filter id="puff" x="-10%" y="-10%" width="120%" height="120%">'
           f'<feGaussianBlur in="SourceAlpha" stdDeviation="9" result="b"/>'
           f'<feDiffuseLighting in="b" surfaceScale="11" diffuseConstant="1" result="d">'
           f'<feDistantLight azimuth="235" elevation="52"/></feDiffuseLighting>'
           f'<feComposite in="SourceGraphic" in2="d" operator="arithmetic" k1="0.78" k2="0.34" k3="0" k4="0" result="lit"/>'
           f'<feSpecularLighting in="b" surfaceScale="11" specularConstant="0.35" specularExponent="9" lighting-color="#FFFFFF" result="s">'
           f'<feDistantLight azimuth="235" elevation="48"/></feSpecularLighting>'
           f'<feComposite in="s" in2="SourceAlpha" operator="in" result="s2"/>'
           f'<feComposite in="lit" in2="s2" operator="arithmetic" k1="0" k2="1" k3="0.45" k4="0" result="o"/>'
           f'<feComposite in="o" in2="SourceAlpha" operator="in"/></filter>'
           # bead : 단추 · 장식용 작은 볼록 효과
           f'<filter id="bead"><feGaussianBlur in="SourceAlpha" stdDeviation="1.5" result="b"/>'
           f'<feSpecularLighting in="b" surfaceScale="3" specularConstant="1" specularExponent="20" result="s">'
           f'<feDistantLight azimuth="235" elevation="45"/></feSpecularLighting>'
           f'<feComposite in="s" in2="SourceAlpha" operator="in" result="s2"/>'
           f'<feComposite in="SourceGraphic" in2="s2" operator="arithmetic" k1="0" k2="1" k3="0.8" k4="0"/></filter></defs>'
           f'<g filter="url(#sh)">{g}</g></svg>')
    return svg


def garment_img(item, color_hex, season, pattern=True, size=180):
    """SVG를 <img> 태그로 바꾼다 (base64로 넣어야 Streamlit에서 안정적으로 보인다)"""
    b = base64.b64encode(garment_svg(item, color_hex, season, pattern, size).encode()).decode()
    return f'<img src="data:image/svg+xml;base64,{b}" width="{size}" height="{size}" alt="{item}">'


# ---------------------------------------------------------------------
#  2. 데이터 불러오기 + 전처리 (Colab 분석과 같은 전처리)
# ---------------------------------------------------------------------
@st.cache_data(show_spinner="데이터를 정리하는 중이에요...")
def prepare_data(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw.copy()

    # (1) Discount Applied 와 Promo Code Used 는 100% 같은 값 → 중복 변수 삭제
    if "Promo Code Used" in df.columns:
        df = df.drop(columns=["Promo Code Used"])

    # (2) 같은 뜻의 구매 주기 합치기 : Bi-Weekly = Fortnightly(2주), Every 3 Months = Quarterly(3개월)
    df["Frequency"] = df["Frequency of Purchases"].replace({"Bi-Weekly": "Fortnightly", "Every 3 Months": "Quarterly"})

    # (3) 파생변수 : 연령대, 연간 구매 횟수, 연간 예상 구매액, 충성도 등급
    df["Age Group"] = pd.cut(df["Age"], bins=[17, 29, 39, 49, 59, 120], labels=AGE_GROUPS).astype(str)
    df["Purchases per Year"] = df["Frequency"].map({"Weekly": 52, "Fortnightly": 26, "Monthly": 12,
                                                    "Quarterly": 4, "Annually": 1}).fillna(4)
    df["Annual Spend"] = df["Purchase Amount (USD)"] * df["Purchases per Year"]
    df["Loyalty Tier"] = pd.cut(df["Previous Purchases"], bins=[0, 10, 25, 40, 1000],
                                labels=["New", "Regular", "Loyal", "VIP"]).astype(str)

    # (4) K-Means 군집분석으로 고객 페르소나 부여 (Colab 11번과 같은 4개 변수, k=4)
    feats = ["Age", "Purchase Amount (USD)", "Previous Purchases", "Purchases per Year"]
    X = StandardScaler().fit_transform(df[feats])
    df["Cluster"] = KMeans(n_clusters=4, random_state=42, n_init=10).fit_predict(X)
    df["Persona"] = df["Cluster"].map(name_clusters(df))
    return df


def name_clusters(df):
    """군집 번호는 실행마다 바뀔 수 있으므로, 군집의 '특징'을 보고 페르소나 이름을 붙인다"""
    prof = df.groupby("Cluster")[["Age", "Purchase Amount (USD)", "Purchases per Year"]].mean()
    names = {}
    heavy = prof["Purchases per Year"].idxmax()                    # 가장 자주 사는 군집
    names[heavy] = "heavy"
    rest = prof.drop(heavy)
    value = rest["Purchase Amount (USD)"].idxmin()                 # 남은 군집 중 가장 적게 쓰는 군집
    names[value] = "value"
    rest = rest.drop(value)
    names[rest["Age"].idxmin()] = "young"                          # 남은 둘 중 젊은 군집
    names[rest["Age"].idxmax()] = "senior"                         # 남은 둘 중 나이 많은 군집
    return names


@st.cache_data(show_spinner=False)
def read_default():
    return pd.read_csv(DATA_FILE) if os.path.exists(DATA_FILE) else None


def get_data():
    """업로드한 파일이 있으면 그 파일을, 없으면 기본 데이터를 사용한다"""
    raw = st.session_state.get("uploaded_df")
    if raw is None:
        raw = read_default()
    return None if raw is None else prepare_data(raw)


# ---------------------------------------------------------------------
#  3. 공통 차트 함수 (Altair : 블랙 막대 + 1위만 레드 강조)
# ---------------------------------------------------------------------
def bar_chart(data, x, y, title="", horizontal=False, fmt=",.0f", height=280, sort="-y"):
    d = data.copy()
    top = d[y].max()
    d["강조"] = np.where(d[y] == top, "top", "rest")
    color = alt.Color("강조:N", scale=alt.Scale(domain=["top", "rest"], range=[ACCENT, INK]), legend=None)
    if horizontal:
        enc = dict(y=alt.Y(f"{x}:N", sort="-x", title=None), x=alt.X(f"{y}:Q", title=None))
    else:
        enc = dict(x=alt.X(f"{x}:N", sort=sort if sort else None, title=None, axis=alt.Axis(labelAngle=0)),
                   y=alt.Y(f"{y}:Q", title=None))
    base = alt.Chart(d).encode(**enc)
    bars = base.mark_bar(cornerRadius=2, **({"size": 18} if horizontal else {})).encode(
        color=color, tooltip=[x, alt.Tooltip(y, format=fmt)])
    text = base.mark_text(dx=14 if horizontal else 0, dy=0 if horizontal else -8, fontSize=11, color=INK).encode(
        text=alt.Text(f"{y}:Q", format=fmt))
    return style((bars + text).properties(title=title, height=height))


def heatmap(data, x, y, v, title="", fmt=".1f", height=230, x_sort=None, y_sort=None):
    base = alt.Chart(data).encode(
        x=alt.X(f"{x}:N", sort=x_sort, title=None, axis=alt.Axis(labelAngle=0)),
        y=alt.Y(f"{y}:N", sort=y_sort, title=None))
    rect = base.mark_rect().encode(
        color=alt.Color(f"{v}:Q", scale=alt.Scale(range=["#FFFFFF", "#F6C2C8", ACCENT]), legend=None),
        tooltip=[x, y, alt.Tooltip(v, format=fmt)])
    text = base.mark_text(fontSize=12).encode(text=alt.Text(f"{v}:Q", format=fmt), color=alt.value(INK))
    return style((rect + text).properties(title=title, height=height))


def style(chart):
    return chart.configure_view(strokeWidth=0).configure_axis(
        grid=False, domainColor="#DDDDDD", tickColor="#DDDDDD", labelColor="#444444", labelFontSize=11
    ).configure_title(fontSize=14, anchor="start", color=INK, fontWeight=600)


def share(series):
    """값의 비율(%)을 표로 만든다"""
    return (series.value_counts(normalize=True) * 100).rename_axis("값").reset_index(name="비율")


# ---------------------------------------------------------------------
#  4. 디자인 (흰 배경 · 블랙 텍스트 · 레드 강조 · 미니멀)
# ---------------------------------------------------------------------
CSS = f"""
<style>
@import url('https://cdn.jsdelivr.net/gh/orioncactus/pretendard@v1.3.9/dist/web/static/pretendard.min.css');
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@500;700&display=swap');
html, body, .stApp, p, li, label, input, button, textarea, div[data-testid="stMarkdownContainer"] {{
  font-family: 'Pretendard', -apple-system, 'Apple SD Gothic Neo', 'Malgun Gothic', sans-serif !important;
  color: {INK};
}}
.stApp {{ background: #FFFFFF; }}
div[data-testid="stToolbar"], div[data-testid="stDecoration"], footer {{ display: none !important; }}
header[data-testid="stHeader"] {{ background: rgba(255,255,255,0.95); }}
.block-container {{ max-width: 1180px; padding-top: 4rem; padding-bottom: 5rem; }}
h1, h2, h3 {{ color: {INK}; letter-spacing: -0.02em; }}

/* 왼쪽 메뉴 : 자라 메뉴처럼 큰 글자 목록 */
section[data-testid="stSidebar"] {{ background: #FFFFFF; border-right: 1px solid #EEEEEE; }}
section[data-testid="stSidebar"] div[role="radiogroup"] label {{ padding: 6px 0; }}
section[data-testid="stSidebar"] div[role="radiogroup"] label p {{ font-size: 1.05rem; letter-spacing: 0.04em; }}
/* 라디오 동그라미 숨기기 (Streamlit 버전별 구조를 모두 대응) */
section[data-testid="stSidebar"] label[data-testid="stRadioOption"] > div > div:not([data-testid]) {{ display: none !important; }}
section[data-testid="stSidebar"] label[data-baseweb="radio"] > div:first-child {{ display: none !important; }}
section[data-testid="stSidebar"] div[role="radiogroup"] label {{ cursor: pointer; }}
section[data-testid="stSidebar"] div[role="radiogroup"] label:hover p {{ color: {ACCENT}; }}
/* 선택된 메뉴 : 레드 + 굵게 + 앞에 짧은 선 */
section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) p,
section[data-testid="stSidebar"] label[data-selected="true"] p {{ font-weight: 800; color: {ACCENT}; }}
section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) p::before,
section[data-testid="stSidebar"] label[data-selected="true"] p::before {{ content: "— "; }}
.logo {{ font-family: 'Playfair Display', serif !important; font-size: 1.9rem; font-weight: 700; line-height: 1.0; letter-spacing: 0.02em; }}
.logo span {{ color: {ACCENT}; }}
.logo-sub {{ font-size: 0.72rem; letter-spacing: 0.25em; color: #777; margin: 6px 0 22px; }}
.side-note {{ font-size: 0.78rem; color: #777; line-height: 1.6; border-top: 1px solid #EEE; padding-top: 14px; }}

/* 공통 텍스트 요소 */
.eyebrow {{ font-size: 0.74rem; letter-spacing: 0.32em; color: #777; font-weight: 600; margin-bottom: 6px; }}
.page-title {{ font-family: 'Playfair Display', 'Pretendard', serif !important; font-size: 2.5rem; font-weight: 700; line-height: 1.15; margin: 0 0 6px; }}
.page-title span, .red {{ color: {ACCENT}; }}
.lead {{ font-size: 1.02rem; color: #444; line-height: 1.7; margin-bottom: 18px; }}
.rule {{ border-top: 1px solid {INK}; margin: 28px 0 18px; }}
.sec {{ font-size: 1.2rem; font-weight: 800; margin: 6px 0 10px; }}
.sec small {{ font-size: 0.72rem; letter-spacing: 0.25em; color: {ACCENT}; display: block; font-weight: 700; margin-bottom: 2px; }}
.tag {{ display: inline-block; border: 1px solid {INK}; padding: 3px 10px; font-size: 0.76rem; margin: 0 6px 6px 0; letter-spacing: 0.04em; }}
.tag.red {{ border-color: {ACCENT}; color: {ACCENT}; }}
.note {{ background: #FAFAFA; border-left: 3px solid {ACCENT}; padding: 12px 16px; font-size: 0.92rem; line-height: 1.7; margin: 8px 0 14px; }}
.note b {{ color: {ACCENT}; }}

/* HOME 히어로 */
.hero {{ border-bottom: 1px solid {INK}; padding: 18px 0 26px; margin-bottom: 26px; }}
.hero .big {{ font-family: 'Playfair Display', serif !important; font-size: 4.1rem; font-weight: 700; line-height: 1.0; letter-spacing: -0.01em; }}
.hero .big span {{ color: {ACCENT}; }}
.hero .ko {{ font-size: 1.35rem; font-weight: 700; margin: 14px 0 8px; }}
.saleband {{ background: {ACCENT}; color: #FFF !important; text-align: center; padding: 9px; font-size: 0.86rem; font-weight: 700; letter-spacing: 0.08em; margin-bottom: 22px; }}

/* 시즌 카드 / 상품 카드 */
.photo {{ width: 100%; aspect-ratio: 3/4; overflow: hidden; background: #F4F4F4; }}
.photo img {{ width: 100%; height: 100%; object-fit: cover; filter: saturate(0.92); }}
.photo.noimg {{ display: flex; align-items: center; justify-content: center; }}
.photo.noimg span {{ font-size: 4.2rem; }}
.photo.wide {{ aspect-ratio: 16/10; }}
.cap {{ font-size: 0.86rem; margin-top: 8px; letter-spacing: 0.04em; }}
.cap b {{ font-weight: 800; }}
.cap .sub {{ color: #777; font-size: 0.8rem; }}
.rank {{ font-family: 'Playfair Display', serif !important; color: {ACCENT}; font-size: 1.4rem; font-weight: 700; }}
.bar {{ height: 4px; background: #EEE; margin-top: 6px; }}
.bar div {{ height: 4px; background: {ACCENT}; }}

/* 지표 카드 (st.metric) */
div[data-testid="stMetric"] {{ border: 1px solid #E6E6E6; padding: 14px 16px; }}
div[data-testid="stMetricValue"] {{ font-size: 1.7rem; font-weight: 800; }}
div[data-testid="stMetricLabel"] p {{ color: #666; font-size: 0.82rem; }}

/* 페르소나 카드 */
.pcard {{ border: 1px solid #E6E6E6; padding: 18px 18px 14px; height: 100%; }}
.pcard .em {{ font-size: 2.2rem; }}
.pcard h4 {{ margin: 6px 0 4px; font-size: 1.08rem; }}
.pcard p {{ font-size: 0.86rem; color: #444; line-height: 1.6; margin: 0 0 10px; }}
.pcard .act {{ font-size: 0.8rem; color: {ACCENT}; font-weight: 700; }}

/* 컬러 스와치 */
.sw {{ display: inline-block; text-align: center; margin: 0 14px 10px 0; font-size: 0.78rem; }}
.sw div {{ width: 64px; height: 64px; border: 1px solid #DDD; margin-bottom: 4px; }}

/* 플레이북(전략 결과) 헤더 */
.playbook {{ border: 2px solid {INK}; padding: 22px 26px; margin: 10px 0 18px; }}
.playbook .t {{ font-family: 'Playfair Display', serif !important; font-size: 2rem; font-weight: 700; }}
.playbook .t span {{ color: {ACCENT}; }}
.playbook .d {{ color: #444; margin-top: 6px; line-height: 1.7; }}
.step {{ border-top: 2px solid {INK}; padding-top: 10px; }}
.step b {{ color: {ACCENT}; font-family: 'Playfair Display', serif !important; font-size: 1.3rem; }}

/* 시즌 룩북 보드 */
.lb {{ border: 1px solid #E2E2E2; margin: 6px 0 10px; }}
.lb-head {{ display: flex; justify-content: space-between; align-items: baseline; padding: 16px 24px; border-bottom: 1px solid rgba(0,0,0,.12); }}
.lb-head span {{ font-family: 'Playfair Display', serif !important; font-size: 1.5rem; font-weight: 700; }}
.lb-head .lb-by {{ font-family: 'Pretendard', sans-serif !important; font-size: .8rem; font-weight: 500; color: #555; letter-spacing: .04em; }}
.lb-body {{ display: flex; }}
.lb-side {{ width: 230px; flex-shrink: 0; padding: 22px 20px; text-align: center; border-right: 1px solid rgba(0,0,0,.12); background: rgba(255,255,255,.55); }}
.lb-label {{ font-weight: 800; font-size: 1rem; margin-bottom: 8px; }}
.lb-icon {{ font-size: 3.4rem; line-height: 1.1; }}
.lb-who {{ font-size: .88rem; color: #333; margin-top: 6px; }}
.lb-line {{ border-top: 1px solid rgba(0,0,0,.18); margin: 18px 10px; }}
.lb-chip {{ display: inline-block; border: 1.5px solid #555; border-radius: 999px; padding: 3px 12px; margin: 3px; font-size: .84rem; background: rgba(255,255,255,.7); }}
.lb-color {{ display: inline-block; border-radius: 999px; padding: 4px 14px; margin: 3px; font-size: .84rem; font-weight: 700; border: 1.5px solid rgba(0,0,0,.25); }}
.lb-grid {{ flex: 1; display: grid; grid-template-columns: repeat(3, 1fr); gap: 4px 8px; padding: 16px 18px; }}
.lb-item {{ text-align: center; }}
.lb-name {{ font-weight: 800; font-size: .98rem; margin-top: -2px; }}

/* 버튼 */
.stButton button, .stFormSubmitButton button, .stDownloadButton button {{
  background: {INK}; color: #FFF; border-radius: 0; border: 1px solid {INK}; padding: 0.55rem 1.4rem; font-weight: 700; letter-spacing: 0.06em; }}
.stButton button p, .stFormSubmitButton button p, .stDownloadButton button p {{ color: #FFF !important; font-weight: 700; }}
.stButton button:hover, .stFormSubmitButton button:hover, .stDownloadButton button:hover {{ background: {ACCENT}; border-color: {ACCENT}; color: #FFF; }}
div[data-baseweb="tab-list"] button p {{ font-size: 0.95rem; font-weight: 600; }}
div[data-baseweb="tab-highlight"] {{ background: {ACCENT} !important; }}
</style>
"""


def header(eyebrow, title_html, lead=""):
    """페이지 상단 제목 영역"""
    st.markdown(f'<div class="eyebrow">{eyebrow}</div><div class="page-title">{title_html}</div>'
                + (f'<div class="lead">{lead}</div>' if lead else ""), unsafe_allow_html=True)


def section(en, ko):
    st.markdown(f'<div class="rule"></div><div class="sec"><small>{en}</small>{ko}</div>', unsafe_allow_html=True)


def note(html):
    st.markdown(f'<div class="note">{html}</div>', unsafe_allow_html=True)


# ---------------------------------------------------------------------
#  5. 비밀번호 화면
# ---------------------------------------------------------------------
def password_gate():
    if st.session_state.get("pw_ok"):
        return True

    def check():
        st.session_state.pw_ok = hmac.compare_digest(st.session_state.get("pw_input", ""), PASSWORD)
        st.session_state.pw_tried = True

    _, mid, _ = st.columns([1, 1.3, 1])
    with mid:
        st.markdown('<div style="height:12vh"></div>'
                    '<div class="logo" style="text-align:center;font-size:2.4rem">SEASONAL<br><span>MARKETING</span><br>STRATEGY SYSTEM</div>'
                    '<div class="logo-sub" style="text-align:center">SPA BRAND SIMULATOR</div>'
                    '<p style="text-align:center;color:#555">🔒 비밀번호를 입력하고 입장하세요.</p>',
                    unsafe_allow_html=True)
        st.text_input("비밀번호", type="password", key="pw_input", on_change=check,
                      placeholder="PASSWORD", label_visibility="collapsed")
        st.button("ENTER  →", on_click=check, width="stretch")
        if st.session_state.get("pw_tried") and not st.session_state.get("pw_ok"):
            st.error("비밀번호가 맞지 않아요. 다시 입력해 주세요.")
    return False


# ---------------------------------------------------------------------
#  6. HOME 페이지
# ---------------------------------------------------------------------
def page_home(df):
    st.markdown('<div class="saleband">SEASON OFF 전략이 필요한 순간 · 데이터로 다음 시즌을 기획하세요</div>',
                unsafe_allow_html=True)
    st.markdown(f"""
    <div class="hero">
      <div class="eyebrow">DATA-DRIVEN SEASON PLANNING FOR SPA BRANDS</div>
      <div class="big">Seasonal <span>Marketing</span><br>Strategy System</div>
      <div class="ko">SPA 브랜드 시즌별 마케팅 · 상품 전략 시뮬레이션</div>
      <div class="lead">유행이 빠르게 바뀌는 SPA 브랜드는 <b class="red">"이번 시즌, 누구에게, 무엇을, 어떻게 팔까?"</b>를
      매번 빠르게 결정해야 해요.<br>3,900명의 고객 구매 데이터를 분석해서 시즌과 타깃만 고르면
      <b>상품 라인업 · 컬러 · 사이즈 생산 비율 · 마케팅 전략</b>을 한 번에 제안해 드려요.</div>
    </div>""", unsafe_allow_html=True)

    # 데이터 핵심 숫자
    c = st.columns(4)
    c[0].metric("👥 분석 고객 수", f"{len(df):,}명")
    c[1].metric("👗 상품 / 컬러", f"{df['Item Purchased'].nunique()}종 / {df['Color'].nunique()}색")
    c[2].metric("💳 평균 객단가", f"${df['Purchase Amount (USD)'].mean():.1f}")
    c[3].metric("🧩 고객 페르소나", "4개 유형")

    # 시즌 카드 4장 (사진 + 핵심 숫자)
    section("FOUR SEASONS", "시즌별 한눈에 보기")
    cols = st.columns(4)
    for col, s in zip(cols, SEASONS):
        sub = df[df["Season"] == s]
        top_item = sub["Item Purchased"].value_counts().index[0]
        with col:
            st.markdown(photo_html(SEASON_PHOTO[s], SEASON_EMOJI[s], "photo wide"), unsafe_allow_html=True)
            st.markdown(f'<div class="cap"><b>{SEASON_EMOJI[s]} {s.upper()}</b> · {SEASON_KO[s]}<br>'
                        f'<span class="sub">매출 ${sub["Purchase Amount (USD)"].sum():,.0f} · '
                        f'객단가 ${sub["Purchase Amount (USD)"].mean():.1f}<br>판매 1위 {ITEMS[top_item][0]}</span></div>',
                        unsafe_allow_html=True)

    # 사용 방법
    section("HOW TO USE", "이렇게 사용해요")
    steps = [("01", "DATA", "데이터를 확인하거나 새 CSV를 올려요"),
             ("02", "INSIGHT", "계절·고객·상품·마케팅 분석을 봐요"),
             ("03", "PERSONA", "4가지 고객 유형을 이해해요"),
             ("04", "SIMULATOR", "시즌과 타깃을 골라 전략을 받아요"),
             ("05", "COMPARE", "두 전략을 나란히 비교해요")]
    for col, (n, t, d) in zip(st.columns(5), steps):
        col.markdown(f'<div class="step"><b>{n}</b><br><span style="font-weight:800;letter-spacing:.08em">{t}</span>'
                     f'<br><span style="color:#555;font-size:.88rem">{d}</span></div>', unsafe_allow_html=True)
    st.write("")
    note("👈 왼쪽 메뉴에서 <b>04 SIMULATOR</b>로 바로 가면 시즌 전략을 받아볼 수 있어요.")


# ---------------------------------------------------------------------
#  7. 01 DATA 페이지 (업로드 · 미리보기 · 품질 점검)
# ---------------------------------------------------------------------
def page_data(df):
    header("01 · DATA", "데이터 <span>업로드</span> & 확인",
           "분석에 사용할 고객 구매 데이터를 불러오고, 구조와 품질을 확인하는 단계예요. "
           "새 CSV를 올리면 모든 페이지가 그 데이터로 다시 계산돼요.")

    up = st.file_uploader("📂 같은 형식의 CSV 파일 올리기 (선택)", type=["csv"])
    if up is not None:
        st.session_state.uploaded_df = pd.read_csv(up)
        st.success(f"'{up.name}' 파일을 불러왔어요. 모든 페이지에 반영돼요.")
        df = get_data()
    elif st.session_state.get("uploaded_df") is not None:
        if st.button("기본 데이터로 되돌리기"):
            st.session_state.uploaded_df = None
            st.rerun()

    c = st.columns(4)
    c[0].metric("행 수 (고객)", f"{len(df):,}")
    c[1].metric("분석 변수 수", f"{df.shape[1]}")
    c[2].metric("결측치", f"{int(df.isnull().sum().sum())}")
    c[3].metric("중복 행", f"{int(df.duplicated().sum())}")

    section("PREVIEW", "데이터 미리보기")
    show_cols = ["Customer ID", "Age", "Gender", "Item Purchased", "Category", "Purchase Amount (USD)",
                 "Season", "Color", "Size", "Review Rating", "Subscription Status", "Discount Applied",
                 "Payment Method", "Shipping Type", "Frequency", "Persona"]
    st.dataframe(df[[c for c in show_cols if c in df.columns]].head(50), width="stretch", height=300)

    section("DATA QUALITY", "전처리에서 한 일")
    note("✂️ <b>Promo Code Used 변수 삭제</b> : Discount Applied 와 값이 100% 같아서 같은 정보가 두 번 반영되지 않도록 뺐어요.<br>"
         "🔁 <b>구매 주기 정리</b> : Bi-Weekly = Fortnightly(2주), Every 3 Months = Quarterly(3개월)로 같은 뜻의 값을 합쳤어요.<br>"
         "➕ <b>파생변수 추가</b> : 연령대, 연간 구매 횟수, 연간 예상 구매액, 충성도 등급, 고객 페르소나(K-Means)<br>"
         "⚠️ <b>합성 데이터 특징</b> : 구독자는 모두 할인을 받았고, 여성 고객은 구독·할인 이용자가 0명이에요. "
         "또 계절별 인기 상품의 계절감이 약해서, 시뮬레이터에서는 <b>계절 적합도(도메인 지식)</b>를 함께 반영해요.")

    t1, t2 = st.tabs(["📈 수치형 기초 통계", "📖 변수 설명"])
    with t1:
        num = ["Age", "Purchase Amount (USD)", "Review Rating", "Previous Purchases", "Annual Spend"]
        st.dataframe(df[num].describe().T.round(2), width="stretch")
    with t2:
        st.dataframe(pd.DataFrame({
            "변수": ["Age", "Gender", "Item Purchased", "Category", "Purchase Amount (USD)", "Location", "Size",
                   "Color", "Season", "Review Rating", "Subscription Status", "Shipping Type", "Discount Applied",
                   "Previous Purchases", "Payment Method", "Frequency of Purchases"],
            "설명": ["고객 나이", "성별", "구매 상품(25종)", "카테고리(4종)", "구매 금액(달러)", "구매 지역(미국 50개 주)",
                   "사이즈(S/M/L/XL)", "색상(25종)", "구매 계절", "상품 평점(2.5~5.0)", "구독 여부", "배송 방식(6종)",
                   "할인 적용 여부", "이전 구매 횟수", "선호 결제수단(6종)", "구매 주기"]}),
            width="stretch", hide_index=True)

    st.download_button("⬇ 전처리된 데이터 CSV 다운로드", df.to_csv(index=False).encode("utf-8-sig"),
                       "shopping_trends_processed.csv", "text/csv")


# ---------------------------------------------------------------------
#  8. 02 INSIGHT 페이지 (탐색적 분석 대시보드)
# ---------------------------------------------------------------------
def page_insight(df):
    header("02 · INSIGHT", "데이터 <span>인사이트</span>",
           "Colab에서 분석한 내용을 계절 · 고객 · 상품 · 마케팅 네 가지 관점으로 정리했어요. "
           "<b class='red'>빨간색</b>은 가장 높은 값이에요.")
    t1, t2, t3, t4 = st.tabs(["🌸 계절 SEASON", "👥 고객 CUSTOMER", "👗 상품 PRODUCT", "📣 마케팅 MARKETING"])

    # --- 계절 탭 ---
    with t1:
        ss = df.groupby("Season")["Purchase Amount (USD)"].agg(["sum", "mean"]).reindex(SEASONS).reset_index()
        ss.columns = ["시즌", "총매출", "객단가"]
        c1, c2 = st.columns(2)
        c1.altair_chart(bar_chart(ss, "시즌", "총매출", "시즌별 총매출 (USD)", sort=SEASONS), width="stretch")
        c2.altair_chart(bar_chart(ss, "시즌", "객단가", "시즌별 평균 객단가 (USD)", fmt=".1f", sort=SEASONS),
                        width="stretch")
        note("🍂 <b>가을</b>은 객단가가 가장 높고 할인 비율이 가장 낮은 <b>'제값 받는 시즌'</b>이에요. "
             "☀️ 여름은 매출이 가장 낮아서 묶음 판매로 객단가를 끌어올리는 전략이 필요해요.")
        ct = (pd.crosstab(df["Season"], df["Category"], normalize="index") * 100).reindex(SEASONS)
        ct = ct.reset_index().melt(id_vars="Season", var_name="카테고리", value_name="비율")
        st.altair_chart(heatmap(ct, "카테고리", "Season", "비율", "시즌 안에서 카테고리가 차지하는 비율 (%)",
                                y_sort=SEASONS), width="stretch")
        st.markdown('<div class="sec" style="font-size:1rem">시즌별 판매 TOP 5 상품</div>', unsafe_allow_html=True)
        cols = st.columns(4)
        for col, s in zip(cols, SEASONS):
            vc = df[df["Season"] == s]["Item Purchased"].value_counts().head(5)
            lines = "".join(f'<div style="padding:3px 0;border-bottom:1px solid #EEE">'
                            f'<span class="{"red" if i == 0 else ""}" style="font-weight:{800 if i == 0 else 400}">'
                            f'{i + 1}. {ITEMS[k][1]} {ITEMS[k][0]}</span> <span style="color:#888">({v})</span></div>'
                            for i, (k, v) in enumerate(vc.items()))
            col.markdown(f'<b>{SEASON_EMOJI[s]} {s.upper()}</b>{lines}', unsafe_allow_html=True)

    # --- 고객 탭 ---
    with t2:
        ag = df.groupby("Age Group").agg(고객수=("Customer ID", "count"), 객단가=("Purchase Amount (USD)", "mean"),
                                         연간구매액=("Annual Spend", "mean")).reindex(AGE_GROUPS).reset_index()
        ag["연령대"] = ag["Age Group"].map(AGE_KO)
        c1, c2, c3 = st.columns(3)
        order = [AGE_KO[a] for a in AGE_GROUPS]
        c1.altair_chart(bar_chart(ag, "연령대", "고객수", "연령대별 고객 수", sort=order), width="stretch")
        c2.altair_chart(bar_chart(ag, "연령대", "객단가", "연령대별 객단가 (USD)", fmt=".1f", sort=order),
                        width="stretch")
        c3.altair_chart(bar_chart(ag, "연령대", "연간구매액", "연령대별 연간 예상 구매액 (USD)", sort=order),
                        width="stretch")
        g = share(df["Gender"]).rename(columns={"값": "성별"})
        c1, c2 = st.columns([1, 2])
        pie = alt.Chart(g).mark_arc(innerRadius=60).encode(
            theta="비율:Q", color=alt.Color("성별:N", scale=alt.Scale(range=[ACCENT, INK]), legend=alt.Legend(orient="bottom")),
            tooltip=["성별", alt.Tooltip("비율", format=".1f")]).properties(title="성별 비율 (%)", height=260)
        c1.altair_chart(style(pie), width="stretch")
        ac = (pd.crosstab(df["Age Group"], df["Category"], normalize="index") * 100).reset_index().melt(
            id_vars="Age Group", var_name="카테고리", value_name="비율")
        c2.altair_chart(heatmap(ac, "카테고리", "Age Group", "비율", "연령대별 카테고리 구매 비율 (%)",
                                y_sort=AGE_GROUPS, height=260), width="stretch")
        note("👩‍🎓 <b>20대</b>가 가장 큰 고객층이고, 💼 <b>50대</b>는 1년 구매액이 가장 높은 알짜 고객이에요. "
             "남성 고객이 68%로 많지만 카테고리 비율은 남녀가 거의 같아서, 성별보다는 <b>혜택 설계</b>에서 차이를 두는 게 좋아요.")

    # --- 상품 탭 ---
    with t3:
        it = df.groupby(["Item Purchased", "Category"]).agg(
            판매건수=("Customer ID", "count"), 총매출=("Purchase Amount (USD)", "sum"),
            평점=("Review Rating", "mean")).reset_index()
        it["상품"] = it["Item Purchased"].map(lambda x: ITEMS[x][0])
        it["카테고리"] = it["Category"].map(CATEGORY_KO)
        mx, my = it["판매건수"].mean(), it["평점"].mean()
        pts = alt.Chart(it).mark_circle(opacity=0.85).encode(
            x=alt.X("판매건수:Q", scale=alt.Scale(zero=False), title="판매 건수 (인기)"),
            y=alt.Y("평점:Q", scale=alt.Scale(zero=False), title="평균 평점 (만족도)"),
            size=alt.Size("총매출:Q", legend=None, scale=alt.Scale(range=[80, 700])),
            color=alt.Color("카테고리:N", scale=alt.Scale(range=[INK, ACCENT, "#8C6A4F", "#9E9E9E"]),
                            legend=alt.Legend(orient="bottom")),
            tooltip=["상품", "카테고리", "판매건수", alt.Tooltip("평점", format=".2f"), alt.Tooltip("총매출", format=",")])
        labels = alt.Chart(it).mark_text(dx=10, align="left", fontSize=11).encode(x="판매건수:Q", y="평점:Q", text="상품")
        rules = (alt.Chart(pd.DataFrame({"x": [mx]})).mark_rule(strokeDash=[4, 4], color="#999").encode(x="x:Q") +
                 alt.Chart(pd.DataFrame({"y": [my]})).mark_rule(strokeDash=[4, 4], color="#999").encode(y="y:Q"))
        st.altair_chart(style((pts + labels + rules).properties(title="상품 포지셔닝 맵 (점 크기 = 총매출)", height=440)),
                        width="stretch")
        c1, c2, c3, c4 = st.columns(4)
        c1.markdown("**⭐ 주력 상품**<br><span style='color:#555;font-size:.85rem'>오른쪽 위 · 인기↑ 만족↑</span>", unsafe_allow_html=True)
        c2.markdown("**🌱 숨은 유망 상품**<br><span style='color:#555;font-size:.85rem'>왼쪽 위 · 인기↓ 만족↑ → 홍보 확대</span>", unsafe_allow_html=True)
        c3.markdown("**🛠 개선 필요 상품**<br><span style='color:#555;font-size:.85rem'>오른쪽 아래 · 인기↑ 만족↓ → 품질 개선</span>", unsafe_allow_html=True)
        c4.markdown("**📉 축소 검토 상품**<br><span style='color:#555;font-size:.85rem'>왼쪽 아래 · 인기↓ 만족↓</span>", unsafe_allow_html=True)
        st.write("")
        note("👚 블라우스·셔츠·원피스·팬츠·주얼리가 매출 TOP 5예요. 🧤 <b>장갑</b>은 판매는 적지만 평점이 가장 높아 키울 만한 상품이고, "
             "👔 <b>셔츠</b>는 많이 팔리지만 평점이 가장 낮아 핏·품질 개선이 필요해요.")

    # --- 마케팅 탭 ---
    with t4:
        c1, c2 = st.columns(2)
        dsc = df.groupby("Discount Applied")["Purchase Amount (USD)"].mean().reset_index()
        dsc.columns = ["할인 적용", "객단가"]
        c1.altair_chart(bar_chart(dsc, "할인 적용", "객단가", "할인 여부별 평균 객단가 (USD)", fmt=".2f", sort=None),
                        width="stretch")
        sub = df.groupby("Subscription Status")["Purchases per Year"].mean().reset_index()
        sub.columns = ["구독", "연간 구매 횟수"]
        c2.altair_chart(bar_chart(sub, "구독", "연간 구매 횟수", "구독 여부별 연간 구매 횟수", fmt=".2f", sort=None),
                        width="stretch")
        note("💸 할인을 받은 고객과 받지 않은 고객의 객단가 차이가 거의 없어요. <b>할인은 매출을 늘리기보다 마진을 줄일 수 있어서</b> "
             "타깃을 정해서 써야 해요. 🔁 구독 고객은 조금 더 자주 사서, 구독은 재방문을 늘리는 수단이에요.")
        ap = (pd.crosstab(df["Age Group"], df["Payment Method"], normalize="index") * 100).reset_index().melt(
            id_vars="Age Group", var_name="결제수단", value_name="비율")
        st.altair_chart(heatmap(ap, "결제수단", "Age Group", "비율", "연령대별 선호 결제수단 (%)", y_sort=AGE_GROUPS),
                        width="stretch")
        ash = (pd.crosstab(df["Age Group"], df["Shipping Type"], normalize="index") * 100).reset_index().melt(
            id_vars="Age Group", var_name="배송방식", value_name="비율")
        st.altair_chart(heatmap(ash, "배송방식", "Age Group", "비율", "연령대별 선호 배송방식 (%)", y_sort=AGE_GROUPS),
                        width="stretch")


# ---------------------------------------------------------------------
#  9. 03 PERSONA 페이지 (K-Means 고객 세분화)
# ---------------------------------------------------------------------
def page_persona(df):
    header("03 · PERSONA", "4가지 <span>고객 페르소나</span>",
           "나이 · 1회 구매 금액 · 이전 구매 횟수 · 연간 구매 횟수 4개 변수로 K-Means 군집분석(k=4)을 해서 "
           "비슷한 고객끼리 묶었어요. 시뮬레이터에서 타깃으로 고를 수 있어요.")

    prof = df.groupby("Persona").agg(고객수=("Customer ID", "count"), 나이=("Age", "mean"),
                                     객단가=("Purchase Amount (USD)", "mean"), 연간구매횟수=("Purchases per Year", "mean"),
                                     연간구매액=("Annual Spend", "mean"))
    cols = st.columns(4)
    for col, key in zip(cols, ["heavy", "value", "young", "senior"]):
        p, r = PERSONAS[key], prof.loc[key]
        with col:
            st.markdown(f'<div class="pcard"><div class="em">{p["emoji"]}</div><h4>{p["name"]}</h4>'
                        f'<p>{p["desc"]}</p><div class="act">→ {p["action"]}</div></div>', unsafe_allow_html=True)
            st.metric("고객 수", f"{int(r['고객수']):,}명 ({r['고객수'] / len(df) * 100:.0f}%)")
            st.metric("평균 나이 · 객단가", f"{r['나이']:.0f}세 · ${r['객단가']:.0f}")
            st.metric("연간 예상 구매액", f"${r['연간구매액']:,.0f}")

    section("CLUSTER MAP", "군집 분포 보기")
    d = df.copy()
    d["페르소나"] = d["Persona"].map(lambda k: PERSONAS[k]["name"])
    names = [PERSONAS[k]["name"] for k in PERSONAS]
    colors = [PERSONAS[k]["color"] for k in PERSONAS]
    x_opt = st.segmented_control("X축", ["Age", "Previous Purchases"], default="Age",
                                 format_func=lambda v: {"Age": "나이", "Previous Purchases": "이전 구매 횟수"}[v])
    chart = alt.Chart(d.sample(min(1500, len(d)), random_state=1)).mark_circle(size=38, opacity=0.6).encode(
        x=alt.X(f"{x_opt or 'Age'}:Q", title=None, scale=alt.Scale(zero=False)),
        y=alt.Y("Purchase Amount (USD):Q", title="1회 구매 금액 (USD)", scale=alt.Scale(zero=False)),
        color=alt.Color("페르소나:N", scale=alt.Scale(domain=names, range=colors), legend=alt.Legend(orient="bottom")),
        tooltip=["페르소나", "Age", "Purchase Amount (USD)", "Frequency"]).properties(height=380)
    st.altair_chart(style(chart), width="stretch")

    section("PREFERENCE", "페르소나별 선호 TOP 3")
    rows = []
    for key in PERSONAS:
        s = df[df["Persona"] == key]
        top = lambda c: ", ".join(s[c].value_counts().head(3).index)
        rows.append({"페르소나": f'{PERSONAS[key]["emoji"]} {PERSONAS[key]["name"]}', "카테고리": top("Category"),
                     "상품": top("Item Purchased"), "컬러": top("Color"), "결제수단": top("Payment Method"),
                     "배송": top("Shipping Type"), "구독률(%)": round((s["Subscription Status"] == "Yes").mean() * 100, 1)})
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    note("🛍️ <b>트렌드 헤비 쇼퍼</b>는 고객 수는 가장 적지만 1년 구매액이 압도적이에요. 신상품 알림과 구독 혜택으로 꼭 붙잡아야 할 고객이에요.")


# ---------------------------------------------------------------------
#  10. 시뮬레이션 계산 함수
# ---------------------------------------------------------------------
def select_target(df, season, ages, gender, persona):
    """선택한 조건(시즌 · 연령대 · 성별 · 페르소나)에 맞는 고객만 골라낸다"""
    t = df[df["Season"] == season]
    if ages:
        t = t[t["Age Group"].isin(ages)]
    if gender != "전체":
        t = t[t["Gender"] == gender]
    if persona != "전체":
        t = t[t["Persona"] == persona]
    return t


def score_items(df, target, season, w_data):
    """상품 추천 점수 = 데이터 수요 지수 × w + 계절 적합도 × (1-w) + 만족도 보정
       - 데이터 수요 지수 : 타깃 고객의 상품 구매 비중 ÷ 전체 고객의 구매 비중 (1보다 크면 타깃이 특히 좋아하는 상품)
       - 계절 적합도     : SEASON_FIT 표 (패션 상식으로 만든 0~1 점수)
       - 만족도 보정     : 상품 평균 평점"""
    all_share = df["Item Purchased"].value_counts(normalize=True)
    tgt_share = target["Item Purchased"].value_counts(normalize=True).reindex(all_share.index).fillna(0)
    s = pd.DataFrame({"lift": tgt_share / all_share})
    s["demand"] = (s["lift"] - s["lift"].min()) / (s["lift"].max() - s["lift"].min() + 1e-9)
    s["fit"] = [SEASON_FIT[i][SEASONS.index(season)] for i in s.index]
    rating = df.groupby("Item Purchased")["Review Rating"].mean()
    s["rating"] = ((rating - rating.min()) / (rating.max() - rating.min())).reindex(s.index)
    s["score"] = 100 * (0.85 * (w_data * s["demand"] + (1 - w_data) * s["fit"]) + 0.15 * s["rating"])
    s["category"] = df.groupby("Item Purchased")["Category"].first().reindex(s.index)
    s["avg_price"] = df.groupby("Item Purchased")["Purchase Amount (USD)"].mean().reindex(s.index)
    return s.sort_values("score", ascending=False)


def reason_text(row, season):
    """추천 이유를 문장으로 만든다"""
    r = []
    if row["lift"] >= 1.15:
        r.append(f"타깃 고객이 평균보다 {row['lift']:.1f}배 많이 구매")
    elif row["lift"] >= 1.0:
        r.append("타깃 고객 구매 비중이 평균 이상")
    if row["fit"] >= 0.9:
        r.append(f"{SEASON_KO[season]} 시즌 필수 아이템")
    elif row["fit"] >= 0.7:
        r.append(f"{SEASON_KO[season]}에 잘 어울림")
    if row["rating"] >= 0.7:
        r.append("평점 상위권")
    return " · ".join(r) if r else "데이터와 계절감의 균형이 좋은 상품"


def top_label(series, n=1):
    vc = series.value_counts(normalize=True).head(n) * 100
    return [(k, v) for k, v in vc.items()]


def channel_by_age(avg_age):
    """평균 나이에 따른 추천 홍보 채널 (도메인 지식 기반 제안)"""
    if avg_age < 35:
        return "📱 인스타그램 릴스 · 틱톡 숏폼 · 인플루언서 협업"
    if avg_age < 50:
        return "📸 인스타그램 피드 광고 · 유튜브 룩북 · 네이버 검색광고"
    return "💬 카카오톡 채널 메시지 · 유튜브 · 문자(LMS) 쿠폰"


def lookbook_html(season, items, palette, keywords, icon, who, pattern=True):
    """룩북 보드 HTML : 왼쪽 = 타깃 · 스타일 · 컬러 정보, 오른쪽 = 추천 상품 일러스트 3x3"""
    chips = "".join(f'<span class="lb-chip">{k}</span>' for k in keywords)
    colors = "".join(f'<span class="lb-color" style="background:{COLOR_HEX.get(c, "#CCC")};'
                     f'color:{"#111" if c in ("White", "Yellow", "Beige", "Silver", "Peach", "Pink", "Lavender", "Gold", "Cyan", "Turquoise") else "#FFF"}">'
                     f'{COLOR_KO.get(c, c)}</span>' for c in palette)
    cards = ""
    for i, item in enumerate(items.index):
        col = palette[i % len(palette)]
        cards += (f'<div class="lb-item">{garment_img(item, COLOR_HEX.get(col, "#BBBBBB"), season, pattern, 132)}'
                  f'<div class="lb-name">{COLOR_KO.get(col, col)} {ITEMS[item][0]}</div></div>')
    return f"""
    <div class="lb" style="background:{SEASON_BG[season]}">
      <div class="lb-head"><span>{SEASON_EMOJI[season]} {season.upper()} LOOKBOOK</span>
        <span class="lb-by">by Seasonal Marketing Strategy System</span></div>
      <div class="lb-body">
        <div class="lb-side">
          <div class="lb-label">타깃</div><div class="lb-icon">{icon}</div><div class="lb-who">{who}</div>
          <div class="lb-line"></div><div class="lb-label">스타일</div><div>{chips}</div>
          <div class="lb-line"></div><div class="lb-label">추천 색상</div><div>{colors}</div>
        </div>
        <div class="lb-grid">{cards}</div>
      </div>
    </div>"""


def fit_explainer(season=None):
    """추천 점수 계산식과 계절 적합도 점수표(가정값)를 투명하게 보여준다"""
    st.markdown(
        "**추천 점수 = 0.85 × [ w × 데이터 수요 + (1 − w) × 계절 적합도 ] + 0.15 × 만족도**  (모두 0~1로 맞춘 뒤 100점 환산)\n\n"
        "- **데이터 수요** : 타깃 고객의 상품 구매 비중 ÷ 전체 고객의 구매 비중 (1보다 크면 타깃이 특히 좋아하는 상품)\n"
        "- **계절 적합도** : 아래 표의 점수. 이 데이터는 합성 데이터라 계절과 상품의 관계가 약해서 (예: 겨울 판매 1위가 선글라스) "
        "패션 MD의 상식을 **가정값**으로 넣었어요. 실제 브랜드라면 과거 시즌별 판매 데이터로 바꿔 쓸 수 있어요.\n"
        "- **만족도** : 상품 평균 평점\n"
        "- **w** : 시뮬레이터의 '추천 기준' 슬라이더 (데이터 중심 0.9 ~ 계절감 중심 0.1)")
    fit = pd.DataFrame(SEASON_FIT, index=SEASONS).T
    fit.index = [f"{ITEMS[i][1]} {ITEMS[i][0]}" for i in fit.index]
    long = fit.reset_index(names="상품").melt(id_vars="상품", var_name="시즌", value_name="적합도")
    order = list(fit.sort_values(season or "Spring", ascending=False).index)
    st.altair_chart(heatmap(long, "시즌", "상품", "적합도", "계절 적합도 점수표 (0 ~ 1, 가정값)", fmt=".1f",
                            height=620, x_sort=SEASONS, y_sort=order), width="stretch")
    st.dataframe(pd.DataFrame([
        ("🧥 아우터 · 니트", "코트, 재킷, 스웨터, 후디", "보온이 필요한 가을·겨울에 높고 여름에 낮음"),
        ("🧤 방한 소품", "장갑, 스카프, 부츠, 양말", "추위를 막는 아이템이라 겨울 1.0"),
        ("☀️ 여름 아이템", "반바지, 샌들, 티셔츠, 선글라스, 원피스", "통기성·자외선 차단 아이템이라 여름 1.0"),
        ("🍃 간절기 아이템", "셔츠, 블라우스, 청바지, 팬츠, 스커트", "얇게 겹쳐 입는 봄·가을에 0.9"),
        ("👜 사계절 아이템", "백팩, 핸드백, 벨트, 주얼리, 구두, 스니커즈, 모자", "계절 영향이 적어 0.7~0.9로 고르게"),
    ], columns=["그룹", "상품", "점수를 준 근거"]), width="stretch", hide_index=True)


# ---------------------------------------------------------------------
#  11. 04 SIMULATOR 페이지 (핵심 기능)
# ---------------------------------------------------------------------
def page_simulator(df):
    header("04 · SIMULATOR", "시즌 <span>전략</span> 시뮬레이터",
           "시즌 · 타깃 고객 · 브랜드 목표를 고르면 데이터를 바탕으로 <b>상품 라인업, 컬러, 사이즈별 생산 수량, "
           "마케팅 전략</b>을 담은 시즌 플레이북을 만들어 드려요.")

    # ---------- 입력 폼 ----------
    with st.form("sim_form", border=False):
        st.markdown('<div class="step"><b>01</b> &nbsp;<b style="color:#111;font-family:Pretendard;font-size:1rem">시즌 선택</b></div>',
                    unsafe_allow_html=True)
        season = st.radio("시즌", SEASONS, horizontal=True, label_visibility="collapsed",
                          format_func=lambda s: f"{SEASON_EMOJI[s]} {s.upper()} · {SEASON_KO[s]}")

        st.markdown('<div class="step"><b>02</b> &nbsp;<b style="color:#111;font-family:Pretendard;font-size:1rem">타깃 고객</b></div>',
                    unsafe_allow_html=True)
        c1, c2, c3 = st.columns([2, 1, 1.4])
        ages = c1.multiselect("연령대 (비우면 전체)", AGE_GROUPS, format_func=lambda a: f"{AGE_KO[a]} ({a})",
                            placeholder="전체 연령")
        gender = c2.selectbox("성별", ["전체", "Male", "Female"],
                              format_func=lambda g: {"전체": "전체", "Male": "남성", "Female": "여성"}[g])
        persona = c3.selectbox("페르소나", ["전체"] + list(PERSONAS),
                               format_func=lambda k: "전체" if k == "전체" else f'{PERSONAS[k]["emoji"]} {PERSONAS[k]["name"]}')

        st.markdown('<div class="step"><b>03</b> &nbsp;<b style="color:#111;font-family:Pretendard;font-size:1rem">브랜드 목표 · 생산 계획</b></div>',
                    unsafe_allow_html=True)
        c1, c2, c3 = st.columns([1.4, 1, 1])
        goal = c1.radio("이번 시즌 목표", list(GOALS), horizontal=True, format_func=lambda g: f"{GOALS[g]['emoji']} {g}")
        qty = c2.number_input("총 생산 수량 (장)", 1000, 200000, 10000, step=1000)
        lineup = c3.slider("라인업 상품 수", 3, 8, 5)
        focus = st.select_slider("🧭 추천 기준 : 실제 구매 데이터와 계절 적합도(패션 상식) 중 무엇을 더 중요하게 볼까요?",
                                 ["데이터 중심", "데이터 쪽", "균형", "계절감 쪽", "계절감 중심"], value="균형")
        w_data = {"데이터 중심": 0.9, "데이터 쪽": 0.7, "균형": 0.5, "계절감 쪽": 0.3, "계절감 중심": 0.1}[focus]
        submitted = st.form_submit_button("▶  시즌 플레이북 만들기", width="stretch")

    if submitted:
        st.session_state.sim = dict(season=season, ages=ages, gender=gender, persona=persona,
                                    goal=goal, qty=qty, lineup=lineup, w_data=w_data)
    if "sim" not in st.session_state:
        note("👆 조건을 고르고 <b>시즌 플레이북 만들기</b>를 눌러 주세요.")
        return
    render_playbook(df, **st.session_state.sim)


def render_playbook(df, season, ages, gender, persona, goal, qty, lineup, w_data):
    target = select_target(df, season, ages, gender, persona)
    n = len(target)
    age_txt = ", ".join(AGE_KO[a] for a in ages) if ages else "전 연령"
    g_txt = {"전체": "전체 성별", "Male": "남성", "Female": "여성"}[gender]
    p_txt = "" if persona == "전체" else f" · {PERSONAS[persona]['name']}"

    if n == 0:
        st.error("😢 조건에 맞는 고객이 없어요. 연령대·성별·페르소나 조건을 넓혀 주세요.")
        return

    # ---------- 플레이북 헤더 ----------
    st.markdown(f"""<div class="playbook">
      <div class="eyebrow">SEASON PLAYBOOK</div>
      <div class="t">{SEASON_EMOJI[season]} {season.upper()} <span>/</span> {age_txt} · {g_txt}{p_txt}</div>
      <div class="d">컨셉 : <b>{SEASON_THEME[season]}</b> &nbsp;|&nbsp; 목표 : <b class="red">{GOALS[goal]['emoji']} {goal}</b>
      &nbsp;|&nbsp; 핵심 KPI : {GOALS[goal]['kpi']}</div></div>""", unsafe_allow_html=True)
    if n < 30:
        st.warning(f"⚠️ 조건에 맞는 고객이 {n}명뿐이라 결과가 흔들릴 수 있어요. 조건을 조금 넓혀 보는 걸 추천해요.")

    season_all = df[df["Season"] == season]
    c = st.columns(4)
    c[0].metric("🎯 타깃 고객 수", f"{n:,}명", f"시즌 고객의 {n / len(season_all) * 100:.0f}%", delta_color="off")
    c[1].metric("💳 타깃 객단가", f"${target['Purchase Amount (USD)'].mean():.1f}",
                f"{target['Purchase Amount (USD)'].mean() - df['Purchase Amount (USD)'].mean():+.1f} vs 전체")
    c[2].metric("🔁 연간 구매 횟수", f"{target['Purchases per Year'].mean():.1f}회",
                f"{target['Purchases per Year'].mean() - df['Purchases per Year'].mean():+.1f} vs 전체")
    c[3].metric("⭐ 평균 평점", f"{target['Review Rating'].mean():.2f}",
                f"{target['Review Rating'].mean() - df['Review Rating'].mean():+.2f} vs 전체")

    t0, t1, t2, t3, t4 = st.tabs(["🧥 시즌 룩북", "👗 상품 라인업", "🎨 컬러 · 사이즈 · 생산",
                                  "📣 마케팅 전략", "💸 할인 시뮬레이션"])

    scores = score_items(df, target, season, w_data)
    picks = scores.head(lineup)
    palette = [k for k, _ in top_label(target["Color"], 5)]          # 타깃 고객이 많이 산 컬러 TOP 5

    # ---------- (0) 시즌 룩북 : 추천 상품을 추천 컬러로 그린 옷 일러스트 보드 ----------
    with t0:
        pat = st.toggle("🧵 시즌 패턴 입히기 (봄 꽃무늬 · 여름 스트라이프 · 가을 체크 · 겨울 니트)", value=True)
        if persona != "전체":
            mood = PERSONA_STYLE[persona]
        else:
            avg = target["Age"].mean()
            mood = "힙한" if avg < 35 else ("세련된" if avg < 50 else "편안한")
        keywords = SEASON_STYLE[season] + [mood, GOAL_STYLE[goal]]
        icon = PERSONAS[persona]["emoji"] if persona != "전체" else SEASON_EMOJI[season]
        who = PERSONAS[persona]["name"] if persona != "전체" else f"{age_txt} · {g_txt}"
        st.markdown(lookbook_html(season, scores.head(9), palette, keywords, icon, who, pat), unsafe_allow_html=True)
        st.caption("옷 그림은 추천 상품과 타깃 고객이 많이 산 컬러 TOP 5를 조합해서 앱이 직접 그린 일러스트예요.")

    # ---------- (1) 상품 라인업 ----------
    with t1:
        st.markdown(f'<div class="sec"><small>PRODUCT LINE-UP</small>{SEASON_KO[season]} 시즌 추천 상품 TOP {lineup}</div>',
                    unsafe_allow_html=True)
        cols = st.columns(lineup)
        for i, (col, (item, row)) in enumerate(zip(cols, picks.iterrows())):
            ko, emo, wiki = ITEMS[item]
            with col:
                color = palette[i % len(palette)]
                st.markdown(f'<div class="photo noimg" style="aspect-ratio:1/1">'
                            f'{garment_img(item, COLOR_HEX.get(color, "#BBBBBB"), season, True, 150)}</div>'
                            f'<div class="cap" style="margin-top:4px"><span class="sub">추천 컬러 · {COLOR_KO.get(color, color)}</span></div>',
                            unsafe_allow_html=True)
                st.markdown(f'<div class="cap"><span class="rank">{i + 1:02d}</span> <b>{emo} {ko}</b> '
                            f'<span class="sub">{item}</span><br><span class="sub">{CATEGORY_KO[row["category"]]} · '
                            f'평균 ${row["avg_price"]:.0f}</span><div class="bar"><div style="width:{row["score"]:.0f}%"></div></div>'
                            f'<span class="sub">추천 점수 {row["score"]:.0f}점</span><br>'
                            f'<span style="font-size:.8rem">{reason_text(row, season)}</span></div>',
                            unsafe_allow_html=True)
        with st.expander("📋 전체 상품 점수표 보기 (25종)"):
            tbl = scores.copy()
            tbl.index = [f"{ITEMS[i][1]} {ITEMS[i][0]} ({i})" for i in tbl.index]
            tbl = tbl.rename(columns={"lift": "구매배수", "demand": "데이터수요", "fit": "계절적합도",
                                      "rating": "만족도", "score": "추천점수", "category": "카테고리", "avg_price": "평균가격"})
            st.dataframe(tbl.round(2), width="stretch")
        with st.expander("🧭 추천 점수는 이렇게 계산해요 (계절 적합도 근거표)"):
            fit_explainer(season)
        worst = scores[scores["fit"] <= 0.3].index.tolist()
        if worst:
            note(f"🚫 <b>이번 시즌 비추천</b> : {', '.join(ITEMS[w][1] + ' ' + ITEMS[w][0] for w in worst)} — "
                 f"계절 적합도가 낮아서 생산을 줄이거나 다음 시즌으로 미루는 게 좋아요.")

    # ---------- (2) 컬러 · 사이즈 · 생산 수량 ----------
    with t2:
        st.markdown('<div class="sec"><small>COLOR PALETTE</small>시즌 컬러 팔레트 TOP 5</div>', unsafe_allow_html=True)
        sw = "".join(f'<div class="sw"><div style="background:{COLOR_HEX.get(k, "#EEE")}"></div>{k}<br>'
                     f'<span style="color:#888">{v:.1f}%</span></div>' for k, v in top_label(target["Color"], 5))
        st.markdown(sw, unsafe_allow_html=True)

        st.markdown('<div class="sec"><small>SIZE MIX</small>사이즈 생산 비율</div>', unsafe_allow_html=True)
        size_share = target["Size"].value_counts(normalize=True).reindex(["S", "M", "L", "XL"]).fillna(0)
        c1, c2 = st.columns([1, 2])
        sz = size_share.mul(100).rename_axis("사이즈").reset_index(name="비율")
        c1.altair_chart(bar_chart(sz, "사이즈", "비율", "타깃 고객 사이즈 비율 (%)", fmt=".1f", sort=["S", "M", "L", "XL"],
                                  height=250), width="stretch")

        # 생산 수량 배분 : 총 수량 × (상품 추천 점수 비중) × (사이즈 비율)
        weight = picks["score"] / picks["score"].sum()
        plan = pd.DataFrame({s: (qty * weight * size_share[s]).round(-1).astype(int) for s in ["S", "M", "L", "XL"]})
        plan.index = [f"{ITEMS[i][1]} {ITEMS[i][0]}" for i in plan.index]
        plan["합계"] = plan.sum(axis=1)
        with c2:
            st.markdown(f"**📦 총 {qty:,}장 생산 배분안** (추천 점수 비중 × 사이즈 비율)")
            st.dataframe(plan, width="stretch")
        stack = plan.drop(columns="합계").reset_index(names="상품").melt(id_vars="상품", var_name="사이즈", value_name="수량")
        stack["순서"] = stack["사이즈"].map({"S": 0, "M": 1, "L": 2, "XL": 3})   # S → XL 순서로 쌓기
        st.altair_chart(style(alt.Chart(stack).mark_bar().encode(
            y=alt.Y("상품:N", sort=list(plan.index), title=None), x=alt.X("수량:Q", title=None),
            color=alt.Color("사이즈:N", sort=["S", "M", "L", "XL"],
                            scale=alt.Scale(range=["#E0E0E0", INK, ACCENT, "#8C6A4F"]), legend=alt.Legend(orient="bottom")),
            order=alt.Order("순서:Q"),
            tooltip=["상품", "사이즈", "수량"]).properties(title="상품별 · 사이즈별 생산 수량", height=40 * lineup + 60)),
            width="stretch")

    # ---------- (3) 마케팅 전략 ----------
    with t3:
        pay, ship = top_label(target["Payment Method"])[0], top_label(target["Shipping Type"])[0]
        disc_t = (target["Discount Applied"] == "Yes").mean() * 100
        disc_all = (df["Discount Applied"] == "Yes").mean() * 100
        sub_t = (target["Subscription Status"] == "Yes").mean() * 100
        fast = target["Frequency"].isin(["Weekly", "Fortnightly"]).mean() * 100
        avg_age = target["Age"].mean()

        if disc_t >= disc_all + 5:
            disc_msg = f"할인 이용률 {disc_t:.0f}%로 평균({disc_all:.0f}%)보다 높아요 → <b>할인 쿠폰 반응이 좋은 고객</b>이에요. 기간 한정 쿠폰을 써 보세요."
        elif disc_t <= 5:
            disc_msg = f"할인 이용률 {disc_t:.0f}% → 할인 경험이 거의 없는 고객이에요. <b>첫 구매 웰컴 쿠폰</b>으로 유입시키는 기회예요."
        else:
            disc_msg = f"할인 이용률 {disc_t:.0f}%로 평균 수준이에요 → 전체 할인보다 <b>세트 구매 혜택</b>이 마진에 유리해요."
        sub_msg = (f"구독률 {sub_t:.0f}% → 구독 고객이 많아요. <b>멤버십 전용 선공개</b>로 만족도를 지켜요."
                   if sub_t >= 27 else f"구독률 {sub_t:.0f}% → 평균(27%)보다 낮아요. <b>구독 전환 캠페인</b>(가입 시 무료배송)이 필요해요.")
        freq_msg = (f"2주 이내로 자주 사는 고객이 {fast:.0f}% → <b>주 1회 신상품 알림</b>을 보내요."
                    if fast >= 40 else f"자주 사는 고객이 {fast:.0f}% → 알림 피로도를 줄이게 <b>월 2회 큐레이션 메시지</b>가 좋아요.")

        rows = [("🎯 핵심 액션", GOALS[goal]["action"]),
                ("📱 홍보 채널", f"{channel_by_age(avg_age)} <span style='color:#888'>(평균 {avg_age:.0f}세 기준 제안)</span>"),
                ("💳 결제 혜택", f"가장 많이 쓰는 결제수단은 <b>{pay[0]}</b>({pay[1]:.0f}%) → {PAY_BENEFIT.get(pay[0], '해당 결제수단 추가 적립')}"),
                ("🚚 배송 혜택", f"가장 선호하는 배송은 <b>{ship[0]}</b>({ship[1]:.0f}%) → 해당 배송 옵션 무료 · 우선 제공"),
                ("🏷️ 할인 정책", disc_msg), ("🤝 구독 전략", sub_msg), ("⏰ 메시지 주기", freq_msg)]
        st.markdown('<div class="sec"><small>MARKETING PLAN</small>마케팅 실행 전략</div>', unsafe_allow_html=True)
        for k, v in rows:
            st.markdown(f'<div style="display:flex;border-bottom:1px solid #EEE;padding:11px 0">'
                        f'<div style="width:140px;font-weight:800;flex-shrink:0">{k}</div><div style="line-height:1.6">{v}</div></div>',
                        unsafe_allow_html=True)
        top_item = ITEMS[picks.index[0]]
        top_color = top_label(target["Color"])[0][0]
        st.write("")
        st.markdown('<div class="sec"><small>CAMPAIGN COPY</small>캠페인 문구 예시</div>', unsafe_allow_html=True)
        note(f"{SEASON_EMOJI[season]} <b>\"{SEASON_THEME[season]}, 이번 {SEASON_KO[season]}엔 {top_color} {top_item[0]}\"</b><br>"
             f"{age_txt} 고객을 위한 {SEASON_KO[season]} 컬렉션 — {pay[0]} 결제 시 추가 혜택 · {ship[0]} 무료")

    # ---------- (4) 할인 시뮬레이션 ----------
    with t4:
        st.markdown('<div class="sec"><small>WHAT-IF</small>할인율에 따른 예상 매출</div>', unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        visitors = c1.number_input("예상 구매 고객 수 (명)", 100, 1000000, max(1000, n * 10), step=500)
        rate = c2.slider("시즌 할인율 (%)", 0, 50, 20, 5)
        aov = target["Purchase Amount (USD)"].mean()
        use = max((target["Discount Applied"] == "Yes").mean(), 0.05)   # 할인을 쓰는 고객 비율 (최소 5% 가정)

        # 가정 : 데이터상 할인 여부와 객단가는 차이가 거의 없음 → 할인 쓰는 고객만큼 매출이 할인율만큼 줄어든다
        sim = pd.DataFrame({"할인율": list(range(0, 55, 5))})
        sim["예상 매출"] = visitors * aov * (1 - sim["할인율"] / 100 * use)
        cur = visitors * aov * (1 - rate / 100 * use)
        base = visitors * aov
        m = st.columns(3)
        m[0].metric("할인 없을 때 매출", f"${base:,.0f}")
        m[1].metric(f"할인 {rate}% 적용 매출", f"${cur:,.0f}", f"{cur - base:,.0f}")
        m[2].metric("할인 이용 고객 비율", f"{use * 100:.0f}%")
        line = alt.Chart(sim).mark_line(color=INK, point=alt.OverlayMarkDef(color=INK)).encode(
            x=alt.X("할인율:Q", title="할인율 (%)"), y=alt.Y("예상 매출:Q", title=None, scale=alt.Scale(zero=False)),
            tooltip=["할인율", alt.Tooltip("예상 매출", format=",.0f")])
        dot = alt.Chart(pd.DataFrame({"할인율": [rate], "예상 매출": [cur]})).mark_circle(size=180, color=ACCENT).encode(
            x="할인율:Q", y="예상 매출:Q")
        st.altair_chart(style((line + dot).properties(height=300)), width="stretch")
        note("📌 데이터에서 할인 고객과 비할인 고객의 객단가 차이가 거의 없었어요(59.3 vs 60.1달러). 그래서 이 시뮬레이션은 "
             "<b>할인이 구매 금액을 올리지 않는다</b>고 보고 계산했어요. 할인은 매출을 키우기보다 "
             "<b>재고 소진이나 신규 유입처럼 목적이 분명할 때</b> 쓰는 게 좋아요.")

    # ---------- 결과 다운로드 ----------
    st.write("")
    report = [f"[SEASON PLAYBOOK] {season} / {age_txt} / {g_txt}{p_txt} / 목표: {goal}",
              f"타깃 고객 {n}명, 객단가 ${target['Purchase Amount (USD)'].mean():.1f}", "",
              "추천 상품 라인업"] + [f"  {i + 1}. {ITEMS[k][0]}({k}) - 점수 {r['score']:.0f}, {reason_text(r, season)}"
                                 for i, (k, r) in enumerate(picks.iterrows())] + \
             ["", "컬러 TOP5: " + ", ".join(k for k, _ in top_label(target["Color"], 5)),
              "사이즈 비율: " + ", ".join(f"{k} {v * 100:.0f}%" for k, v in size_share.items()), "",
              "생산 배분안", plan.to_string(), "", "마케팅 전략"] + \
             [f"  - {k}: " + v.replace("<b>", "").replace("</b>", "").split("<span")[0] for k, v in rows]
    st.download_button("⬇ 시즌 플레이북 다운로드 (TXT)", "\n".join(report).encode("utf-8-sig"),
                       f"season_playbook_{season}.txt", "text/plain")


# ---------------------------------------------------------------------
#  12. 05 COMPARE 페이지 (두 전략을 나란히 비교)
# ---------------------------------------------------------------------
def strategy_summary(df, season, ages, gender, persona):
    """한 가지 조건(시즌 + 타깃)의 핵심 지표와 추천 결과를 계산한다"""
    t = select_target(df, season, ages, gender, persona)
    if len(t) == 0:
        return None
    sc = score_items(df, t, season, 0.5)
    return {
        "target": t, "scores": sc, "palette": [k for k, _ in top_label(t["Color"], 5)],
        "지표": {"타깃 고객 수": len(t), "객단가($)": t["Purchase Amount (USD)"].mean(),
               "연간 구매 횟수": t["Purchases per Year"].mean(), "연간 예상 구매액($)": t["Annual Spend"].mean(),
               "할인 이용률(%)": (t["Discount Applied"] == "Yes").mean() * 100,
               "구독률(%)": (t["Subscription Status"] == "Yes").mean() * 100, "평균 평점": t["Review Rating"].mean()},
        "pay": top_label(t["Payment Method"])[0][0], "ship": top_label(t["Shipping Type"])[0][0],
    }


def compare_inputs(col, key, d_season, d_ages):
    """비교할 전략 하나의 입력 위젯 묶음"""
    with col:
        season = st.selectbox("시즌", SEASONS, index=SEASONS.index(d_season), key=f"{key}_s",
                              format_func=lambda s: f"{SEASON_EMOJI[s]} {s.upper()} · {SEASON_KO[s]}")
        ages = st.multiselect("연령대", AGE_GROUPS, default=d_ages, key=f"{key}_a", placeholder="전체 연령",
                              format_func=lambda a: f"{AGE_KO[a]} ({a})")
        c1, c2 = st.columns(2)
        gender = c1.selectbox("성별", ["전체", "Male", "Female"], key=f"{key}_g",
                              format_func=lambda g: {"전체": "전체", "Male": "남성", "Female": "여성"}[g])
        persona = c2.selectbox("페르소나", ["전체"] + list(PERSONAS), key=f"{key}_p",
                               format_func=lambda k: "전체" if k == "전체" else f'{PERSONAS[k]["emoji"]} {PERSONAS[k]["name"]}')
    return season, ages, gender, persona


def page_compare(df):
    header("05 · COMPARE", "전략 <span>A / B</span> 비교",
           "두 가지 시즌 · 타깃 조합을 나란히 놓고 고객 가치, 추천 상품, 마케팅 포인트가 어떻게 다른지 비교해요. "
           "한정된 예산과 생산량을 <b>어느 전략에 더 쓸지</b> 정할 때 사용해요.")
    ca, cb = st.columns(2, gap="large")
    ca.markdown(f'<div class="sec"><small style="color:{ACCENT}">STRATEGY A</small>전략 A</div>', unsafe_allow_html=True)
    cb.markdown('<div class="sec"><small style="color:#111">STRATEGY B</small>전략 B</div>', unsafe_allow_html=True)
    pa = compare_inputs(ca, "A", "Summer", ["18-29"])
    pb = compare_inputs(cb, "B", "Winter", ["50-59"])
    A, B = strategy_summary(df, *pa), strategy_summary(df, *pb)
    if A is None or B is None:
        st.error("😢 조건에 맞는 고객이 없는 전략이 있어요. 조건을 넓혀 주세요.")
        return

    # --- 각 전략의 추천 상품 미니 룩북 ---
    for col, R, p, tag in ((ca, A, pa, "A"), (cb, B, pb, "B")):
        with col:
            cards = "".join(
                f'<div class="lb-item">{garment_img(it, COLOR_HEX.get(R["palette"][i % len(R["palette"])], "#BBB"), p[0], True, 104)}'
                f'<div class="lb-name" style="font-size:.85rem">{COLOR_KO.get(R["palette"][i % len(R["palette"])], "")} {ITEMS[it][0]}</div></div>'
                for i, it in enumerate(R["scores"].head(4).index))
            st.markdown(f'<div class="lb" style="background:{SEASON_BG[p[0]]}"><div class="lb-grid" '
                        f'style="grid-template-columns:repeat(4,1fr)">{cards}</div></div>', unsafe_allow_html=True)
            st.markdown(f'<span class="tag {"red" if tag == "A" else ""}">고객 {R["지표"]["타깃 고객 수"]:,}명</span>'
                        f'<span class="tag">💳 {R["pay"]}</span><span class="tag">🚚 {R["ship"]}</span>', unsafe_allow_html=True)
            if R["지표"]["타깃 고객 수"] < 30:
                st.warning("표본이 30명 미만이라 결과가 흔들릴 수 있어요.")

    # --- KPI 비교표 ---
    section("KPI", "핵심 지표 비교")
    ka, kb = A["지표"], B["지표"]
    rows = []
    for k in ka:
        diff = kb[k] - ka[k]
        rows.append({"지표": k, "전략 A": round(ka[k], 1), "전략 B": round(kb[k], 1),
                     "차이 (B − A)": f"{diff:+,.1f}", "더 높은 쪽": "A" if ka[k] > kb[k] else ("B" if kb[k] > ka[k] else "-")})
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    # 전체 평균 = 100 기준 지수 차트
    overall = {"객단가($)": df["Purchase Amount (USD)"].mean(), "연간 구매 횟수": df["Purchases per Year"].mean(),
               "연간 예상 구매액($)": df["Annual Spend"].mean(), "할인 이용률(%)": (df["Discount Applied"] == "Yes").mean() * 100,
               "구독률(%)": (df["Subscription Status"] == "Yes").mean() * 100, "평균 평점": df["Review Rating"].mean()}
    idx = pd.DataFrame([{"지표": k, "전략": n, "지수": R["지표"][k] / v * 100}
                        for k, v in overall.items() for n, R in (("A", A), ("B", B))])
    bars = alt.Chart(idx).mark_bar().encode(
        x=alt.X("전략:N", title=None, axis=alt.Axis(labels=False, ticks=False)),
        y=alt.Y("지수:Q", title="전체 평균 = 100"),
        color=alt.Color("전략:N", scale=alt.Scale(domain=["A", "B"], range=[ACCENT, INK]), legend=alt.Legend(orient="top")),
        column=alt.Column("지표:N", title=None, header=alt.Header(labelOrient="bottom", labelFontSize=11)),
        tooltip=["지표", "전략", alt.Tooltip("지수", format=".0f")]).properties(width=110, height=230)
    st.altair_chart(bars.configure_view(strokeWidth=0).configure_axis(grid=False), width="content")

    # --- 상품 추천 점수 비교 (덤벨 차트) ---
    section("PRODUCT", "상품 추천 점수 비교")
    top = list(dict.fromkeys(list(A["scores"].head(6).index) + list(B["scores"].head(6).index)))
    dd = pd.DataFrame({"상품": [f"{ITEMS[i][1]} {ITEMS[i][0]}" for i in top],
                       "A": A["scores"].loc[top, "score"].values, "B": B["scores"].loc[top, "score"].values})
    long = dd.melt(id_vars="상품", var_name="전략", value_name="점수")
    y = alt.Y("상품:N", sort=alt.EncodingSortField("점수", op="max", order="descending"), title=None)
    rule = alt.Chart(dd).mark_rule(color="#CCCCCC", strokeWidth=3).encode(y=y, x="A:Q", x2="B:Q")
    pts = alt.Chart(long).mark_circle(size=160, opacity=1).encode(
        y=y, x=alt.X("점수:Q", title="추천 점수", scale=alt.Scale(zero=False)),
        color=alt.Color("전략:N", scale=alt.Scale(domain=["A", "B"], range=[ACCENT, INK]), legend=alt.Legend(orient="top")),
        tooltip=["상품", "전략", alt.Tooltip("점수", format=".0f")])
    st.altair_chart(style((rule + pts).properties(height=32 * len(top) + 40)), width="stretch")

    # --- 자동 비교 요약 + 예산 배분 제안 ---
    section("SUMMARY", "비교 요약 & 예산 배분 제안")
    tips = []
    d_aov = kb["객단가($)"] - ka["객단가($)"]
    if abs(d_aov) >= 1.5:
        hi_, lo_ = ("B", "A") if d_aov > 0 else ("A", "B")
        tips.append(f"💳 전략 {hi_}의 객단가가 ${abs(d_aov):.1f} 더 높아요 → {hi_}는 <b>프리미엄 라인</b>, {lo_}는 <b>묶음 판매로 객단가 올리기</b>")
    d_disc = kb["할인 이용률(%)"] - ka["할인 이용률(%)"]
    if abs(d_disc) >= 5:
        hi_ = "B" if d_disc > 0 else "A"
        tips.append(f"🏷️ 전략 {hi_}의 할인 이용률이 {abs(d_disc):.0f}%p 높아요 → 할인 쿠폰 예산은 <b>{hi_}</b>에 집중")
    d_freq = kb["연간 구매 횟수"] - ka["연간 구매 횟수"]
    if abs(d_freq) >= 1:
        hi_ = "B" if d_freq > 0 else "A"
        tips.append(f"🔁 전략 {hi_} 고객이 1년에 {abs(d_freq):.1f}회 더 사요 → {hi_}에는 <b>신상품 알림 주기</b>를 더 짧게")
    common = [ITEMS[i][0] for i in A["scores"].head(5).index if i in set(B["scores"].head(5).index)]
    if common:
        tips.append(f"🤝 두 전략 공통 추천 상품 : <b>{', '.join(common)}</b> → 시즌 공통 기본 라인업으로 묶어서 대량 생산하면 원가 절감")
    else:
        tips.append("🔀 두 전략의 TOP 5 상품이 겹치지 않아요 → 전략별로 <b>별도 캡슐 컬렉션</b>을 기획하는 게 좋아요")
    va = ka["타깃 고객 수"] * ka["연간 예상 구매액($)"]
    vb = kb["타깃 고객 수"] * kb["연간 예상 구매액($)"]
    share_a = va / (va + vb) * 100
    tips.append(f"💰 <b>마케팅 예산 배분 제안 : A {share_a:.0f}% · B {100 - share_a:.0f}%</b> "
                f"(고객 수 × 연간 예상 구매액 = 기대 고객 가치 비율)")
    note("<br>".join(tips))


# ---------------------------------------------------------------------
#  13. 메인 : 비밀번호 → 왼쪽 메뉴 → 페이지 표시
# ---------------------------------------------------------------------
def main():
    st.set_page_config(page_title="Seasonal Marketing Strategy System", page_icon="🛍️", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    if not password_gate():
        return

    df = get_data()

    with st.sidebar:
        st.markdown('<div class="logo">SEASONAL<br><span>MARKETING</span><br>STRATEGY<br>SYSTEM</div>'
                    '<div class="logo-sub">SPA BRAND SIMULATOR</div>', unsafe_allow_html=True)
        page = st.radio("메뉴", ["HOME", "01  DATA", "02  INSIGHT", "03  PERSONA", "04  SIMULATOR", "05  COMPARE"],
                        label_visibility="collapsed")
        st.markdown('<div class="side-note">📊 Kaggle Customer Shopping Trends<br>3,900명 · 17개 변수<br><br>'
                    'AI Business Challenge 2027</div>', unsafe_allow_html=True)

    if df is None:
        st.warning(f"📂 '{DATA_FILE}' 파일이 없어요. 01 DATA 메뉴에서 CSV 파일을 올려 주세요.")
        up = st.file_uploader("CSV 파일 올리기", type=["csv"])
        if up is not None:
            st.session_state.uploaded_df = pd.read_csv(up)
            st.rerun()
        return

    if page == "HOME":
        page_home(df)
    elif page.endswith("DATA"):
        page_data(df)
    elif page.endswith("INSIGHT"):
        page_insight(df)
    elif page.endswith("PERSONA"):
        page_persona(df)
    elif page.endswith("SIMULATOR"):
        page_simulator(df)
    else:
        page_compare(df)


if __name__ == "__main__":
    main()
