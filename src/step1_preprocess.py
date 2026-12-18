"""
STEP 1. 데이터 전처리 + Product Family(제품군) 분류
------------------------------------------------------
입력 : data/online_retail_II.csv  (UCI Online Retail II, 2009-12 ~ 2011-12)
출력 : outputs/clean_sales.csv       (정제된 판매 라인)
       outputs/cleaning_log.csv      (정제 단계별 남은 행 수)
       outputs/family_rules.csv      (제품군 분류 규칙)

실행 : python src/step1_preprocess.py   (프로젝트 폴더에서)
"""
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)

# ---------------------------------------------------------------
# 1) 원본 로드 (엑셀 2개 시트를 합쳐 CSV로 저장해 둔 파일)
#    처음이라면 아래 주석을 풀어 엑셀 -> CSV 변환을 한 번 실행하세요 (약 1분)
# ---------------------------------------------------------------
csv_path = ROOT / "data" / "online_retail_II.csv"
if not csv_path.exists():
    sheets = pd.read_excel(ROOT / "data" / "online_retail_II.xlsx", sheet_name=None)
    pd.concat(sheets.values(), ignore_index=True).to_csv(csv_path, index=False)

df = pd.read_csv(csv_path, dtype={"Invoice": str, "StockCode": str},
                 parse_dates=["InvoiceDate"])
log = [("원본", len(df))]

# ---------------------------------------------------------------
# 2) 전체 주문이 취소된 라인 제거
#    취소 송장(C로 시작)은 같은 고객·같은 상품·같은 수량의 원 주문과 짝을 이룬다.
#    → 짝이 맞는 원 주문도 함께 지워야 '실제 수요'만 남는다.
#    (예: 80,995개 주문 후 바로 취소된 PAPER CRAFT LITTLE BIRDIE)
# ---------------------------------------------------------------
is_cancel = df["Invoice"].str.startswith("C")
cancel = df[is_cancel].copy()
cancel["Quantity"] = -cancel["Quantity"]
key = ["Customer ID", "StockCode", "Quantity"]
matched = (df[~is_cancel].reset_index()
           .merge(cancel[key].drop_duplicates(), on=key, how="inner"))
# 동일 수량 소량 주문이 우연히 겹치는 경우를 피하려고 대량(>= 1,000개) 주문만 짝지어 제거
big_cancelled = matched.loc[matched["Quantity"] >= 1000, "index"]
df = df[~is_cancel].drop(index=big_cancelled, errors="ignore")
log.append(("취소 송장 + 대량 취소 원주문 제거", len(df)))

# 3) 수량·단가가 0 이하인 행 제거 (반품, 무상 조정 등)
df = df[(df["Quantity"] > 0) & (df["Price"] > 0)]
log.append(("수량/단가 0 이하 제거", len(df)))

# 4) 상품이 아닌 코드 제거 (POST=배송비, M=수동조정, DOT, BANK CHARGES, gift 쿠폰 등)
#    실제 상품 코드는 '숫자 5자리'로 시작한다.
df = df[df["StockCode"].str.match(r"^\d{5}")]
log.append(("비상품 코드 제거(배송비·수수료 등)", len(df)))

# 5) 상품명 결측 및 완전 중복 행 제거
df = df.dropna(subset=["Description"]).drop_duplicates()
log.append(("상품명 결측·중복 제거", len(df)))

# 6) 분석 기간: 정확히 2년 (마지막 2011-12월은 9일치뿐이라 제외)
#    Year1(학습) 2009-12-01 ~ 2010-11-30 / Year2(검증) 2010-12-01 ~ 2011-11-30
df = df[df["InvoiceDate"] < "2011-12-01"]
df["Period"] = (df["InvoiceDate"] >= "2010-12-01").map({False: "Y1", True: "Y2"})
log.append(("분석 기간 2009-12 ~ 2011-11 (24개월)", len(df)))

df["Revenue"] = df["Quantity"] * df["Price"]
df["Date"] = df["InvoiceDate"].dt.normalize()

# ---------------------------------------------------------------
# 7) Product Family 분류
#    데이터에 카테고리 열이 없으므로 상품명 키워드 규칙으로 직접 만든다.
#    규칙은 '위에서부터 먼저 맞는 것'이 이긴다 (순서가 중요!)
#    예) 'CHRISTMAS CARD' → 크리스마스가 위에 있으므로 Seasonal
#        'HOT WATER BOTTLE' → Textile이 Kitchen(BOTTLE)보다 위
#        'CAKE CASES' → Kitchen(CAKE)이 Bags&Storage(CASE)보다 위
# ---------------------------------------------------------------
FAMILY_RULES = [
    ("Seasonal",          r"CHRISTMAS|XMAS|EASTER|ADVENT|SANTA|REINDEER|SNOWFLAKE|NOEL|HALLOWEEN"),
    ("Textile & Warmers", r"HOT WATER BOTTLE|HAND WARMER|HANDWARMER|BLANKET|SCARF|GLOVE|SLIPPER|TOWEL|APRON|THROW|TEA COSY"),
    ("Kitchen & Dining",  r"\bMUG|\bCUP|PLATE|BOWL|CUTLERY|CAKE|\bTEA\b|TEAPOT|COFFEE|\bDISH|TRAY|BAKING|\bJUG\b|NAPKIN|SPOON|PANTRY|KITCHEN|BOTTLE|RECIPE|JAM|LUNCH BOX|BEAKER|TUMBLER|EGG CUP|CHOPSTICK|BISCUIT|SUGAR|SAUCER|PLACEMAT|COASTER|TEA TOWEL|DOILY|DOILIES|PICNIC|STRAW"),
    ("Candles & Lighting",r"CANDLE|LIGHT|LANTERN|LAMP|INCENSE|TEALIGHT|LED\b|CHANDELIER|OIL BURNER"),
    ("Bags & Storage",    r"\bBAG|BOX|\bTIN\b|TINS\b|BASKET|STORAGE|\bJAR|HAMPER|\bCASE|PURSE|WASHBAG|SHOPPER|TOTE|CRATE|DRAWER"),
    ("Jewellery & Access.",r"NECKLACE|BRACELET|EARRING|\bRING\b|CHARM|\bBEAD|DIAMANTE|HAIR|BROOCH|\bCLIP|UMBRELLA|KEYRING|KEY RING|BANGLE|PENDANT|SUNGLASSES|COMB|MAKEUP|COMPACT MIRROR"),
    ("Stationery & Wrap", r"\bCARD|WRAP|PAPER|NOTEBOOK|PENCIL|\bPEN\b|PENS\b|STICKER|TAPE|ENVELOPE|CALENDAR|\bBOOK|RIBBON|GIFT TAG|CHALK|ERASER|RUBBER|NOTE PAD|NOTEPAD|STAMP|DIARY|JOURNAL|BOOKMARK|ORGANISER|RULER"),
    ("Party & Kids",      r"PARTY|BALLOON|\bTOY|GAME|DOLLY|\bDOLL|PLAYHOUSE|JIGSAW|CHILDRENS|CHILDREN'S|SPACEBOY|BIRTHDAY|BUNNY|SOFT|\bKIT\b|SKIPPING|BUBBLE|PUPPET|SPINNING TOP|BUNTING|DOMINO|CRAYON|COLOURING|TEDDY|MAGIC"),
    ("Garden & Outdoor",  r"GARDEN|\bPLANT|BIRD|WATERING|SEED|OUTDOOR|FLOWER POT|PLANTER|BIRDHOUSE|FEEDER|HERB|GNOME|PEG"),
    ("Home Decor",        r"FRAME|MIRROR|CLOCK|SIGN|CUSHION|DOORMAT|HOOK|WALL|ORNAMENT|DECORATION|HANGING|GARLAND|VASE|DOORSTOP|CABINET|TILE|PLAQUE|WREATH|HEART|DOOR|CHALKBOARD|SHELF|WICKER|STAND|BELL|WIND CHIME|CHIME|FLOWER|ROSE|PHOTO|MAGNET|COAT RACK|HOLDER|DECORATIVE|FAN|BLOCK WORD|LETTERS"),
]


def classify(desc: str) -> str:
    d = str(desc).upper()
    for family, pattern in FAMILY_RULES:
        if re.search(pattern, d):
            return family
    return "Other"


# 상품코드마다 대표 상품명(가장 많이 쓰인 이름) 1개를 정해 분류 → 같은 SKU가 두 제품군으로 갈리지 않음
rep_desc = (df.groupby("StockCode")["Description"]
              .agg(lambda s: s.value_counts().index[0]))
family_map = rep_desc.map(classify)
df["Description"] = df["StockCode"].map(rep_desc)
df["Family"] = df["StockCode"].map(family_map)

df[["Invoice", "StockCode", "Description", "Family", "Quantity", "Price",
    "Revenue", "InvoiceDate", "Date", "Period", "Customer ID", "Country"]] \
    .to_csv(OUT / "clean_sales.csv", index=False)
pd.DataFrame(log, columns=["단계", "남은 행 수"]).to_csv(OUT / "cleaning_log.csv", index=False)
pd.DataFrame(FAMILY_RULES + [("Other", "(어느 규칙에도 해당 없음)")],
             columns=["Family", "키워드 정규식"]).to_csv(OUT / "family_rules.csv", index=False)

# 분류 검증용: 제품군별 무작위 샘플 5개씩 저장 (사람이 눈으로 확인)
sample = (rep_desc.to_frame("Description").assign(Family=family_map)
          .groupby("Family", group_keys=False).apply(lambda g: g.sample(min(5, len(g)), random_state=1)))
sample.to_csv(OUT / "family_check_sample.csv")

print(pd.DataFrame(log, columns=["step", "rows"]).to_string(index=False))
cov = df.groupby("Family").agg(SKUs=("StockCode", "nunique"), Revenue=("Revenue", "sum"))
cov["Rev%"] = (cov["Revenue"] / cov["Revenue"].sum() * 100).round(1)
print(cov.sort_values("Revenue", ascending=False))
