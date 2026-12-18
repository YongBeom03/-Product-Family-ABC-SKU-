# 이커머스 판매 데이터를 활용한 Product Family ABC 분석과 핵심 SKU 안전재고 최적화

12222126 박용범 · 「컴퓨팅사고와 데이터분석기초」 2026-2학기 기말 대체과제 (A형) 코드

## 받기
```bash
git clone https://github.com/YongBeom03/-Product-Family-ABC-SKU-.git
cd ./-Product-Family-ABC-SKU-
```
(또는 GitHub의 **Code → Download ZIP**)

## 준비
1. Python 3.10 이상, `pip install pandas numpy scipy matplotlib openpyxl`
2. https://archive.ics.uci.edu/dataset/502/online+retail+ii 에서 zip을 받아 `data/` 폴더에 풀기 → `data/online_retail_II.xlsx`
3. 윈도우는 `src/common.py`의 `"AppleGothic"`을 `"Malgun Gothic"`으로 바꾸기 (그래프 한글 글꼴)

## 실행 (src 폴더에서 순서대로)
```bash
cd src
python step1_preprocess.py
python step2_abc.py
python step3_safety_stock.py
python step4_seasonal.py
python step5_downshift.py
python make_flowchart.py
```

| 파일 | 하는 일 | 시간 |
| --- | --- | --- |
| `step1_preprocess.py` | 엑셀→CSV, 취소·비상품·중복 제거, 상품명 키워드로 제품군 분류 | 약 1분 |
| `step2_abc.py` | 제품군 ABC, SKU ABC, 계절성 히트맵 (그림 1~3) | 약 10초 |
| `step3_safety_stock.py` | 안전재고 3가지 계산법, 민감도 분석, Year2 백테스트, 정책 ①~⑧ (그림 4~7) | 약 15초 |
| `step4_seasonal.py` | 계절별 안전재고 정책 ②, ⑨~⑫ (그림 8) | 약 5초 |
| `step5_downshift.py` | 하향 선행 전환 ⑬, SKU 선별 상향 ⑭, 비수기 초과재고 진단 (그림 9) | 약 10초 |
| `make_flowchart.py` | 분석 순서도 (그림 0) | 몇 초 |

분석 가정(ABC 기준, 서비스 수준, 리드타임, 주문량, 난수 시드)은 모두 `src/common.py`에 있습니다. 값을 바꿔 다시 실행해 보세요.

## 결과
- `outputs/*.csv`: 단계별 결과표 (보고서 표의 원본). `clean_sales.csv`(117MB)는 용량 때문에 압축파일에서 뺐으며 step1을 실행하면 다시 생깁니다.
- `figures/*.png`: 보고서 그림 0~9

## 데이터 출처
Chen, D. (2012). Online Retail II [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5CG6D (CC BY 4.0)
