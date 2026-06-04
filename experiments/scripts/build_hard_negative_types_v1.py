import json
import re
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent.parent
INPUT_CSV = ROOT / "model" / "test" / "hard_negative_eval.csv"
OUTPUT_CSV = ROOT / "model" / "test" / "hard_negative_eval_typed_v1.csv"
OUTPUT_JSON = ROOT / "model" / "test" / "hard_negative_type_distribution_v1.json"


TYPE_RULES = {
    "금융_정상": [
        r"은행", r"카드", r"대출", r"이체", r"출금", r"입금", r"계좌", r"잔고", r"거래내역", r"상담원", r"납부", r"보험",
    ],
    "공공기관_정상": [
        r"검찰", r"검찰청", r"경찰", r"경찰청", r"금융감독원", r"국세청", r"건강보험", r"행정", r"민원", r"법률",
    ],
    "가족지인_긴급": [
        r"어머님", r"아버님", r"엄마", r"아빠", r"친구", r"지인", r"돈 좀", r"송금", r"급해", r"부탁",
    ],
    "택배예약인증": [
        r"택배", r"배송", r"문 앞", r"예약", r"인증", r"인증번호", r"본인확인", r"비밀번호", r"업데이트", r"링크",
    ],
    "콜센터_상담": [
        r"고객센터", r"문의", r"상담", r"접수", r"처리", r"교재", r"프로그램", r"등록금", r"서비스",
    ],
}


def classify_type(text: str) -> str:
    t = str(text)
    for hn_type, patterns in TYPE_RULES.items():
        for p in patterns:
            if re.search(p, t):
                return hn_type
    if len(t) >= 80:
        return "긴_일반대화"
    return "기타_일반대화"


def main():
    if not INPUT_CSV.exists():
        raise FileNotFoundError(f"입력 파일 없음: {INPUT_CSV}")

    df = pd.read_csv(INPUT_CSV)
    if "text" not in df.columns:
        raise ValueError("hard_negative_eval.csv에 text 컬럼이 없습니다.")

    df["hn_type"] = df["text"].fillna("").astype(str).apply(classify_type)
    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8-sig")

    dist = (
        df.groupby(["task", "split", "hn_type"])
        .size()
        .reset_index(name="rows")
        .sort_values(["task", "split", "rows"], ascending=[True, True, False])
    )
    report = {
        "input": str(INPUT_CSV),
        "output": str(OUTPUT_CSV),
        "total_rows": int(len(df)),
        "distribution": dist.to_dict(orient="records"),
    }
    OUTPUT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"saved: {OUTPUT_CSV}")
    print(f"saved: {OUTPUT_JSON}")


if __name__ == "__main__":
    main()
