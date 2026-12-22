"""場コード・パス・URL設定"""
from datetime import datetime, timedelta, timezone
from pathlib import Path

# クラウド(GitHub Actions)のランナーはUTCで動くため、「今日」は必ずJSTで判定する
JST = timezone(timedelta(hours=9))


def jst_today():
    return datetime.now(JST).date()

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_RAW_DIR = PROJECT_DIR / "data_raw"
DB_PATH = PROJECT_DIR / "boat.db"
MODEL_PATH = PROJECT_DIR / "models" / "lgbm_win.txt"
MODEL_TOP3_PATH = PROJECT_DIR / "models" / "lgbm_top3.txt"  # 超混戦専用順位(3着内モデル)

# 本命勝負所の対象場(場別ウォークフォワード検証(2026-07)で「最大1発を除いても
# 回収率100%超・5期間中3期間以上黒字・荒れ注意の出現率が十分」を満たした場。
# 戸田(2)は回収率79.5%・黒字1/5期間で対象から除外した)。
TARGET_VENUE_CODES = [3, 4, 8, 13, 20]  # 江戸川・平和島・常滑・尼崎・若松

# 本命の選別対象場。2026-09-21ケンさん決定で「現行5場」の絞りを廃止し全24場から選ぶ
# (5場・帯・低い順の補強の重ね掛けが検証結果に誤解を与えた可能性)。
# TARGET_VENUE_CODESは場別ページ・気象・要オッズ確認(30〜35%帯)の表示用に残す。
HONMEI_VENUE_CODES = list(range(1, 25))

# === v2(ケンさん案・2026-07-18ユーザー決定/検証はtest/verify_ken_v2*.py) ===
# 予測は全24場で行い、購入対象は
#   本命   = 全24場(HONMEI_VENUE_CODES)×1位勝率22.5〜30%の全レース(2026-10-28ケンさん指示で
#            件数上限と予算制限を外し、モデル1位×帯22.5〜30%をすべてLINE通知する。HONMEI_CAP=None)
#   超混戦 = 全場×1位勝率がKONSEN_PROB_MAX未満(市場も予測できない本物の混戦。
#            エッジの本体。walk-forwardで回収率387%/最大1発除き312%)
# の和集合。旧・準勝負所は「要注目」(観測専用・購入なし)に再定義する。
KONSEN_PROB_MAX = 0.20  # 超混戦の閾値(帯検証: 20〜25%帯は他19場で回収率92%のため20%固定)
HONMEI_PROB_MAX = 0.30  # 本命の判定閾値(2026-07-20ユーザー決定で35%→30%。28〜35%帯は
                        # 利益貢献ゼロの詰め物で、30%は利益維持のまま投資-25%・DD-30%。
                        # 検証: test/verify_honmei_threshold.py。表示上の「荒れ注意」
                        # ラベル(bucket_ofの0.35)は据え置き。30〜35%帯は要注目で前向き観測)
HONMEI_CAP = None       # 本命の1日上限。None=上限なし・予算制限なし(2026-10-28〜。旧: 4=検証⑰cap4×1,400円)
DAILY_BUDGET = 10200    # 日次予算上限。超混戦は超過許可・本命は残予算内(ケンさん設計)
KONSEN_UNIT = 2000      # 超混戦1レースの予算(⑬構成)
HONMEI_UNIT = 1400      # 本命の選別用予算単位(検証済み選別ルールを維持。実際の構成はH静的スリム1,000円)
ATTENTION_CAP = 4       # 要注目(観測枠)の1日上限(本命6+要注目4=従来の表示規模10を維持)

# 舟券が買えない時間帯(公式メンテナンス等)。締切がこの窓[start, end)にかかるレースは
# 購入対象(本命/超混戦)から外して要注目(観測・購入0点)へ回す。これにより実購入・採点・
# 税集計・成績まとめから自動的に除外される(「買えなかったレース」を成績に混ぜない)。
# 文字列は "YYYY-MM-DD HH:MM:SS"(races.deadline_timeと同形式・辞書順比較で判定)。
PURCHASE_BLACKOUTS = [
    # 2026-07-19 21:00〜7/20 12:20 システムメンテナンス。7/20は12:30以降に締切の
    # あるレース(=12:30以降に買えるレース)だけを購入対象にする(ユーザー指定)。
    ("2026-07-19 21:00:00", "2026-07-20 12:30:00"),
]

# この日以降の「実際」は、購入記録(docs/data/purchases.json・extra_purchases.json)が
# ある分だけを数える(2026-12-22ケンさん承認)。それより前は「言及がなければ推奨どおり
# 買った」。紙上運用の日を実購入として計上し、確定申告の集計が過大になっていたため。
PURCHASE_RECORD_SINCE = "2026-08-11"


def is_buyable(deadline_time) -> bool:
    """締切がメンテナンス等の購入不可窓に入っていないか。締切不明は安全側でFalse"""
    if not deadline_time:
        return False
    return not any(start <= deadline_time < end for start, end in PURCHASE_BLACKOUTS)

# 予測対象場の座標(Open-Meteoの気象予報取得用。数kmの誤差は許容)
VENUE_COORDS = {
    3: (35.688, 139.883),   # 江戸川
    4: (35.578, 139.735),   # 平和島
    8: (34.887, 136.832),   # 常滑
    13: (34.717, 135.427),  # 尼崎
    20: (33.906, 130.813),  # 若松
}

# GitHub Pagesの公開先(LINE通知の本文にレポートURLを載せるため)
PAGES_URL = "https://romancedawn59.github.io/boat-yosou"

VENUE_NAMES = {
    1: "桐生", 2: "戸田", 3: "江戸川", 4: "平和島", 5: "多摩川", 6: "浜名湖",
    7: "蒲郡", 8: "常滑", 9: "津", 10: "三国", 11: "びわこ", 12: "住之江",
    13: "尼崎", 14: "鳴門", 15: "丸亀", 16: "児島", 17: "宮島", 18: "徳山",
    19: "下関", 20: "若松", 21: "芦屋", 22: "福岡", 23: "唐津", 24: "大村",
}

# データ源: BoatraceOpenAPI (非公式・MITライセンス・GitHub Pages配信)
# 旧公式オープンデータ(www1.mbrace.or.jp/od2)は2025-03-05でサービス終了。
# programs(番組表)v3は2023-05-01以降の全アーカイブあり。
# results(競走成績)はv3へ移行済み(2026-07: v2はレガシー扱いで将来更新停止の可能性
# があるため。過去1年分以上のアーカイブがv3にあることは確認済み)。
BASE_URL = "https://boatraceopenapi.github.io"
PROGRAMS_URL_TMPL = BASE_URL + "/programs/v3/{yyyy}/{yyyymmdd}.json"
RESULTS_URL_TMPL = BASE_URL + "/results/v3/{yyyy}/{yyyymmdd}.json"

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
)

REQUEST_INTERVAL_SEC = 1.0  # サーバー負荷配慮のための待機

# collect.pyを引数なしで実行した際、DBが空なら今日からこの日数分だけ遡って収集する。
# resultsの保持期間(約1年)に合わせている。
DEFAULT_LOOKBACK_DAYS = 350
