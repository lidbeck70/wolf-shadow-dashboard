"""commodity_leverage/config.py — tal för Råvaruhävstång-fliken."""

# Kurshävstång: veckoavkastning för aktien mot råvaran
BETA_YEARS = 3                     # mätfönster
BETA_MIN_WEEKS = 52                # färre veckor → DATA_GAP
BETA_MIN_SIDE_WEEKS = 15           # minst så många upp- resp. nedveckor för upp/ned-beta
BETA_PERIOD = "5y"                 # hämtas (delad priscache), sedan kapas till BETA_YEARS
# R² för kursbetat: under det här är sambandet svagt (visas, men märks)
BETA_WEAK_R2 = 0.15
# Upp mot ned: upp-beta minst så här mycket över ned-beta → asymmetri
ASYMMETRY_MIN_GAP = 0.2

MAX_TICKERS = 8

# "Aktien vid råvara −30 %": kursbeta × chocken. Vid fall används beta i
# nedveckor när den finns (det är den relevanta), annars hela betat.
STOCK_SHOCK_PCT = -30.0

# Råvaror med prisserie på Yahoo (samma som Snabbkollens Commodity Leverage) — metaller, energi, jordbruk och skog
COMMODITY_LABELS = {"guld": "Guld", "silver": "Silver", "platina": "Platina", "palladium": "Palladium",
                    "koppar": "Koppar", "aluminium": "Aluminium", "stal": "Stål", "jarnmalm": "Järnmalm",
                    "olja": "Olja", "naturgas": "Naturgas",
                    "vete": "Vete", "majs": "Majs", "soja": "Soja", "socker": "Socker", "kaffe": "Kaffe",
                    "kakao": "Kakao", "skog": "Skog (trävaror)"}
# Listan Råvara i fliken: samma plus uran (Sprott-serien U-UN.TO), efter naturgasen. Uran står utanför
# COMMODITY_LABELS eftersom Thors Råvara-flik läser den som "hävstångsmotorn täcker" och där visas uran utan hävstång.
_ENERGY_END = list(COMMODITY_LABELS).index("naturgas") + 1
PICKER_LABELS = dict([*list(COMMODITY_LABELS.items())[:_ENERGY_END], ("uran", "Uran"),
                      *list(COMMODITY_LABELS.items())[_ENERGY_END:]])
AUTO = "Auto (bolagets tema)"
# Var råvaran kom ifrån när den inte slogs upp direkt (asymmetry.quick_data: commodity_source) — visas efter namnet
SOURCE_NOTE = {"bransch": "ur Yahoos bransch", "namn": "ur namnet", "Börsdatas bransch": "ur Börsdatas bransch"}
# Ett svar där Yahoo inte svarade och råvaran blev okänd sparas bara så här länge (sekunder) — sedan försöker
# fliken igen (samma väntan som ember.regime.THEME_RETRY_S)
FAILED_TTL_S = 300
# Fritt pris för ett valt bolag: steg i % mot dagens råvarupris
CUSTOM_PCT_RANGE = (-50, 150)
