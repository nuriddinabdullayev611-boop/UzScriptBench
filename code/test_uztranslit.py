from uztranslit import normalize_mixed, convert, lat_to_lat26, cyr_to_lat, mix

CASES = [  # (CYR, LAT, LAT26) — examples incl. those on the official page
    ("шаҳар", "shahar", "şahar"),
    ("ишлаш", "ishlash", "işlaş"),
    ("чой", "choy", "çoy"),
    ("кеча", "kecha", "keça"),
    ("ғалаба", "gʻalaba", "ğalaba"),
    ("боғ", "bogʻ", "boğ"),
    ("ўзбек", "oʻzbek", "özbek"),
    ("кўл", "koʻl", "köl"),
    ("тонг", "tong", "tong"),
    ("маъно", "maʼno", "maʼno"),
    ("Ер", "Yer", "Yer"),
    ("Тошкент", "Toshkent", "Toşkent"),
    ("ЎЗБЕКИСТОН", "OʻZBEKISTON", "ÖZBEKISTON"),
    ("Шавкат", "Shavkat", "Şavkat"),
    ("эшик", "eshik", "eşik"),
    ("революция", "revolyutsiya", "revolyutsiya"),
]


def test_all():
    bad = 0
    for cyr, lat, lat26 in CASES:
        got = {"CYR->LAT": convert(cyr, "CYR", "LAT"), "CYR->LAT26": convert(cyr, "CYR", "LAT26"),
               "LAT->LAT26": convert(lat, "LAT", "LAT26"), "LAT26->LAT": convert(lat26, "LAT26", "LAT"),
               "LAT->CYR": convert(lat, "LAT", "CYR"), "LAT26->CYR": convert(lat26, "LAT26", "CYR")}
        exp = {"CYR->LAT": lat, "CYR->LAT26": lat26, "LAT->LAT26": lat26, "LAT26->LAT": lat,
               "LAT->CYR": cyr, "LAT26->CYR": cyr}
        for k in got:
            if got[k] != exp[k]:
                bad += 1
                print(f"FAIL {k}: {cyr}/{lat}/{lat26} -> {got[k]!r} (want {exp[k]!r})")
    # apostrophe variants all normalise
    for v in ["o'zbek", "o‘zbek", "o’zbek", "o`zbek"]:
        assert lat_to_lat26(v) == "özbek", v
    print(mix("Bugun Toshkentda havo issiq boʻladi", ["LAT", "CYR", "LAT26"], 0.5, seed=1))
    # mixed-script normalisation restores the LAT form of every case
    for cyr, lat, lat26 in CASES:
        for m in (cyr, lat26, mix(lat, ["LAT", "CYR", "LAT26"], 0.5, seed=3)):
            if normalize_mixed(m) != lat:
                bad += 1
                print(f"FAIL normalize_mixed: {m!r} -> {normalize_mixed(m)!r} (want {lat!r})")
    print(f"{len(CASES)*6 - bad}/{len(CASES)*6} directional checks passed")


if __name__ == "__main__":
    test_all()
