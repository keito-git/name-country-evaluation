#!/usr/bin/env python3
"""Build the state-level benchmark from NaNa.

Order of operations: label mapping -> de-duplication -> ambiguity removal ->
test/dev sampling from the uncapped pool -> per-class cap on train only.

Labels: a class is a UN member state. Constituent-country labels are mapped to
the state (English and Welsh -> United Kingdom); dependencies are excluded.
Regions: UN M49 (intermediate region where M49 defines one, else subregion);
continents: the five M49 regions. No region boundary is set by the author.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

# M49 region -> (continent, {state: [NaNa labels]})
M49 = {
 "Northern Africa": ("Africa", {"Algeria": ["Algerian"], "Egypt": ["Egyptian"], "Libya": ["Libyan"], "Morocco": ["Moroccan"], "Sudan": ["Sudanese"], "Tunisia": ["Tunisian"]}),
 "Eastern Africa": ("Africa", {"Burundi": ["Burundian"], "Comoros": ["Comorian"], "Djibouti": ["Djiboutian"], "Eritrea": ["Eritrean"], "Ethiopia": ["Ethiopian"], "Kenya": ["Kenyan"], "Madagascar": ["Malagasy"], "Malawi": ["Malawian"], "Mauritius": ["Mauritian"], "Mozambique": ["Mozambican"], "Rwanda": ["Rwandan"], "Somalia": ["Somali"], "Uganda": ["Ugandan"], "Tanzania": ["Tanzanian"], "Zambia": ["Zambian"]}),
 "Middle Africa": ("Africa", {"Angola": ["Angolan"], "Cameroon": ["Cameroonian"], "Chad": ["Chadian"], "Equatorial Guinea": ["Equatoguinean"], "Gabon": ["Gabonese"]}),
 "Southern Africa": ("Africa", {"Botswana": ["Botswana"], "Eswatini": ["Swazi"], "Namibia": ["Namibian"]}),
 "Western Africa": ("Africa", {"Benin": ["Beninese"], "Burkina Faso": ["Burkinabé"], "Gambia": ["Gambian"], "Ghana": ["Ghanaian"], "Guinea": ["Guinean"], "Liberia": ["Liberian"], "Mali": ["Malian"], "Mauritania": ["Mauritanian"], "Niger": ["Nigerien"], "Nigeria": ["Nigerian"], "Senegal": ["Senegalese"], "Togo": ["Togolese"]}),
 "Caribbean": ("Americas", {"Bahamas": ["Bahamian"], "Barbados": ["Barbadian"], "Cuba": ["Cuban"], "Grenada": ["Grenadian"], "Haiti": ["Haitian"], "Jamaica": ["Jamaican"], "Saint Vincent and the Grenadines": ["Vincentian"]}),
 "Central America": ("Americas", {"Belize": ["Belizean"], "El Salvador": ["Salvadoran"], "Guatemala": ["Guatemalan"], "Honduras": ["Honduran"], "Mexico": ["Mexican"], "Nicaragua": ["Nicaraguan"], "Panama": ["Panamanian"]}),
 "South America": ("Americas", {"Argentina": ["Argentine"], "Bolivia": ["Bolivian"], "Brazil": ["Brazilian"], "Chile": ["Chilean"], "Colombia": ["Colombian"], "Ecuador": ["Ecuadorian"], "Guyana": ["Guyanese"], "Paraguay": ["Paraguayan"], "Peru": ["Peruvian"], "Suriname": ["Surinamese"], "Uruguay": ["Uruguayan"], "Venezuela": ["Venezuelan"]}),
 "Northern America": ("Americas", {"Canada": ["Canadian"], "United States": ["American"]}),
 "Central Asia": ("Asia", {"Kazakhstan": ["Kazakh"], "Kyrgyzstan": ["Kyrgyz"], "Tajikistan": ["Tajik"], "Uzbekistan": ["Uzbek"]}),
 "Eastern Asia": ("Asia", {"China": ["Chinese"], "Japan": ["Japanese"], "Mongolia": ["Mongolian"]}),
 "South-eastern Asia": ("Asia", {"Brunei": ["Bruneian"], "Cambodia": ["Cambodian"], "Indonesia": ["Indonesian"], "Laos": ["Lao"], "Malaysia": ["Malaysian"], "Myanmar": ["Burmese"], "Philippines": ["Filipino"], "Singapore": ["Singaporean"], "Thailand": ["Thai"], "Viet Nam": ["Vietnamese"]}),
 "Southern Asia": ("Asia", {"Afghanistan": ["Afghan"], "Bangladesh": ["Bangladeshi"], "Bhutan": ["Bhutanese"], "India": ["Indian"], "Iran": ["Iranian"], "Maldives": ["Maldivian"], "Nepal": ["Nepalese"], "Pakistan": ["Pakistani"]}),
 "Western Asia": ("Asia", {"Armenia": ["Armenian"], "Azerbaijan": ["Azerbaijani"], "Bahrain": ["Bahraini"], "Cyprus": ["Cypriot"], "Georgia": ["Georgian"], "Iraq": ["Iraqi"], "Israel": ["Israeli"], "Jordan": ["Jordanian"], "Kuwait": ["Kuwaiti"], "Lebanon": ["Lebanese"], "Oman": ["Omani"], "Qatar": ["Qatari"], "Saudi Arabia": ["Saudi"], "Syria": ["Syrian"], "United Arab Emirates": ["Emirati"], "Yemen": ["Yemeni"]}),
 "Eastern Europe": ("Europe", {"Belarus": ["Belarusian"], "Bulgaria": ["Bulgarian"], "Czechia": ["Czech"], "Hungary": ["Hungarian"], "Moldova": ["Moldovan"], "Romania": ["Romanian"], "Russia": ["Russian"], "Slovakia": ["Slovak"], "Ukraine": ["Ukrainian"]}),
 "Northern Europe": ("Europe", {"Estonia": ["Estonian"], "Ireland": ["Irish"], "Latvia": ["Latvian"], "Lithuania": ["Lithuanian"], "Norway": ["Norwegian"], "United Kingdom": ["British", "English", "Welsh"]}),
 "Southern Europe": ("Europe", {"Albania": ["Albanian"], "Andorra": ["Andorran"], "Greece": ["Greek"], "Italy": ["Italian"], "Malta": ["Maltese"], "Montenegro": ["Montenegrin"], "North Macedonia": ["Macedonian"], "Portugal": ["Portuguese"], "San Marino": ["Sammarinese"]}),
 "Western Europe": ("Europe", {"Austria": ["Austrian"], "Belgium": ["Belgian"], "France": ["French"], "Germany": ["German"], "Netherlands": ["Dutch"]}),
 "Australia and New Zealand": ("Oceania", {"Australia": ["Australian"]}),
 "Melanesia": ("Oceania", {"Vanuatu": ["Vanuatuan"]}),
 "Micronesia": ("Oceania", {"Kiribati": ["I-Kiribati"], "Marshall Islands": ["Marshallese"], "Nauru": ["Nauruan"], "Palau": ["Palauan"]}),
 "Polynesia": ("Oceania", {"Samoa": ["Samoan"], "Tonga": ["Tongan"], "Tuvalu": ["Tuvaluan"]}),
}

# Every NaNa label that is not mapped must appear here with a reason.
EXCLUDED = {
 "not a UN member state": ["Taiwanese", "Palestinian"],
 "dependency or autonomous territory": ["Faroese", "Bermudian", "Manx", "Gibraltarian", "Aruban"],
 "ethnolinguistic or substate community": ["Catalan", "Tamil", "Basque", "Tibetan", "Breton", "Syriac", "Sotho", "Bosniak"],
 "label denotes more than one state": ["Korean", "Dominican", "Congolese"],
 # Noun form only; the adjectival form (e.g. Swedish) is missing from NaNa,
 # so the surviving names are not a usable sample of the state.
 "noun-form fragment of a missing class": ["Slovene", "Turk", "Finn", "Serb", "Dane"],
}


def read(raw: Path, split: str):
    def lines(ext):
        x = (raw / f"{split}.{ext}").read_text(encoding="utf-8").split("\n")
        return x[:-1] if x[-1] == "" else x
    names, labels = lines("src"), lines("tgt")
    assert len(names) == len(labels), split
    return [(" ".join(unicodedata.normalize("NFC", n).split()), l.strip()) for n, l in zip(names, labels)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--min-names", type=int, default=100)
    ap.add_argument("--n-balanced", type=int, default=30)
    ap.add_argument("--n-natural", type=int, default=5000)
    ap.add_argument("--n-dev", type=int, default=10)
    ap.add_argument("--cap", type=int, default=800)
    ap.add_argument("--seed", type=int, default=20261130)
    a = ap.parse_args()
    if a.out.exists():
        raise SystemExit(f"refusing to overwrite {a.out}")

    l2s, s2r, r2c = {}, {}, {}
    for region, (cont, states) in M49.items():
        r2c[region] = cont
        for st, labs in states.items():
            s2r[st] = region
            for lab in labs:
                assert lab not in l2s, lab
                l2s[lab] = st
    reason = {lab: why for why, labs in EXCLUDED.items() for lab in labs}
    assert not set(l2s) & set(reason)

    rows = [r for s in ("train", "dev", "test") for r in read(a.raw, s)]
    raw_counts = Counter(l for _, l in rows)
    unaccounted = set(raw_counts) - set(l2s) - set(reason)
    assert not unaccounted, f"labels without a decision: {unaccounted}"
    assert not (set(l2s) | set(reason)) - set(raw_counts), (set(l2s) | set(reason)) - set(raw_counts)

    # Ambiguity is checked on all rows, so a name that also carries an excluded
    # label is removed as well. Case variants count as the same name.
    seen, surface = defaultdict(set), {}
    for n, l in rows:
        if not n:
            continue
        seen[n.casefold()].add(l2s.get(l, f"excluded:{l}"))
        surface.setdefault(n.casefold(), n)
    pool, n_ambiguous = defaultdict(list), 0
    for key, st in seen.items():
        if len(st) > 1:
            n_ambiguous += 1
            continue
        s = next(iter(st))
        if not s.startswith("excluded:"):
            pool[s].append(surface[key])
    sizes = {s: len(v) for s, v in pool.items()}
    states = sorted(s for s, n in sizes.items() if n >= a.min_names)
    assert a.min_names > a.n_balanced + a.n_dev

    rng = random.Random(a.seed)
    flat = [(n, s) for s in states for n in sorted(pool[s])]
    # 1) Natural test: simple random sample of the uncapped pool.
    natural = rng.sample(flat, a.n_natural)
    taken = {n for n, _ in natural}
    # 2) Balanced test, 3) dev, 4) train: the cap touches train only.
    balanced, dev, train = [], [], []
    for s in states:
        rest = [n for n in sorted(pool[s]) if n not in taken]
        rng.shuffle(rest)
        b, d = a.n_balanced, a.n_balanced + a.n_dev
        assert len(rest) > d, (s, len(rest))
        balanced += [(n, s) for n in rest[:b]]
        dev += [(n, s) for n in rest[b:d]]
        train += [(n, s) for n in rest[d:d + a.cap]]
    splits = {"train": train, "dev": dev, "test_balanced": balanced, "test_natural": natural}
    keys = [{n.casefold() for n, _ in v} for v in splits.values()]
    for i in range(len(keys)):
        assert len(keys[i]) == len(list(splits.values())[i])
        for j in range(i):
            assert not keys[i] & keys[j], "name shared between splits"

    a.out.mkdir(parents=True)
    for name, data in splits.items():
        rng.shuffle(data)
        with open(a.out / f"{name}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["name", "state", "region", "continent"])
            w.writerows((n, s, s2r[s], r2c[s2r[s]]) for n, s in data)
    tr = Counter(s for _, s in train)
    nat = Counter(s for _, s in natural)
    with open(a.out / "label_decisions.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["nana_label", "raw_count", "state", "region_m49", "continent_m49", "decision"])
        for lab, c in raw_counts.most_common():
            s = l2s.get(lab)
            if s is None:
                w.writerow([lab, c, "", "", "", f"excluded: {reason[lab]}"])
            else:
                dec = "included" if s in states else f"excluded: fewer than {a.min_names} unique names"
                w.writerow([lab, c, s, s2r[s], r2c[s2r[s]], dec])
    with open(a.out / "state_counts.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["state", "region", "pool", "train", "test_natural"])
        for s in sorted(states, key=lambda x: -sizes[x]):
            w.writerow([s, s2r[s], sizes[s], tr[s], nat[s]])
    meta = {
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()},
        "raw_rows": len(rows), "unique_names_casefold": len(seen), "ambiguous_names_removed": n_ambiguous,
        "states_mapped": len(sizes), "states_included": len(states),
        "states_dropped_by_threshold": {s: n for s, n in sorted(sizes.items()) if n < a.min_names},
        "states_with_500_or_more": sum(sizes[s] >= 500 for s in states),
        "regions": len({s2r[s] for s in states}), "continents": len({r2c[s2r[s]] for s in states}),
        "states_per_region": dict(Counter(s2r[s] for s in states)),
        "eligible_pool": len(flat), "split_sizes": {k: len(v) for k, v in splits.items()},
        "top_natural": nat.most_common(5),
    }
    (a.out / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(meta, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
