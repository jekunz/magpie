"""
Localized country names (CLDR, via babel) -> English names, for the languages of the entity analysis
(compare_datasets.ipynb, section 10). Writes a JSON dict keyed by the case-folded localized name.
Usage (needs `pip install babel`): python gen_country_names.py country_names_cldr.json
"""
import json, re, sys, unicodedata
from collections import defaultdict
from babel import Locale
LOCALES = ["de", "fr", "es", "it", "pt", "pt_PT", "ru", "pl", "nl", "sv", "da", "nb", "nn", "cs", "ro", "uk", "hu", "fi",
           "bg", "ca", "hr", "sk", "sr", "sr_Latn", "sl", "et", "be", "mk", "gl", "is", "fo", "lb", "tr", "el", "lt",
           "bs", "bs_Cyrl", "lv", "sq", "ga", "mt", "sr_Latn_ME", "en"]
en = Locale.parse("en").territories
cands = defaultdict(set)
for loc in LOCALES:
    terr = Locale.parse(loc).territories
    for code, name in terr.items():
        # countries/territories only (two-letter codes), not regions like "001"
        if len(code) == 2 and code.isalpha() and code in en and code not in ("ZZ", "EU", "EZ", "UN", "QO"):
            key = unicodedata.normalize("NFKC", name).casefold().strip()
            cands[key].add(en[code])
            # Maltese and Irish names carry the definite article ("l-Italja", "an Fhrainc"); also without it
            if loc in ("mt", "ga"):
                # "an tSeicia" -> "seicia", "an Tuirc" -> "tuirc"
                for bare in {re.sub(r"^[a-zċġħż]{1,2}-", "", key), re.sub(r"^(?:an|na) ", "", key),
                             re.sub(r"^an t-?", "", key)} - {key}:
                    cands[bare].add(en[code])
english_names = {unicodedata.normalize("NFKC", n).casefold() for n in en.values()}
out, conflicts = {}, []
for key, names in cands.items():
    if key in english_names:          # already an English name: keep as is
        continue
    if len(names) == 1:
        out[key] = next(iter(names))
    else:
        conflicts.append((key, sorted(names)))
print(len(out), "localized names;", len(conflicts), "ambiguous dropped:", conflicts[:10], file=sys.stderr)
json.dump(dict(sorted(out.items())), open(sys.argv[1], "w", encoding="utf-8"), ensure_ascii=False, indent=0)
