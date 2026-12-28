"""Hand-written Moroccan Darija (Latin script / arabizi) vocabulary: insults, complaints, praise, neutral phrases.

WHY: the public datasets hold almost no Latin-script Darija, so the models had never seen words such as "9lawi"
or "din d yemak". This lexicon is the only hand-labelled part of the training data and it was written by the
assistant, not by native annotators: have a Moroccan speaker review and extend it (add lines, fix labels) and
retrain. Each entry is ONE word/expression with its common spellings.

HELD-OUT RULE: a fixed 25 % of the entries (chosen by a hash of the first spelling) never reach the training
data. They form the "unseen vocabulary" panel, the only fair measure of whether the model generalises beyond the
exact words it was shown. Entries marked USER were explicitly requested and are always trained on.
"""
import hashlib
import random

NEG = [  # insults, profanity, complaints
    ["9lawi", "qlawi", "9elawi", "9lawy", "qlawy", "9lawa"],  # USER
    ["din d yemak", "din dyemak", "din mok", "dinmok", "din yemak", "dine mok", "din d mok", "din dyamak"],  # USER
    ["webi tabon", "wbi tabon", "webi tbon", "web tabon"],  # USER
    ["zebi", "zbi", "zeb", "zebbi", "zbbi", "zeby"],
    ["hmar", "7mar", "hmaar", "7maar", "l7mar", "lhmar"],
    ["kelb", "kleb", "klb", "lkelb", "kalb", "l9elb"],
    ["wld l9a7ba", "wld lqa7ba", "weld l9a7ba", "wld 9a7ba", "wld lqahba", "weld lqa7ba", "wld l9ahba"],
    ["t7wa", "tahwa", "t7awa", "sir t7wa", "sir t7awa", "t7wa lik", "t7awa 3lik"],
    ["n3al bouk", "n3l bouk", "yl3an bouk", "yil3an bouk", "yl3an din mok", "yl3an waldik", "n3l waldik"],
    ["khra", "5ra", "khrra", "kharra", "3la khra", "khra 3lik"],
    ["9a7ba", "qa7ba", "9ahba", "qahba", "9a7ba bint l9a7ba"],
    ["zamel", "zaml", "zamal", "zamel bzaf"],
    ["khanz", "5anz", "khenz", "khanza", "khenza"],
    ["bhim", "b7im", "bahim", "bhima", "b7ima"],
    ["tfou", "tfeh", "tfouu", "tfou 3lik", "tfou 3la had lkhedma"],
    ["zbel", "zbal", "zbala", "zbl", "zebla", "zbel bzaf"],
    ["nssab", "nsab", "nassab", "nsssab", "nssaba", "nasab"],
    ["harami", "hrami", "7arami", "l7arami", "hramiya"],
    ["kadab", "kaddab", "kdab", "kaddaab", "kdaab", "kaddabin"],
    ["m3fen", "m3ffen", "m3afen", "m3fn", "m3fna", "m3fen bzaf"],
    ["mkhrb9", "mkhrbq", "mkhrbe9", "kharba", "mkhrb9a", "5rb9"],
    ["khayb", "khayeb", "khaib", "khayb bzaf", "khayba", "khaybin", "5ayb", "5ayeb"],
    ["ghali bzaf", "ghali", "ghalia", "ghali jddan", "ghalii bzaf"],
    ["7chouma", "hchouma", "7chuma", "hchuma", "7chouma 3likom"],
    ["wld l7aram", "weld lharam", "wld 7aram", "weld l7ram", "wld lharam"],
    ["ma3jebnich", "maajebnich", "ma 3jebnich", "mab3jebnich", "ma3jbnich", "ma3ajbnich"],
    ["machi mezyan", "mashi mezyan", "mchi mezyan", "machi zwin", "mchi zwin", "mashi zwin", "mamezyanch", "mchi mzyan"],
    ["ma tchrihch", "matchrihch", "matechrihch", "ma tchrih hta", "matchrih hta", "matcheriwch", "ma tchriwch"],
    ["khasr", "5asr", "khser", "kharsa", "khser lflous", "5ser lflous", "khsrt flousi", "khsert flousi"],
    ["dyal l3ar", "dyal 3ar", "3ar 3lik", "3ar 3likom", "ta3 l3ar"],
    ["sir t9awed", "t9awed", "9awed", "t9awd", "sir t9awd"],
    ["mounafe9", "mnafi9", "monafi9", "mnafe9", "mnafi9in"],
    ["mo9rf", "m9rf", "mqrf", "mo9arf", "mo9rfa", "m9rf bzaf", "mqrfa"],
    ["khdma khayba", "khedma khayba", "khdma zbala", "khedma zbel", "khdma m3fna"],
    ["bnadem khayeb", "wahed khayeb", "chi 7aja khayba", "nsab w kdab", "wld lkhanz", "ya hmar", "ya kelb", "ya zebi"],
    ["l3en", "yl3en", "yal3en", "l3enha"],
]
_SKIP = set()  # entries to keep in the file but never use

POS = [
    ["zwin", "zwina", "zwin bzaf", "zwinin", "zwin 3lik", "zouine", "zouin",
     "mziwn", "mziwna", "mziwen", "mzwin", "mzywn", "mzywna", "zwiwn", "zwiwna"],
    ["mezyan", "mzyan", "mezyana", "mzyana", "mezyan bzaf", "mzyan bzaf", "mezian"],
    ["top", "top top", "toop", "top 3lik", "topppp"],
    ["nadi", "nadia", "nadi bzaf", "nqi", "nqiya", "naqi", "na9i", "n9i bzaf"],
    ["bnin", "bnina", "bnin bzaf", "bnine", "bnin w nadi"],
    ["3jebni", "3jbni", "3ajebni", "3ajbni", "ajebni", "3jebni bzaf", "3jebatni"],
    ["hamdullah", "hmdl", "l7amdoulah", "lhamdulillah", "hamdolilah", "l7amdolillah"],
    ["barakallahu fik", "baraka llah fik", "barak allah fik", "barakallah", "allah ybarek fik", "allah ybarek", "baraka allahu fik"],
    ["chokran", "choukran", "shukran", "chokran bzaf", "choukran bzaf", "merci bzaf", "merci bzzaf", "mersi bzaf"],
    ["mt9en", "mtqen", "mt9en bzaf", "mtqna", "khedma mt9ena"],  # excellent / well made
    ["bravo", "brawo", "bravooo", "bravo 3lik", "mabrouk", "mabrok", "mabrouk 3lik"],
    ["ra9i", "raqi", "ra9i bzaf", "ra9i w nadi", "ra9ia"],
    ["fakhm", "f5m", "fakhma", "fakhm bzaf", "fakhm w nadi"],
    ["hania", "hanya", "hania w zwina", "hanya bzaf"],
    ["sahl", "sahla", "sahl bzaf", "sahl w mrteb"],
    ["allah yrdi 3lik", "ysl7ek", "allah ychafik", "allah y3awnk", "allah ybark f3mrk", "allah yjazik bikhir"],
    ["mouchkil makayn", "mochkil makayn", "moshkil makayn", "mouchkil ma kayn", "ma kayn mouchkil"],
    ["rb7t", "rbe7t", "rb7na", "rb7t bzaf", "rb7 bzaf"],
    ["kan7bo", "kan7bk", "kan7ebbo", "7ebtha", "7ebtou", "7bit", "kan7ebha bzaf", "ka7bo bzaf"],
    ["sa7it", "sa7it 3lik", "sa7a", "sa7it ydik", "sa7a w raha"],
    ["tbarkallah", "tbarkellah", "tbarak allah", "tbarkalah", "tbarkallah 3lik"],
    ["a7ssen", "7ssen", "a7sen", "ahssen", "a7ssan", "a7ssen khedma"],
    ["ghadi nrj3", "nrj3 bzaf", "ghadi nkhdem m3ahom", "nwsslkom bzaf", "ndwi 3lihom l3ayla"],
    ["livraison sari3a", "livraison s7i7a", "livraison mezyana", "livraison zwina", "livraison ssari3a bzaf"],
    ["khedma nadia", "khdma nqiya", "khedma mezyana", "khdma zwina", "khedma top", "khdma 7asna", "khedma mrtba"],
    ["bessa7a", "bsa7a", "bessah", "bessa7a 3lik", "b sa7a w raha"],
    ["wa3er", "wa3ra", "wa3rin", "w3er", "wa3er bzaf", "wa3ra bzaf", "hadchi wa3er"],
    ["f lmostawa", "fel mostawa", "f almostawa", "f lmostawa l3ali", "mostawa 3ali"],
    ["taman monassib", "taman mzian", "taman mezyan", "rkhis w zwin", "rkhis bzaf", "prix monassib", "taman m39oul"],
    ["jayid", "jayda", "jayid bzaf", "momtaz", "momtaza", "khedma momtaza", "service momtaz"],
    ["7sen mn kolchi", "a7sen wahed", "7sen menhom", "afdal wahed", "afdal service", "a7sen produit"],
    ["bghit nchkrkom", "kanchkrkom", "kanchkrkom bzaf", "chokr bzaf", "shukran likom bzaf"],
    ["khasni nchrih tani", "ghadi nchrih tani", "kanrecommandih", "kanwssi bih", "nseh bikom", "nass7 bih"],
    ["machallah", "ma chaa allah", "allah yhfdk", "allah y7fdk", "allah yhfdak", "tbarkallah 3likom"],
    ["raw3a", "rawe3a", "raw3a bzaf", "kat3jebni", "kat3jbni", "ka3jebni bzaf", "3jabni bzaf"],
    ["kolchi nadi", "kolchi mezyan", "kolchi zwin", "kolchi top", "hadchi zwin", "hadchi nadi"],
    ["sara7a wa3er", "sara7a zwin", "sara7a mezyan", "sara7a top", "sara7a nadi"],
    ["service wa3er", "khedma wa3ra", "produit wa3er", "qualite zwina", "qualite nadia", "qualite top"],
    ["mrtah bzaf", "frhan bzaf", "radi bzaf", "mstahel", "ystahel", "ystahel kol khir"],
]

NEU = [  # questions, facts, information, lukewarm
    ["chhal taman", "ch7al taman", "chhal t taman", "chhal taman dyalo", "chhal ts3r", "ch7al ts3ira"],
    ["fin kayn", "fin kayna", "fin kaynin", "fin n9dar nchri", "fin n9der nchri", "fin kayn lmagasin"],
    ["wach kayn", "wach kayna", "wach kayn stock", "wach kayna livraison", "wach kayn tkhfid", "wach mojoud"],
    ["wsal lyoum", "wasel lyoum", "wsl lyoum", "wsl lbare7", "wsal lbare7", "wsl lyum", "wasl lbare7"],
    ["tlabt", "tlbt", "tlabt lyoum", "tlbt lbare7", "tlbt mn lmatjar"],
    ["livraison f 3 iyam", "livraison f jouj iyam", "livraison f 3 days", "livraison men casa l rabat", "livraison f 48h"],
    ["ana f casa", "ana f rabat", "ana f tanger", "ana f marrakech", "sakn f fes", "ana f agadir"],
    ["3adi", "3adi bzaf", "3adi walakin ok", "khdma 3adia", "service 3adi", "mouta7 3adi", "3adi ma3endo ma ysal"],
    ["bin bin", "nos nos", "la bas", "labas", "la bas 3lih", "bin w bin"],
    ["numero dyalo", "l3onwan dyalo", "raqm tilifon", "numro dyal lmagasin", "l3onwan dyal lmatjar", "ch7al raqm"],
    ["lyoum", "lbare7", "ghdda", "ghda", "daba", "men b3d"],
    ["kayn f lmaghrib", "kayna f casa", "kaynin f kolchi", "kayn f kol lmodon"],
    ["ila kan momkin", "ila 9dert", "momkin n3rf", "bghit n3rf", "bghit nsowal", "bghit n3ref"],
    ["wa9ila ghdda", "wa9ila lyoum", "wa9ila ba3d", "ma3rftch", "ma3raftch", "mabghitch nswl"],
    ["tlabt commande", "tlbt colis", "wsal colis", "numro commande", "tracking dyal colis"],
]

NEG_CTX = ["{x}", "{x}", "{x} !!", "wallah {x}", "{x} wallah", "{n} {x}", "{n} {x} bzaf", "had {n} {x}", "{x} 3la had {n}",
           "{x} w ma kayn 7ta 7al", "chof had {n} {x}", "{x} hhh", "{x} 🤮", "{x} 😡", "{x} 👎",
           "hadchi {x}", "sara7a {x}", "kolchi {x}", "wallah hadchi {x}", "sara7a had {n} {x}"]
POS_CTX = ["{x}", "{x}", "{x} !!", "wallah {x}", "{x} wallah", "{n} {x}", "{n} {x} bzaf", "had {n} {x}", "{x} 3la had {n}",
           "{x} merci", "chof had {n} {x}", "{x} hhh", "{x} 😍", "{x} 👍", "{x} ❤️",
           "hadchi {x}", "sara7a {x}", "kolchi {x}", "wallah hadchi {x}", "sara7a had {n} {x}"]
NEU_CTX = ["{x}", "{x}", "{x} ?", "salam {x}", "{x} svp", "{n} {x}", "{x} 3la had {n}", "bghit n3rf {x}", "{x} min fadlik",
           "salam, {x}", "{x} ?!", "{x} merci"]
NOUNS = ["service", "livraison", "produit", "khedma", "restaurant", "application", "support", "prix", "magasin", "commande", "colis", "l9ahwa"]

USER = {"9lawi", "din d yemak", "webi tabon"}  # entries requested explicitly: always trained on


def held_out(entry):
    """Deterministic 25 % hold-out by hash of the first spelling; USER entries are never held out."""
    if entry[0] in USER:
        return False
    return int(hashlib.md5(entry[0].encode()).hexdigest(), 16) % 4 == 0


def _entries():
    for label, entries in (("negatif", NEG), ("positif", POS), ("neutre", NEU)):
        for e in entries:
            if e[0] not in _SKIP:
                yield label, e


def make_rows(split, seed=0, per_variant=4):
    """split='train' -> entries that may be trained on; 'heldout' -> the unseen-vocabulary panel.
    Returns [{"text","label","source","language"}]."""
    rng = random.Random(seed)
    ctx = {"negatif": NEG_CTX, "positif": POS_CTX, "neutre": NEU_CTX}
    rows = []
    for label, entry in _entries():
        if held_out(entry) != (split == "heldout"):
            continue
        for variant in entry:
            texts = {variant}  # the bare expression always appears
            for _ in range(per_variant):
                texts.add(rng.choice(ctx[label]).format(x=variant, n=rng.choice(NOUNS)))
            rows += [{"text": t, "label": label, "source": f"darija_seed_{split}", "language": "maghrebi_arabizi"} for t in sorted(texts)]
    return rows


# Free-form panel for end-to-end checks: phrases a customer might really write. Labelled by hand.
PANEL = [
    ("9lawi", "negatif"), ("webi tabon", "negatif"), ("din d yemak", "negatif"), ("hmar", "negatif"), ("kelb", "negatif"),
    ("zebi", "negatif"), ("t7wa", "negatif"), ("wld l9a7ba", "negatif"), ("mchi zwin", "negatif"), ("khayb bzaf", "negatif"),
    ("service khayb w ghali", "negatif"), ("sir t7awa", "negatif"), ("khdma zbala w nssaba", "negatif"), ("ma tchrih hta men 3ndhom", "negatif"),
    ("livraison m3fna w khasra", "negatif"), ("wallah ma3jebnich had lproduit", "negatif"), ("kadabin w harami", "negatif"),
    ("zwin bzaf", "positif"), ("mezyan hamdullah", "positif"), ("top top merci bzaf", "positif"), ("3jebni bzaf", "positif"),
    ("khdma nqiya", "positif"), ("hania w zwina", "positif"), ("barakallahu fik", "positif"), ("livraison sari3a w produit mezyan", "positif"),
    ("bravo 3likom khedma top", "positif"), ("kan7bo had lmatjar", "positif"), ("chokran bzaf", "positif"),
    ("hadchi zwin", "positif"), ("hadchi wa3er", "positif"), ("wa3er bzaf", "positif"), ("sara7a wa3er", "positif"),
    ("f lmostawa", "positif"), ("7sen mn kolchi", "positif"), ("taman monassib", "positif"),
    ("khasni nchrih tani", "positif"), ("bghit nchkrkom", "positif"), ("jayid", "positif"),
    ("rkhis w zwin", "positif"), ("kolchi nadi", "positif"), ("momtaz", "positif"),
    ("machallah", "positif"), ("raw3a", "positif"), ("kat3jebni", "positif"), ("allah yhfdk", "positif"),
    ("allah yrdi 3lik", "positif"), ("khedma momtaza", "positif"), ("produit mziwn", "positif"),
    ("wa9ila 3adi", "neutre"), ("wasel lyoum", "neutre"), ("chhal taman", "neutre"), ("fin kayn lmagasin", "neutre"),
    ("tlabt lbare7 w wsal lyoum", "neutre"), ("labas 3lih", "neutre"),
]
