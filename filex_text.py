"""Shared text cleaning for the FiLex TF-IDF, frequency and n-gram analyses.

All three analyses import tokenize() from here so they count the same tokens.
TF-IDF and frequency share one stopword list; n-grams use their own.
"""
import re
import unicodedata

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

# ---------- tokenizer ----------

# HTML/markup/web residue to drop as tokens
ARTIFACTS = {
    "nbsp", "amp", "quot", "apos", "lt", "gt", "ndash", "mdash", "hellip",
    "copy", "reg", "trade", "rsquo", "lsquo", "rdquo", "ldquo", "bull",
    "middot", "laquo", "raquo", "http", "https", "www", "html", "htm", "href",
    "span", "div", "br", "strong", "em", "hr", "li", "ul", "ol", "td", "tr",
    "th", "tbody", "thead", "img", "src", "alt", "css", "xml", "utf", "px",
    "class", "style", "script", "javascript",
    # WordPress/markup residue seen in the scraped eras (alignleft trigrams)
    "alignleft", "alignright", "aligncenter", "alignnone", "wp", "srcset",
    "figcaption", "jpg", "jpeg", "png", "gif", "webp", "svg",
    # anonymization placeholders inherited from the upstream corpus pipeline
    "username", "hashtag", "url", "seqsamesymbols", "bgcolor", "seqnotsamesymbol", "talaksanflag", "valigntop",
    # Wikipedia table markup ("bgcolor P-L") and a clipped OCR form in one 1891 Gutenberg source
    "p-l", "kaniy",
}

APOS_MAP = {0x2019: "'", 0x2018: "'", 0x02bc: "'", 0x2032: "'", 0x0060: "'"}
HTML_TAG_RE = re.compile(r"<[^>]+>")
HTML_ENT_RE = re.compile(r"&#?\w+;")
# scraped boilerplate to strip before tokenizing; extend this list whenever a
# new junk phrase shows up in the top lists
BOILERPLATE_PATTERNS = [
    re.compile(r"this page requires[^.\n]*", re.I),
]
TOKEN_RE = re.compile(r"[^\W\d_]+(?:-[^\W\d_]+)*", re.UNICODE)

# real 1-letter words to keep as tokens; every other single letter is dropped
KEEP_SINGLE = {"y", "o"}


def tokenize(text):
    if not isinstance(text, str) or not text:
        return []

    # Lowercase and normalize Unicode.
    text = unicodedata.normalize("NFC", text.lower())

    # Preserve enye while removing other diacritics.
    text = text.replace("ñ", "\x01")
    text = unicodedata.normalize("NFD", text)
    text = "".join(
        c for c in text
        if unicodedata.category(c) != "Mn"
    )
    text = text.replace("\x01", "ñ")

    # Remove source placeholders (XX_OTHERS, XX_URL, ...).
    text = re.sub(r"xx_\w+", " ", text)

    # Strip HTML tags and entities.
    text = HTML_TAG_RE.sub(" ", text)
    text = HTML_ENT_RE.sub(" ", text)

    # Strip known scraped boilerplate.
    for pat in BOILERPLATE_PATTERNS:
        text = pat.sub(" ", text)

    # Normalize curly apostrophes.
    text = text.translate(APOS_MAP)

    return [t for t in TOKEN_RE.findall(text)
            if (len(t) > 1 or t in KEEP_SINGLE) and t not in ARTIFACTS]


# ---------- TF-IDF and frequency stopwords ----------

CUSTOM_STOPWORDS = [
    # ==========================
    # Core function words
    # ==========================
    "ang", "ng", "sa", "na", "at", "o",
    "mga", "si", "sina", "ni", "nina", "kay", "kina",

    # ==========================
    # Pronouns
    # ==========================
    "ikaw", "ka", "siya", "kami", "tayo", "kayo", "sila",
    "ko", "mo", "niya", "nila",
    "akin", "aking", "iyo",
    "amin", "atin", "inyo", "kanila",
    "namin", "natin", "ninyo",

    # Possessive forms
   
    "nya", "nyo",

    # ==========================
    # Demonstratives
    # ==========================
    "ito", "iyan", "iyon",
    "dito", "diyan", "doon",
    "rito", "roon",
    "ganito", "ganyan", "ganoon",
    "yan", "yun", "yung", "ung", "iyong",

    # ==========================
    # Particles / discourse markers
    # ==========================
    "ay",
    "nga", "naman",
    "lang", "lamang",
    "din", "rin",
    "pa", "man", "muna",
    "daw", "raw",
    "eh", "ah", "ha", "e",
    "pala", "yata",
    "talaga", "siguro",
    "ba", "po", "opo",

    # ==========================
    # High-frequency grammatical words
    # ==========================
    "isang", "isa",
    "hindi", "di",

    "nang",
    "pag",
    "para",
    "upang",
    "dahil",
    "kaya",
    "pero",
    "kasi",

    # ==========================
    # Question / temporal words
    # ==========================
    "ano", "alin", "sino",
    "ngayon", "noong", "mula",

    # ==========================
    # Short contractions
    # ==========================
    "y", "t", "'y", "'t",

    # ==========================
    # OCR / HTML / preprocessing artifacts
    # ==========================
    "alignleft",
    "xx_seqsamesymbols",
    "xx_seqnotsamesymbols",
    "xx_others",
    "xx_username",
    "xx_url",
    "xx_email",
    "xx_number",
    "xx_hashtag",
    "xx_emoticon",

    # ==========================
    # OCR mistakes (NOT historical spellings)
    # ==========================
    "isng",
    "hind",
    "kaniyng",

    # ==========================
    # Literary / document-specific proper nouns
    # ==========================
    "robinson",
    "elsa",
    "tirso",
    "luciano",
    "berta",
    "serafin",
    "carlos",
    "delfin",
    "eustaquio",
    "felipe",
    "adriano",
    "bandong",
    "dislaw",
    "lamanita",
    "anne",
    "raffy",
    "ulufa",
    "imay",
    "meni",
    "teang",
    "tentay",
    "talaksanflag",
    "isabelita",
    "crispin",
    "alberto",
    "marcial",
    "elena",
    "juanita",
    "don",
    "mario",
    "flavio",
    "bestoy",
    "julio",
    "zaito",
    "bgcolor",
    "dello",
    "loonie",
    "simon",
    "talia",
    "galudan",
    "igorote",
    "arroyo",
    "dominador",


    # others
    "haha",
    "hahaha",
    "ok",
    "ual",
    "video",
    "valigntop"
]

STOPWORDS = set(CUSTOM_STOPWORDS) | set(ENGLISH_STOP_WORDS)


# ---------- n-gram stopwords ----------

# Tagalog function words (stopwords). Used for the per-n filtering policy.
NGRAM_STOPWORDS = {
    "ang", "ng", "nang", "sa", "na", "at", "ay", "mga", "manga", "si", "ni",
    "kay", "kina", "sina", "ako", "ko", "akin", "kita", "ikaw", "mo", "iyo",
    "ka", "siya", "niya", "kanya", "kaniya", "kami", "namin", "amin", "tayo",
    "natin", "atin", "kayo", "ninyo", "inyo", "sila", "nila", "kanila", "ito",
    "nito", "dito", "iyan", "niyan", "diyan", "iyon", "niyon", "noon", "doon",
    "yun", "yung", "ung", "yan", "o", "kung", "kapag", "pag", "dahil", "kasi",
    "pero", "ngunit", "subalit", "upang", "para", "nga", "din", "rin", "daw",
    "raw", "po", "ho", "ba", "pa", "man", "naman", "lamang", "lang", "kaya",
    "habang", "may", "mayroon", "meron", "wala", "walang", "hindi", "huwag",
    "oo", "opo", "isa", "isang", "lahat", "iba", "ibang", "bawat", "tuwing",
    "tulad", "gaya", "gayon", "maging", "mula", "hanggang", "tungo", "laban",
    "ukol", "hinggil", "nasa", "kong", "mong", "e",
    # modern standardized function forms and contraction fragments; archaic or
    # informal variants (caniyang, cung, cun, ualang, arao, datapoua, co, nyo)
    # are deliberately NOT listed: variant spellings are objects of study
    "di", "nguni", "aki", "kin", "ika", "kanyang", "kaniyang", "kanilang",
    "aking", "akong", "iyong", "niyang", "siyang", "kang", "saka", "noong",
    "nitong", "aming", "naming", "inyong", "nating", "ninyong", "kundi",
    # apostrophe-fused contractions (siya'y written without the apostrophe)
    "siyay", "akoy", "silay", "itoy", "tayoy", "kamiy", "kayoy", "akiy",
    # digitization-truncated function words (accent lost: hindi -> hind,
    # isang -> isng); truncated CONTENT words are left in the data
    "hind", "isng", "kaniyng", "ngun",
    # English function words (they surface in code-switched eras; overall
    # incursion is tracked via WATCH in filex_ngrams.ipynb, raw counters are unaffected)
    "the", "an", "and", "or", "of", "to", "in", "on", "is", "are", "was",
    "were", "be", "been", "am", "you", "he", "she", "it", "we", "they", "my",
    "your", "his", "her", "its", "our", "their", "this", "that", "these",
    "those", "for", "with", "from", "by", "as", "so", "if", "not", "no", "do",
    "does", "did", "have", "has", "had", "will", "would", "can", "could",
    # "y"
}
# stopwords kept in the UNIGRAM output because they are diachronic findings
NGRAM_KEEP = {"ng", "nang", "mga", "manga"}
NGRAM_EFFSTOP_UNI = NGRAM_STOPWORDS - NGRAM_KEEP
